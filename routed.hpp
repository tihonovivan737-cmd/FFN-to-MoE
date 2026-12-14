#pragma once
#include "gguf.h"
#include "expert_cache.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>
#include "hybrid.hpp"

// Single-model CLI process. Keep the sidecar tensors alive across graph rebuilds.
static ggml_context * router_weights(int layer, ggml_backend_buffer_type_t buft) {
    const char * root = std::getenv("FFN_ROUTER_DIR");
    if (!root) return nullptr;
    static std::map<int, ggml_context *> cache;
    if (cache.count(layer)) return cache.at(layer);
    auto path = std::filesystem::path(root)/(std::to_string(layer)+".gguf");
    GGML_ASSERT(std::filesystem::exists(std::filesystem::path(root)/"READY"));
    if (!std::filesystem::exists(path)) return cache[layer] = nullptr;
    ggml_context * source = nullptr;
    auto * meta = gguf_init_from_file(path.string().c_str(), {false, &source});
    GGML_ASSERT(meta && source);
    auto * weights = ggml_init({16*ggml_tensor_overhead()+4096, nullptr, true});
    for (auto * t=ggml_get_first_tensor(source); t; t=ggml_get_next_tensor(source,t)) {
        if (std::string(t->name)=="GGUF tensor data binary blob") continue;
        auto * dst = ggml_dup_tensor(weights,t);
        ggml_set_name(dst,t->name);
    }
    auto * buffer = ggml_backend_alloc_ctx_tensors_from_buft(weights,buft);
    GGML_ASSERT(buffer);
    ggml_backend_buffer_set_usage(buffer,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
    for (auto * t=ggml_get_first_tensor(weights); t; t=ggml_get_next_tensor(weights,t))
        ggml_backend_tensor_set(t,ggml_get_tensor(source,t->name)->data,0,ggml_nbytes(t));
    gguf_free(meta);
    ggml_free(source);
    return cache[layer] = weights;
}

static ggml_tensor * routed_ffn(ggml_context * g, ggml_context * w, ggml_tensor * x,
                                ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down, int layer, ggml_backend_buffer_type_t gpu) {

    auto param=[&](const char * name){return ggml_get_tensor(w,name);};
    const int64_t count=param("router")->ne[1];
    GGML_ASSERT(count==5 || count==10 || count==15 || count==40);
    const bool merged=ggml_get_tensor(w,"merged_gate")!=nullptr;
    GGML_ASSERT(merged == (std::getenv("FFN_MERGED")!=nullptr));
    if (merged) {
        GGML_ASSERT(count==5 && !std::getenv("FFN_RAM_SLOTS") && !std::getenv("FFN_HYBRID"));
        gate=param("merged_gate");
        up=param("merged_up");
        down=param("merged_down");
    }
    const int64_t top=merged?2:count/5, h=x->ne[0], n=x->ne[1];
    const int64_t shared=param("a")->ne[0];
    const int64_t aligned=(gate->ne[1]-shared)/count/32*32;
    const int64_t k = count==15 ? aligned+param("gate_tail")->ne[1] : (gate->ne[1]-shared)/count;
    GGML_ASSERT(aligned>0 && shared%32==0);
    if (aligned!=k) {
        auto * tail=param("down_tail");
        GGML_ASSERT(tail && tail->ne[0]==k-aligned && tail->ne[1]==h && tail->ne[2]==count);
    }
    auto * scores=ggml_add(g,ggml_mul_mat(g,param("router"),ggml_rms_norm(g,x,1e-12f)),param("bias"));
    auto * route=top==1 ? ggml_argmax(g,scores) : ggml_cont(g,ggml_argsort_top_k(g,scores,top));
    ggml_format_name(route,"expert-route-%d",layer);
    auto * ids=ggml_reshape_2d(g,route,top,n);
    expert_cache * cache=nullptr;
    ggml_tensor * slots=nullptr;
    const bool overlap=std::getenv("FFN_OVERLAP_CACHE") != nullptr;
    hybrid_ffn * hybrid=nullptr;
    auto * original_x=x;
    if (const char * root=std::getenv("FFN_HYBRID")) {
        GGML_ASSERT(count==10 && aligned==k && !overlap && !std::getenv("FFN_RAM_SLOTS") && !std::getenv("FFN_PACKED_CACHE"));
        static std::map<int,hybrid_ffn> states;
        hybrid=&states[layer];
        if (!hybrid->mask) hybrid->init(root,layer,gpu,gate,up,down,param("bias"));
        cache=&hybrid->storage;
        original_x=ggml_cont(g,x);
        slots=ggml_map_custom2(g,ids,original_x,hybrid_start,1,hybrid);
        // Schedule the CPU branch before the shared GPU matmuls.
        auto * dep=ggml_sum_rows(g,ggml_cast(g,slots,GGML_TYPE_F32));
        x=ggml_add(g,x,ggml_scale(g,dep,0.0f));
    } else if (const char * value=std::getenv("FFN_RAM_SLOTS")) {
        GGML_ASSERT(count != 15 && "RAM expert cache is not implemented for 9+3");
        GGML_ASSERT(n==1 && "RAM cache requires single-token batches");
        int size=std::atoi(value);
        GGML_ASSERT(size>=top && size<=count);
        GGML_ASSERT(!overlap || (size==1 && std::getenv("FFN_PACKED_CACHE") && n==1));
        static std::map<int,expert_cache> caches;
        cache=&caches[layer];
        if (cache->experts.empty()) cache->init(size,gpu,gate,up,down,count);
        // llama.cpp may reserve graphs before executing the first single token.
        slots=ggml_reshape_2d(g,ggml_map_custom1(g,route,select_cache_slot,1,cache),top,n);
    }
    if (overlap) {
        GGML_ASSERT(cache);
        // Force the copy to start before scheduling the shared FFN.
        x=ggml_add(g,x,ggml_scale(g,ggml_cast(g,slots,GGML_TYPE_F32),0.0f));
    }
    auto project=[&](ggml_tensor * weight, bool optional, bool output, ggml_tensor * input){
        int64_t cols=output ? (optional?aligned:shared) : h;
        int64_t rows=output ? h : (optional?(count==15?aligned:k):shared);
        if (cache) {
            int j=weight==gate?0:(weight==up?1:2);
            if (!optional) return ggml_mul_mat(g,cache->shared[j],input);
            if (!output) return ggml_mul_mat_id(g,cache->bank[j],ggml_reshape_3d(g,input,cols,1,n),slots);
            if (aligned==k) return ggml_mul_mat_id(g,cache->bank[j],input,slots);
            auto slice=[&](int64_t start,int64_t len){
                return ggml_cont(g,ggml_view_3d(g,input,len,top,n,input->nb[1],input->nb[2],start*input->nb[0]));
            };
            auto * main_part=ggml_mul_mat_id(g,cache->bank[j],slice(0,aligned),slots);
            auto * tail_part=ggml_mul_mat_id(g,param("down_tail"),slice(aligned,k-aligned),ids);
            return ggml_add(g,main_part,tail_part);
        }
        size_t pitch=ggml_row_size(weight->type,cols);
        if (!optional) return ggml_mul_mat(g,ggml_view_2d(g,weight,cols,rows,pitch,0),input);
        size_t offset=output ? ggml_row_size(weight->type,shared)*h : ggml_row_size(weight->type,h)*shared;
        auto * experts=ggml_view_3d(g,weight,cols,rows,count,pitch,pitch*rows,offset);
        if (!output) {
            auto * main_part=ggml_mul_mat_id(g,experts,ggml_reshape_3d(g,input,cols,1,n),ids);
            if (count!=15) return main_part;
            auto * side=param(weight==gate?"gate_tail":"up_tail");
            GGML_ASSERT(side && side->ne[0]==h && side->ne[1]==k-aligned && side->ne[2]==count);
            auto * tail_part=ggml_mul_mat_id(g,side,ggml_reshape_3d(g,input,cols,1,n),ids);
            return ggml_concat(g,main_part,tail_part,0);
        }
        if (aligned==k) return ggml_mul_mat_id(g,experts,input,ids);
        auto slice=[&](int64_t start,int64_t len){
            return ggml_cont(g,ggml_view_3d(g,input,len,top,n,input->nb[1],input->nb[2],start*input->nb[0]));
        };
        auto * main_part=ggml_mul_mat_id(g,experts,slice(0,aligned),ids);
        auto * tail_part=ggml_mul_mat_id(g,param("down_tail"),slice(aligned,k-aligned),ids);
        return ggml_add(g,main_part,tail_part);
    };
    auto activate=[&](bool opt){
        return ggml_mul(g,ggml_silu(g,project(gate,opt,false,x)),project(up,opt,false,x));
    };
    auto * z=activate(false);
    auto * base=project(down,false,true,z);
    if (overlap) {
        // The optional path waits for both the copy and the shared FFN.
        slots=ggml_map_custom2(g,slots,base,wait_cache_slot,1,cache);
    }
    auto sum_selected=[&](ggml_tensor * t){
        if (top==1) return ggml_reshape_2d(g,t,h,n);
        auto * by_expert=ggml_cont(g,ggml_permute(g,t,1,0,2,3));
        return ggml_reshape_2d(g,ggml_sum_rows(g,by_expert),h,n);
    };
    auto * selected=project(down,true,true,activate(true));
    if (hybrid) {
        auto * flags=ggml_get_rows(g,hybrid->mask,ggml_reshape_1d(g,ids,top*n));
        selected=ggml_mul(g,selected,ggml_reshape_3d(g,flags,1,top,n));
    }
    auto * combined=ggml_add(g,base,sum_selected(selected));
    if (hybrid) {
        auto * cold=ggml_map_custom2(g,original_x,slots,hybrid_finish,1,hybrid);
        combined=ggml_add(g,combined,cold);
    }
    auto * low=ggml_mul_mat_id(g,param("a"),ggml_reshape_3d(g,z,shared,1,n),ids);
    auto * residual=ggml_mul_mat_id(g,param("b"),low,ids);
    auto * bias=ggml_get_rows(g,param("offset"),ggml_reshape_1d(g,ids,top*n));
    auto * correction=sum_selected(ggml_add(g,residual,ggml_reshape_3d(g,bias,h,top,n)));
    if (top>1) correction=ggml_scale(g,correction,1.0f/top);
    return ggml_add(g,ggml_mul(g,combined,param("scale")),correction);
}
