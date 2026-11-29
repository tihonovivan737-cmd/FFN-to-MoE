#pragma once
#include "gguf.h"
#include "expert_cache.hpp"
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <cstdlib>
#include <filesystem>
#include <map>
#include <string>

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
    const int64_t h=x->ne[0], n=x->ne[1], k=gate->ne[1]/8, shared=3*k;
    auto param=[&](const char * name){return ggml_get_tensor(w,name);};
    auto * scores=ggml_add(g,ggml_mul_mat(g,param("router"),ggml_rms_norm(g,x,1e-12f)),param("bias"));
    auto * route=ggml_argmax(g,scores);
    ggml_format_name(route,"expert-route-%d",layer);
    auto * ids=ggml_reshape_2d(g,route,1,n);
    expert_cache * cache=nullptr;
    ggml_tensor * slots=nullptr;
    const bool overlap=std::getenv("FFN_OVERLAP_CACHE") != nullptr;
    if (const char * value=std::getenv("FFN_RAM_SLOTS")) {
        int size=std::atoi(value);
        GGML_ASSERT(size>=1 && size<=3);
        GGML_ASSERT(!overlap || (size==1 && std::getenv("FFN_PACKED_CACHE") && n==1));
        static std::map<int,expert_cache> caches;
        cache=&caches[layer];
        if (cache->experts.empty()) cache->init(size,gpu,gate,up,down);
        // llama.cpp may reserve graphs before executing the first single token.
        slots=ggml_reshape_2d(g,ggml_map_custom1(g,route,select_cache_slot,1,cache),1,n);
    }
    if (overlap) {
        GGML_ASSERT(cache);
        // Force the copy to start before scheduling the shared FFN.
        x=ggml_add(g,x,ggml_scale(g,ggml_cast(g,slots,GGML_TYPE_F32),0.0f));
    }
    auto project=[&](ggml_tensor * weight, bool optional, bool output, ggml_tensor * input){
        int64_t cols=output ? (optional?k:shared) : h;
        int64_t rows=output ? h : (optional?k:shared);
        if (cache) {
            int j=weight==gate?0:(weight==up?1:2);
            if (!optional) return ggml_mul_mat(g,cache->shared[j],input);
            return ggml_mul_mat_id(g,cache->bank[j],ggml_reshape_3d(g,input,cols,1,n),slots);
        }
        size_t pitch=ggml_row_size(weight->type,cols);
        if (!optional) return ggml_mul_mat(g,ggml_view_2d(g,weight,cols,rows,pitch,0),input);
        size_t offset=output ? ggml_row_size(weight->type,shared)*h : ggml_row_size(weight->type,h)*shared;
        auto * experts=ggml_view_3d(g,weight,cols,rows,5,pitch,pitch*rows,offset);
        return ggml_mul_mat_id(g,experts,ggml_reshape_3d(g,input,cols,1,n),ids);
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
    auto * extra=ggml_reshape_2d(g,project(down,true,true,activate(true)),h,n);
    auto * low=ggml_mul_mat_id(g,param("a"),ggml_reshape_3d(g,z,shared,1,n),ids);
    auto * residual=ggml_reshape_2d(g,ggml_mul_mat_id(g,param("b"),low,ids),h,n);
    auto * bias=ggml_get_rows(g,param("offset"),ggml_reshape_1d(g,ids,n));
    return ggml_add(g,ggml_mul(g,ggml_add(g,base,extra),param("scale")),ggml_add(g,residual,bias));
}

