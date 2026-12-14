#pragma once
#include "ggml-cpu.h"
#include <fstream>
#include <future>
#include <cmath>

// One synchronized inference stream. The original Q8 weights are host mapped.
struct hybrid_ffn {
    expert_cache storage;
    std::array<int,10> slot;
    ggml_tensor * mask=nullptr;
    std::future<std::vector<float>> pending;
    int threads=4;
    long long accesses=0, misses=0;

    ~hybrid_ffn() {
        if (const char * path=std::getenv("FFN_STATS")) {
            std::ofstream out(path,std::ios::app);
            out << accesses << ' ' << misses << '\n';
        }
    }

    void init(const char * root, int layer, ggml_backend_buffer_type_t gpu,
              ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down, ggml_tensor * bias) {
        std::ifstream layout(std::filesystem::path(root)/(std::to_string(layer)+".txt"));
        int capacity=0;
        float penalty=0;
        layout >> capacity >> penalty;
        GGML_ASSERT(layout && capacity>=2 && capacity<=10 && std::isfinite(penalty) && penalty>=0);
        if (auto * t=std::getenv("FFN_CPU_THREADS")) threads=std::atoi(t);
        GGML_ASSERT(threads>=1 && threads<=128);
        slot.fill(-1);
        storage.init(capacity,gpu,gate,up,down,10);
        float flags[10]={}, offsets[10];
        ggml_backend_tensor_get(bias,offsets,0,sizeof(offsets));
        for (int i=0;i<capacity;++i) {
            int id=-1;
            layout >> id;
            GGML_ASSERT(layout && id>=0 && id<10 && slot[id]<0);
            slot[id]=storage.acquire(id);
            flags[id]=1;
        }
        for (int i=0;i<10;++i) if (!flags[i]) offsets[i]-=penalty;
        ggml_backend_tensor_set(bias,offsets,0,sizeof(offsets));
        auto * c=ggml_init({4096,nullptr,true});
        mask=ggml_new_tensor_2d(c,GGML_TYPE_F32,1,10);
        auto * buf=ggml_backend_alloc_ctx_tensors_from_buft(c,gpu);
        GGML_ASSERT(buf);
        ggml_backend_buffer_set_usage(buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        ggml_backend_tensor_set(mask,flags,0,sizeof(flags));
    }

    // Batch the tokens requesting each cold expert. Never copy a weight to CUDA here.
    std::vector<float> compute(std::vector<float> x, std::array<std::vector<int>,10> rows) {
        const int h=storage.bank[0]->ne[0];
        std::vector<float> result(x.size(),0);
        for (int e=0;e<10;++e) {
            int n=rows[e].size();
            if (!n) continue;
            auto * c=ggml_init({size_t(2*1024*1024)+size_t(n)*h*32,nullptr,true});
            ggml_tensor * mat[3];
            for (int j=0;j<3;++j) {
                auto * b=storage.bank[j];
                mat[j]=ggml_new_tensor_2d(c,b->type,b->ne[0],b->ne[1]);
                mat[j]->data=static_cast<char *>(storage.source[j]->data)+ggml_nbytes(storage.shared[j])+e*b->nb[2];
            }
            ggml_set_no_alloc(c,false);
            auto * input=ggml_new_tensor_2d(c,GGML_TYPE_F32,h,n);
            for (int r=0;r<n;++r)
                std::memcpy(static_cast<float *>(input->data)+r*h,x.data()+rows[e][r]*h,h*sizeof(float));
            auto * z=ggml_mul(c,ggml_silu(c,ggml_mul_mat(c,mat[0],input)),ggml_mul_mat(c,mat[1],input));
            auto * out=ggml_mul_mat(c,mat[2],z);
            auto * graph=ggml_new_graph_custom(c,64,false);
            ggml_build_forward_expand(graph,out);
            GGML_ASSERT(ggml_graph_compute_with_ctx(c,graph,threads)==GGML_STATUS_SUCCESS);
            for (int r=0;r<n;++r)
                for (int i=0;i<h;++i) result[rows[e][r]*h+i]+=static_cast<float *>(out->data)[r*h+i];
            ggml_free(c);
        }
        return result;
    }
};

static void hybrid_start(ggml_tensor * dst,const ggml_tensor * route,const ggml_tensor * x,
                         int ith,int,void * data) {
    auto & state=*static_cast<hybrid_ffn *>(data);
    if (ith) return;
    GGML_ASSERT(!state.pending.valid() && route->type==GGML_TYPE_I32 && ggml_is_contiguous(route));
    GGML_ASSERT(x->type==GGML_TYPE_F32 && ggml_is_contiguous(x) && ggml_nelements(route)==2*x->ne[1]);
    auto * ids=static_cast<const int32_t *>(route->data);
    auto * slots=static_cast<int32_t *>(dst->data);
    std::array<std::vector<int>,10> rows;
    bool cold=false;
    for (int t=0;t<x->ne[1];++t) {
        int * pair=slots+2*t;
        for (int j=0;j<2;++j) {
            int id=ids[2*t+j];
            GGML_ASSERT(id>=0 && id<10);
            pair[j]=state.slot[id];
            ++state.accesses;
            if (pair[j]<0) {
                rows[id].push_back(t);
                ++state.misses;
                cold=true;
            }
        }
        // GPU kernels need two distinct valid slots. The mask discards placeholders.
        if (pair[0]<0) pair[0]=pair[1]==0?1:0;
        if (pair[1]<0) pair[1]=pair[0]==0?1:0;
    }
    if (cold) {
        auto * start=static_cast<const float *>(x->data);
        state.pending=std::async(std::launch::async,&hybrid_ffn::compute,&state,
            std::vector<float>(start,start+ggml_nelements(x)),std::move(rows));
    }
}

static void hybrid_finish(ggml_tensor * dst,const ggml_tensor *,const ggml_tensor *,
                          int ith,int,void * data) {
    auto & state=*static_cast<hybrid_ffn *>(data);
    if (ith) return;
    if (!state.pending.valid()) { std::memset(dst->data,0,ggml_nbytes(dst)); return; }
    auto result=state.pending.get();
    GGML_ASSERT(result.size()*sizeof(float)==ggml_nbytes(dst));
    std::memcpy(dst->data,result.data(),ggml_nbytes(dst));
}
