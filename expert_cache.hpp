#pragma once
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <array>
#include <map>
#include <vector>
#include <algorithm>

// Used only by the single-sequence, synchronized decode experiment.
struct expert_cache {
    std::array<ggml_tensor *,3> shared{}, bank{}, source{};
    std::vector<int> experts, ages;
    int clock = 0;

    void init(int capacity, ggml_backend_buffer_type_t gpu,
              ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down) {
        source = {gate,up,down};
        experts.assign(capacity,-1);
        ages.assign(capacity,0);
        auto * ctx = ggml_init({8*ggml_tensor_overhead()+4096,nullptr,true});
        const auto h=gate->ne[0], k=gate->ne[1]/8;
        for (int j=0; j<3; ++j) {
            GGML_ASSERT(ggml_backend_buffer_is_host(source[j]->buffer));
            auto type=source[j]->type;
            shared[j]=ggml_new_tensor_2d(ctx,type,j==2?3*k:h,j==2?h:3*k);
            bank[j]=ggml_new_tensor_3d(ctx,type,j==2?k:h,j==2?h:k,capacity);
        }
        auto * buf=ggml_backend_alloc_ctx_tensors_from_buft(ctx,gpu);
        GGML_ASSERT(buf);
        ggml_backend_buffer_set_usage(buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int j=0; j<3; ++j)
            ggml_backend_tensor_set(shared[j],source[j]->data,0,ggml_nbytes(shared[j]));
    }

    int acquire(int expert) {
        GGML_ASSERT(expert>=0 && expert<5);
        auto it=std::find(experts.begin(),experts.end(),expert);
        int slot=int(it-experts.begin());
        if (it==experts.end()) {
            slot=int(std::min_element(ages.begin(),ages.end())-ages.begin());
            for (int j=0; j<3; ++j) {
                size_t bytes=bank[j]->nb[2];
                auto * src=static_cast<const char *>(source[j]->data)
                          +ggml_nbytes(shared[j])+expert*bytes;
                ggml_backend_tensor_set(bank[j],src,slot*bytes,bytes);
            }
            experts[slot]=expert;
        }
        ages[slot]=++clock;
        return slot;
    }
};

static void select_cache_slot(ggml_tensor * dst,const ggml_tensor * route,
                              int ith,int,void * userdata) {
    GGML_ASSERT(ith==0 && route->type==GGML_TYPE_I32 && ggml_nelements(route)==1);
    auto & cache=*static_cast<expert_cache *>(userdata);
    *static_cast<int32_t *>(dst->data)=cache.acquire(*static_cast<const int32_t *>(route->data));
}
