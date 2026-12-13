#pragma once
#include "ggml-alloc.h"
#include "ggml-backend.h"
#include <array>
#include <map>
#include <vector>
#include <algorithm>
#include <cstring>
#include <cstdio>
#include <cstdlib>
#include <cuda_runtime_api.h>

// Used only by the single-sequence, synchronized decode experiment.
struct expert_cache {
    std::array<ggml_tensor *,3> shared{}, bank{}, source{};
    std::vector<int> experts, ages;
    int clock = 0;
    int expert_count = 5;
    int top_k = 1;
    bool packed = false;
    int device = -1;
    cudaStream_t stream = nullptr;
    void * pinned = nullptr;
    void * device_block = nullptr;
    size_t stride = 0;
    std::array<size_t, 3> offsets{}, sizes{};

    static void cuda_check(cudaError_t error) {
        if (error != cudaSuccess) {
            std::fprintf(stderr, "CUDA cache error: %s\n", cudaGetErrorString(error));
            std::abort();
        }
    }

    void init(int capacity, ggml_backend_buffer_type_t gpu,
              ggml_tensor * gate, ggml_tensor * up, ggml_tensor * down, int count=5) {
        expert_count=count;
        top_k=count/5;
        source = {gate,up,down};
        experts.assign(capacity,-1);
        ages.assign(capacity,0);
        auto * ctx = ggml_init({8*ggml_tensor_overhead()+4096,nullptr,true});
        const auto h=gate->ne[0], k=gate->ne[1]/(8*top_k), shared_width=3*k*top_k, aligned=k/32*32;
        for (int j=0; j<3; ++j) {
            GGML_ASSERT(ggml_backend_buffer_is_host(source[j]->buffer));
            auto type=source[j]->type;
            shared[j]=ggml_new_tensor_2d(ctx,type,j==2?shared_width:h,j==2?h:shared_width);
            bank[j]=ggml_new_tensor_3d(ctx,type,j==2?aligned:h,j==2?h:k,capacity);
        }
        packed = std::getenv("FFN_PACKED_CACHE") != nullptr;
        if (packed) {
            // Packed layout uses a single expert slot for a single transfer.
            GGML_ASSERT(capacity == 1 && count==5);
            const char * name = ggml_backend_dev_name(ggml_backend_buft_get_device(gpu));
            GGML_ASSERT(std::sscanf(name, "CUDA%d", &device) == 1);
            cuda_check(cudaSetDevice(device));
            const size_t alignment = ggml_backend_buft_get_alignment(gpu);
            for (int j=0; j<3; ++j) {
                stride = (stride + alignment - 1) / alignment * alignment;
                offsets[j] = stride;
                sizes[j] = bank[j]->nb[2];
                stride += ggml_backend_buft_get_alloc_size(gpu, bank[j]);
            }
            auto * shared_ctx = ggml_init({4*ggml_tensor_overhead()+4096,nullptr,true});
            for (int j=0; j<3; ++j)
                shared[j] = ggml_dup_tensor(shared_ctx, shared[j]);
            auto * buf = ggml_backend_alloc_ctx_tensors_from_buft(shared_ctx, gpu);
            GGML_ASSERT(buf);
            ggml_backend_buffer_set_usage(buf, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            auto * slots = ggml_backend_buft_alloc_buffer(gpu, stride);
            GGML_ASSERT(slots);
            ggml_backend_buffer_set_usage(slots, GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
            device_block = ggml_backend_buffer_get_base(slots);
            for (int j=0; j<3; ++j)
                GGML_ASSERT(ggml_backend_tensor_alloc(slots, bank[j],
                    static_cast<char *>(device_block)+offsets[j]) == GGML_STATUS_SUCCESS);
            cuda_check(cudaHostAlloc(&pinned, 5*stride, cudaHostAllocPortable));
            for (int expert=0; expert<5; ++expert)
                for (int j=0; j<3; ++j)
                    std::memcpy(static_cast<char *>(pinned)+expert*stride+offsets[j],
                        static_cast<const char *>(source[j]->data)+ggml_nbytes(shared[j])+expert*sizes[j],
                        sizes[j]);
            cuda_check(cudaStreamCreateWithFlags(&stream,cudaStreamNonBlocking));
            for (int j=0; j<3; ++j)
                ggml_backend_tensor_set(shared[j],source[j]->data,0,ggml_nbytes(shared[j]));
            return;
        }
        auto * buf=ggml_backend_alloc_ctx_tensors_from_buft(ctx,gpu);
        GGML_ASSERT(buf);
        ggml_backend_buffer_set_usage(buf,GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        for (int j=0; j<3; ++j)
            ggml_backend_tensor_set(shared[j],source[j]->data,0,ggml_nbytes(shared[j]));
    }

    int acquire(int expert) {
        GGML_ASSERT(expert>=0 && expert<expert_count);
        auto it=std::find(experts.begin(),experts.end(),expert);
        int slot=int(it-experts.begin());
        if (it==experts.end()) {
            slot=int(std::min_element(ages.begin(),ages.end())-ages.begin());
            if (packed) {
                cuda_check(cudaSetDevice(device));
                cuda_check(cudaMemcpyAsync(device_block, static_cast<char *>(pinned)+expert*stride,
                    stride, cudaMemcpyHostToDevice, stream));
                // The overlap path waits in a separate graph node after shared computation.
                if (!std::getenv("FFN_OVERLAP_CACHE"))
                    cuda_check(cudaStreamSynchronize(stream));
            } else for (int j=0; j<3; ++j) {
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

static void wait_cache_slot(ggml_tensor * dst, const ggml_tensor * slot,
                            const ggml_tensor *, int ith, int, void * userdata) {
    GGML_ASSERT(ith == 0 && ggml_nelements(slot) == 1);
    auto & cache = *static_cast<expert_cache *>(userdata);
    cache.cuda_check(cudaSetDevice(cache.device));
    cache.cuda_check(cudaStreamSynchronize(cache.stream));
    *static_cast<int32_t *>(dst->data) = *static_cast<const int32_t *>(slot->data);
}

static void select_cache_slot(ggml_tensor * dst,const ggml_tensor * route,
                              int ith,int,void * userdata) {
    GGML_ASSERT(ith==0 && route->type==GGML_TYPE_I32);
    auto & cache=*static_cast<expert_cache *>(userdata);
    GGML_ASSERT(ggml_nelements(route)==cache.top_k);
    auto * ids=static_cast<const int32_t *>(route->data);
    auto * slots=static_cast<int32_t *>(dst->data);
    // Protect existing members of this whole top-k set from eviction.
    for (int i=0; i<cache.top_k; ++i) {
        auto it=std::find(cache.experts.begin(),cache.experts.end(),ids[i]);
        if (it!=cache.experts.end()) cache.ages[it-cache.experts.begin()]=++cache.clock;
    }
    for (int i=0; i<cache.top_k; ++i) slots[i]=cache.acquire(ids[i]);
}
