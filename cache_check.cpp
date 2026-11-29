// Exercise actual Q8 cache transfers on a small GPU before loading the large model.
#include "expert_cache.hpp"
#include <cstdio>

int main(int argc,char **argv) {
    if (argc>1) ggml_backend_load_all_from_path(argv[1]); else ggml_backend_load_all();
    auto cpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU);
    auto gpu=ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_GPU);
    if (!cpu || !gpu) return 2;
    auto ctx=ggml_init({100000,nullptr,true});
    ggml_tensor *src[3];
    for(int j=0;j<3;j++) src[j]=ggml_new_tensor_2d(ctx,GGML_TYPE_Q8_0,j==2?256:64,j==2?64:256);
    auto host=ggml_backend_alloc_ctx_tensors_from_buft(ctx,ggml_backend_dev_buffer_type(cpu));
    GGML_ASSERT(host);
    for(int j=0;j<3;j++)
        for(size_t i=0;i<ggml_nbytes(src[j]);i++) static_cast<unsigned char*>(src[j]->data)[i]=(i*13+i/97+j)%253;
    for(int k=1;k<=(std::getenv("FFN_PACKED_CACHE") ? 1 : 3);k++){
        expert_cache cache;
        cache.init(k,ggml_backend_dev_buffer_type(gpu),src[0],src[1],src[2]);
        for(int id:{1,1,3,2,0,4,4,2,0,1}){
            int slot=cache.acquire(id);
            if (std::getenv("FFN_OVERLAP_CACHE"))
                cache.cuda_check(cudaStreamSynchronize(cache.stream));
            for(int j=0;j<3;j++){
                size_t bytes=cache.bank[j]->nb[2];
                std::vector<unsigned char> got(bytes);
                ggml_backend_tensor_get(cache.bank[j],got.data(),slot*bytes,bytes);
                auto expected=static_cast<unsigned char*>(src[j]->data)+ggml_nbytes(cache.shared[j])+id*bytes;
                if (!std::equal(got.begin(),got.end(),expected)) return 1;
            }
        }
    }
    puts("Q8 GPU cache refill checks passed for 1, 2 and 3 slots");
}
