#include "placement.hpp"
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <filesystem>
#include <fstream>
#include <iostream>
#include <string>
#include <vector>

struct trace_state { std::ofstream file; int doc=0, step=0; };
static void log_without_debug(ggml_log_level level, const char * text, void *) {
    if (level != GGML_LOG_LEVEL_DEBUG) std::fputs(text, stderr);
}
static bool trace(ggml_tensor * t,bool ask,void * user) {
    int layer; char tail;
    if (std::sscanf(t->name,"expert-route-%d%c",&layer,&tail)!=1) return false;
    if (ask) return true;
    GGML_ASSERT(t->type==GGML_TYPE_I32);
    std::vector<int32_t> ids(ggml_nelements(t));
    ggml_backend_tensor_get(t,ids.data(),0,ids.size()*sizeof(int32_t));
    auto & s=*static_cast<trace_state *>(user);
    for (int id:ids) s.file<<s.doc<<' '<<s.step<<' '<<layer<<' '<<id<<'\n';
    return true;
}

int main(int argc,char **argv) {
    if (argc!=5) return 2; // model, prompts directory, output prefix, reference tokens or "-"
    llama_log_set(log_without_debug, nullptr);
    llama_backend_init();
    ggml_backend_load_all();
    auto mp=llama_model_default_params();
    mp.n_gpu_layers=999;
    mp.split_mode=LLAMA_SPLIT_MODE_LAYER;
    std::vector<float> split(llama_max_devices());
    split.at(0)=split.at(1)=1;
    mp.tensor_split=split.data();
    host_placement placement(mp);
    auto model=llama_model_load_from_file(argv[1],mp);
    if (!model) return 1;
    std::string prefix=argv[3];
    trace_state state;
    auto cp=llama_context_default_params();
    cp.n_ctx=512;
    cp.n_batch=cp.n_ubatch=1;
    if (std::getenv("FFN_TRACE")) {
        state.file.open(prefix+".routes");
        if (!state.file) return 1;
        cp.cb_eval=trace;
        cp.cb_eval_user_data=&state;
    }
    auto ctx=llama_init_from_model(model,cp);
    if (!ctx) return 1;
    auto vocab=llama_model_get_vocab(model);
    bool replay=std::string(argv[4])!="-";
    std::ifstream reference;
    if (replay) reference.open(argv[4]);
    std::ofstream predictions(prefix+".tokens"), timings(prefix+".times");
    if (!predictions || !timings || (replay && !reference)) return 1;
    std::vector<std::filesystem::path> docs;
    for (auto & p:std::filesystem::directory_iterator(argv[2])) docs.push_back(p.path());
    std::sort(docs.begin(),docs.end());
    for (auto & path:docs) {
        std::ifstream f(path,std::ios::binary);
        std::string prompt((std::istreambuf_iterator<char>(f)),{});
        std::vector<llama_token> ids(prompt.size()+16);
        int n=llama_tokenize(vocab,prompt.data(),prompt.size(),ids.data(),ids.size(),true,false);
        GGML_ASSERT(n>0);
        n=std::min(n,96);
        llama_memory_clear(llama_get_memory(ctx),true);
        for (int i=0;i<n;++i) {
            state.step=i-n;
            if (llama_decode(ctx,llama_batch_get_one(&ids[i],1))) return 1;
            llama_synchronize(ctx);
        }
        auto greedy=[&](){
            auto logits=llama_get_logits_ith(ctx,-1);
            return llama_token(std::max_element(logits,logits+llama_vocab_n_tokens(vocab))-logits);
        };
        llama_token next=greedy();
        auto start=std::chrono::steady_clock::now();
        for (state.step=0;state.step<64;++state.step) {
            predictions<<next<<' ';
            if (replay && !(reference>>next)) return 1;
            if (llama_decode(ctx,llama_batch_get_one(&next,1))) return 1;
            next=greedy();
        }
        double seconds=std::chrono::duration<double>(std::chrono::steady_clock::now()-start).count();
        timings<<seconds<<'\n';
        predictions<<'\n';
        std::cerr<<"Prompt "<<++state.doc<<"/"<<docs.size()<<"  "<<64/seconds<<" tok/s\n";
    }
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return 0;
}
