#include "placement.hpp"
#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <stdexcept>
#include <string>
#include <vector>

int main(int argc, char **argv) {
    if (argc != 4) throw std::runtime_error("choice-eval MODEL prompts.bin predictions.txt");
    llama_backend_init();
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    mp.n_gpu_layers = 999;
    std::vector<float> split(llama_max_devices(), 0.f);
    split.at(0) = split.at(1) = 1.f;
    mp.tensor_split = split.data();
    host_placement placement(mp);
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 2048;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    auto vocab = llama_model_get_vocab(model);
    std::vector<llama_token> letters;
    for (char letter = 'A'; letter <= 'H'; ++letter) {
        std::string token = std::string(" ") + letter;
        llama_token id;
        if (llama_tokenize(vocab, token.data(), token.size(), &id, 1, false, false) != 1)
            throw std::runtime_error("Expected a single token for " + token);
        letters.push_back(id);
    }
    std::ifstream in(argv[2], std::ios::binary);
    std::ofstream out(argv[3]);
    if (!in || !out) return 1;
    int done = 0;
    while (in.peek() != EOF) {
        uint32_t size, choices;
        if (!in.read(reinterpret_cast<char*>(&size),4) ||
            !in.read(reinterpret_cast<char*>(&choices),4) ||
            size > 1000000 || choices < 2 || choices > letters.size()) return 1;
        std::string prompt(size, ' ');
        if (!in.read(prompt.data(), size)) return 1;
        std::vector<llama_token> tokens(size+16);
        int n = llama_tokenize(vocab,prompt.data(),size,tokens.data(),tokens.size(),true,false);
        if (n <= 0 || n > 2048) throw std::runtime_error("Prompt outside context limit at row "+std::to_string(done));
        llama_memory_clear(llama_get_memory(ctx),true);
        if (llama_decode(ctx,llama_batch_get_one(tokens.data(),n))) return 1;
        auto * scores = llama_get_logits_ith(ctx,-1);
        if (!scores) return 1;
        auto best = std::max_element(letters.begin(),letters.begin()+choices,
                                     [&](auto a,auto b){ return scores[a]<scores[b]; });
        out << best-letters.begin() << '\n';
        if (++done % 25 == 0) std::cerr << "\rScored " << done << " questions" << std::flush;
    }
    std::cerr << "\rScored " << done << " questions\n";
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return done && out.good() ? 0 : 1;
}
