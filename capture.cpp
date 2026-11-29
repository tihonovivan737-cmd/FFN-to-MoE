#include "llama.h"
#include "ggml-backend.h"
#include <algorithm>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <filesystem>
#include <stdexcept>
#include <string>
#include <vector>

struct capture {
    std::vector<std::ofstream> files;
    std::vector<int> hits;
    int stride;
};

static bool collect(ggml_tensor * t, bool ask, void * user) {
    auto & c = *static_cast<capture *>(user);
    int layer = -1;
    char extra;
    if (std::sscanf(t->name, "attn_post_norm-%d%c", &layer, &extra) != 1 ||
        layer < 0 || layer >= int(c.files.size()) || (layer+1)%c.stride) return false;
    if (ask) return true;
    if (t->type != GGML_TYPE_F32 || t->nb[0] != sizeof(float)) std::abort();
    std::vector<float> row(t->ne[0]);
    std::vector<ggml_fp16_t> packed(row.size());
    int n = std::min<int>(8, t->ne[1]);
    for (int i=0; i<n; ++i) {
        int pos = ((2*i+1)*t->ne[1])/(2*n);
        ggml_backend_tensor_get(t, row.data(), pos*t->nb[1], row.size()*sizeof(float));
        ggml_fp32_to_fp16_row(row.data(), packed.data(), row.size());
        c.files[layer].write(reinterpret_cast<const char *>(packed.data()), packed.size()*sizeof(ggml_fp16_t));
        if (!c.files[layer]) std::abort();
    }
    c.hits[layer]++;
    return true;
}

int main(int argc, char **argv) {
    if (argc != 5) throw std::runtime_error("capture MODEL corpus.bin outdir layer_stride");
    llama_backend_init();
    ggml_backend_load_all();
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 999;
    mp.split_mode = LLAMA_SPLIT_MODE_LAYER;
    auto * model = llama_model_load_from_file(argv[1], mp);
    if (!model) return 1;
    int layers = llama_model_n_layer(model);
    capture c{{}, std::vector<int>(layers), std::stoi(argv[4])};
    if (c.stride < 1 || c.stride > layers) return 2;
    std::filesystem::create_directories(argv[3]);
    for (int i=0; i<layers; ++i) {
        c.files.emplace_back();
        if ((i+1)%c.stride == 0)
            c.files.back().open(std::filesystem::path(argv[3])/(std::to_string(i)+".f16"), std::ios::binary);
    }
    auto cp = llama_context_default_params();
    cp.n_ctx = cp.n_batch = cp.n_ubatch = 128;
    cp.cb_eval = collect;
    cp.cb_eval_user_data = &c;
    auto * ctx = llama_init_from_model(model, cp);
    if (!ctx) return 1;
    std::ifstream input(argv[2], std::ios::binary);
    if (!input) return 2;
    uint32_t size;
    int docs = 0;
    const auto total = std::filesystem::file_size(argv[2]);
    uint64_t consumed = 0;
    int previous_percent = -1;
    while (input.read(reinterpret_cast<char *>(&size), 4)) {
        if (!size || size > 131072) return 2;
        std::string doc(size, ' ');
        if (!input.read(doc.data(), size)) return 2;
        std::vector<llama_token> ids(size+16);
        int n = llama_tokenize(llama_model_get_vocab(model), doc.data(), size, ids.data(), ids.size(), true, false);
        if (n < 1) return 2;
        n = std::min(n, 128);
        llama_memory_clear(llama_get_memory(ctx), true);
        auto batch = llama_batch_get_one(ids.data(), n);
        std::vector<int8_t> logits(n, 1);
        batch.logits = logits.data();
        std::fill(c.hits.begin(), c.hits.end(), 0);
        if (llama_decode(ctx, batch)) return 1;
        llama_synchronize(ctx);
        for (int i=c.stride-1; i<layers; i+=c.stride)
            if (c.hits[i] != 1) throw std::runtime_error("missing or duplicated FFN input in backend graph: layer "+std::to_string(i));
        ++docs;
        consumed += sizeof(size) + size;
        int percent = static_cast<int>(100.0 * consumed / total);
        if (percent != previous_percent) {
            int filled = std::min(20, percent / 5);
            std::fprintf(stderr, "\rCapture %s [%s%s] %3d%%  %d docs",
                         argv[2], std::string(filled, '#').c_str(),
                         std::string(20-filled, '-').c_str(), percent, docs);
            previous_percent = percent;
        }
    }
    std::fputc('\n', stderr);
    llama_free(ctx);
    llama_model_free(model);
    llama_backend_free();
    return docs > 0 && input.eof() ? 0 : 2;
}
