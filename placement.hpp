#pragma once
#include "llama.h"
#include "ggml-backend.h"
#include <cstdlib>
#include <filesystem>
#include <string>
#include <vector>

// The override patterns must live through model loading.
struct host_placement {
    std::vector<std::string> patterns;
    std::vector<llama_model_tensor_buft_override> overrides;
    explicit host_placement(llama_model_params & mp) {
        if (std::getenv("FFN_MERGED") || std::getenv("FFN_RAM_SLOTS") || std::getenv("FFN_HYBRID")) {
            auto host=ggml_backend_dev_buffer_type(ggml_backend_dev_by_type(GGML_BACKEND_DEVICE_TYPE_CPU));
            for (auto & entry:std::filesystem::directory_iterator(std::getenv("FFN_ROUTER_DIR"))) {
                auto stem=entry.path().stem().string();
                if (stem.empty() || stem.find_first_not_of("0123456789")!=std::string::npos ||
                    entry.path().extension()!=".gguf") continue;
                patterns.push_back("^blk\\."+stem+"\\.ffn_(gate|up|down)\\.weight$");
            }
            GGML_ASSERT(!patterns.empty());
            for (auto & pattern:patterns) overrides.push_back({pattern.c_str(),host});
            overrides.push_back({nullptr,nullptr});
            mp.tensor_buft_overrides=overrides.data();
        }
    }
};
