#include "routed.hpp"
#include "ggml-cpu.h"
#include <fstream>
#include <vector>
int main(int argc, char ** argv) {
    if (argc != 5) return 2;
    ggml_context * model = nullptr, * w = nullptr;
    auto * mm = gguf_init_from_file(argv[1], { false, &model });
    auto * wm = gguf_init_from_file(argv[2], { false, &w });
    if (!mm || !wm || !model || !w) return 3;
    auto * g = ggml_init({ 256*1024*1024, nullptr, false });
    auto * gate = ggml_get_tensor(model, "blk.1.ffn_gate.weight");
    auto * up = ggml_get_tensor(model, "blk.1.ffn_up.weight");
    auto * down = ggml_get_tensor(model, "blk.1.ffn_down.weight");
    auto * x = ggml_new_tensor_2d(g, GGML_TYPE_F32, gate->ne[0], 3);
    std::ifstream input(argv[3], std::ios::binary);
    input.read(static_cast<char *>(x->data), ggml_nbytes(x));
    if (!input) return 4;
    auto * output = routed_ffn(g,w,x,gate,up,down,1,nullptr);
    auto * graph = ggml_new_graph_custom(g,4096,false);
    ggml_build_forward_expand(graph,output);
    auto status = ggml_graph_compute_with_ctx(g,graph,4);
    if (status != GGML_STATUS_SUCCESS) return 5;
    std::ofstream out(argv[4], std::ios::binary);
    out.write(static_cast<const char *>(output->data),ggml_nbytes(output));
    return out ? 0 : 6;
}
