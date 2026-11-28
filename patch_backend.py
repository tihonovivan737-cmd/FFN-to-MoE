from pathlib import Path
import shutil

root = Path("llama.cpp/src/models")
path = root/"qwen35.cpp"
src = path.read_text()
anchor = "graph::build_layer_ffn(ggml_tensor * cur, const int il) {"
if '#include "routed.hpp"' not in src:
    if src.count(anchor) != 1:
        raise RuntimeError("Unsupported llama.cpp qwen35 graph revision")
    src = '#include "routed.hpp"\n'+src.replace(anchor, anchor+'''
    const auto & layer = model.layers[il];
    if (auto * w = router_weights(il, layer.ffn_gate))
        return routed_ffn(ctx0, w, cur, layer.ffn_gate, layer.ffn_up, layer.ffn_down);
''')
    path.write_text(src)
shutil.copyfile("routed.hpp",root/"routed.hpp")
