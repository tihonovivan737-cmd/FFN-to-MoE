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
old = """if (auto * w = router_weights(il, layer.ffn_gate))
        return routed_ffn(ctx0, w, cur, layer.ffn_gate, layer.ffn_up, layer.ffn_down);"""
new = """auto gpu = ggml_backend_dev_buffer_type(model.dev_layer(il));
    if (auto * w = router_weights(il, gpu))
        return routed_ffn(ctx0, w, cur, layer.ffn_gate, layer.ffn_up, layer.ffn_down, il, gpu);"""
if new not in src:
    if src.count(old) != 1:
        raise RuntimeError("Unknown router patch revision")
    src = src.replace(old,new)
if path.read_text() != src:
    path.write_text(src)
for name in ("expert_cache.hpp","hybrid.hpp","routed.hpp"):
    shutil.copyfile(Path(__file__).with_name(name),root/name)
