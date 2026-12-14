"""Exercise Q8 loading, grouping, fitting, scoring and export on tiny synthetic weights."""
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np

rng = np.random.default_rng(7)
def check(groups, width):
    with tempfile.TemporaryDirectory() as work:
        root = Path(work)
        model = root/"tiny.gguf"
        writer = gguf.GGUFWriter(model, "qwen35")
        qt = gguf.GGMLQuantizationType.Q8_0
        for name, shape in [("up",(width,64)), ("gate",(width,64)), ("down",(64,width))]:
            vals = rng.normal(0,.05,shape).astype("f4")
            writer.add_tensor(f"blk.1.ffn_{name}.weight",gguf.quantize(vals,qt),raw_dtype=qt)
        writer.write_header_to_file()
        writer.write_kv_data_to_file()
        writer.write_tensors_to_file()
        writer.close()
        for split in ("train","eval"):
            (root/split).mkdir()
            rng.normal(size=(128,64)).astype("f2").tofile(root/split/"1.f16")
        for script, opts in [("train.py",["--epochs","2","--groups",str(groups)]), ("export.py",[])]:
            subprocess.run([sys.executable,script,str(model),"--run",work,*opts],check=True)
        assert (root/"packed"/"READY").exists()

        validate(root, groups)

def validate(root, groups):
    model = root/'tiny.gguf'
    qt = gguf.GGMLQuantizationType.Q8_0
    side = {t.name:t for t in gguf.GGUFReader(root/"packed"/"1.gguf").tensors}
    assert side["router"].data.shape == (groups*5//8,64)
    if groups == 64:
        import torch
        order = torch.load(root/"layer-1.pt", weights_only=True)["order"]
        src = gguf.GGUFReader(model).tensors[-1]
        ref = gguf.dequantize(src.data,qt)
        tail = side["down_tail"].data
        packed = gguf.GGUFReader(root/"packed"/"routed.gguf").tensors[-1].data.ravel()
        start = 64*len(order[0])//32*34
        for i, group in enumerate(order[1:]):
            end = start+64*(len(group)//32)*34
            main = gguf.dequantize(packed[start:end].reshape(64,-1),qt)
            actual = np.concatenate([main,tail[i]], axis=1)
            np.testing.assert_allclose(actual,ref[:,group.numpy()],atol=.002)
            start=end

check(8,256)
check(16,17408)
check(64,17408)
