"""Exercise Q8 loading, grouping, fitting, scoring and export on tiny synthetic weights."""
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np

rng = np.random.default_rng(7)
with tempfile.TemporaryDirectory() as work:
    root = Path(work)
    model = root/"tiny.gguf"
    writer = gguf.GGUFWriter(model, "qwen35")
    qt = gguf.GGMLQuantizationType.Q8_0
    for name, shape in [("up",(256,64)), ("gate",(256,64)), ("down",(64,256))]:
        vals = rng.normal(0,.05,shape).astype("f4")
        writer.add_tensor(f"blk.1.ffn_{name}.weight",gguf.quantize(vals,qt),raw_dtype=qt)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    for split in ("train","eval"):
        (root/split).mkdir()
        rng.normal(size=(128,64)).astype("f2").tofile(root/split/"1.f16")
    for script, opts in [("train.py",["--epochs","2"]), ("export.py",[])]:
        subprocess.run([sys.executable,script,str(model),"--run",work,*opts],check=True)
    assert (root/"packed"/"READY").exists()
