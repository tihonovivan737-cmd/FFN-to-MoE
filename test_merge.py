import os
import tempfile
from pathlib import Path
import subprocess
import torch
import numpy as np
import gguf
from merge import layer, pairing, Q8
from train import normalize

sim=np.eye(10)
for i in range(5):
    sim[i,i+5]=sim[i+5,i]=1
assert pairing(sim)==tuple((i,i+5) for i in range(5))
torch.manual_seed(42)
with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
    p=Path(work)
    k,h=int(os.getenv("EXPERT_WIDTH","32")),64
    m=torch.nn.Module()
    m.act_fn=torch.nn.functional.silu
    writer=gguf.GGUFWriter(p/"model.gguf","qwen35")
    for name in ("gate","up","down"):
        dims=(16*k,h) if name=="down" else (h,16*k)
        mod=torch.nn.Linear(*dims,bias=False,device="cuda",dtype=torch.float16).requires_grad_(False)
        setattr(m,name+"_proj",mod)
        writer.add_tensor(f"blk.1.ffn_{name}.weight",gguf.quantize(mod.weight.float().cpu().numpy(),Q8),raw_dtype=Q8)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    order=list(torch.arange(16*k,device="cuda").split([6*k]+[k]*10))
    layer(m,order,torch.randn(96,h),torch.randn(32,h),1,1,64,p)
    reader=gguf.GGUFReader(p/"1.gguf")
    data={t.name:t.data for t in reader.tensors}
    assert data["router"].shape==(5,h)
    assert data["merged_gate"].shape==(11*k,h//32*34)
    exe=Path(os.getenv("GRAPH_EXE","build/llama-cpu/bin/Release/merge_test.exe"))
    if exe.exists():
        x=torch.randn(3,h)
        x.numpy().tofile(p/"x.bin")
        subprocess.run([exe,p/"model.gguf",p/"1.gguf",p/"x.bin",p/"out.bin"],
                       env=dict(os.environ,FFN_MERGED="1"),check=True)
        got=torch.from_numpy(np.fromfile(p/"out.bin",dtype="f4").reshape(3,h))
        def q(v):
            return torch.from_numpy(gguf.dequantize(gguf.quantize(v.contiguous().numpy(),Q8),Q8))
        def deq(t):
            return torch.from_numpy(gguf.dequantize(t,Q8))
        def value(key):
            return torch.tensor(data[key])
        route=(normalize(x)@value("router").T+value("bias")).topk(2,dim=-1).indices
        z=m.act_fn(q(x)@deq(data["merged_gate"]).T)*(q(x)@deq(data["merged_up"]).T)
        down=data["merged_down"].ravel().reshape(11*h,-1)
        shared=z[:,:6*k]
        expected=q(shared)@deq(down[:6*h].reshape(h,-1)).T
        for t,ids in enumerate(route):
            corr=[]
            for j in ids.tolist():
                optional=z[t,(6+j)*k:(7+j)*k]
                expected[t]+=q(optional)@deq(down[(6+j)*h:(7+j)*h]).T
                corr.append(shared[t]@value("a")[j].T@value("b")[j].T+value("offset")[j])
            expected[t]=expected[t]*value("scale")+torch.stack(corr).mean(0)
        torch.testing.assert_close(got,expected,rtol=.003,atol=.00005)
        print("ggml vs reference PASS")
