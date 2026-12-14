"""Merge all ten optional 6+2 experts into five pairs, one FFN at a time."""
from functools import lru_cache
from pathlib import Path
import argparse
import json
import gguf
import numpy as np
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment
from tqdm import tqdm
from groups import activation, details
from train import load_ffn, inputs, fit_routes

Q8 = gguf.GGMLQuantizationType.Q8_0


def pairing(sim):
    @lru_cache(None)
    def solve(ids):
        if not ids:
            return 0., ()
        i = ids[0]
        def option(j):
            score, pairs = solve(tuple(k for k in ids[1:] if k != j))
            return score + float(sim[i,j]), ((i,j),) + pairs
        return max(map(option, ids[1:]))
    return solve(tuple(range(10)))[1]


@torch.no_grad()
def merge(m, order, x):
    h, k = x.shape[1], len(order[1])
    if len(order)!=11 or len(order[0])!=6*k or k%32 or any(len(v)!=k for v in order[1:]):
        raise ValueError("Expected 6+2 groups with Q8-aligned widths")
    if not torch.equal(torch.cat(order).sort().values,torch.arange(16*k,device="cuda")):
        raise ValueError("Invalid source partition")
    sim = torch.zeros(10,10,device="cuda")
    for batch in x.split(128):
        parts = details(m,batch.cuda().half(),order)[3]
        unit = F.normalize(parts,dim=-1)
        sim += (unit @ unit.transpose(1,2)).sum(0)
    sim = (sim/len(x)).cpu().numpy()
    pairs = pairing(sim)
    # Match neurons within each pair before averaging SwiGLU projections.
    sample=x.cuda().half()
    z=F.normalize(activation(m,sample).float(),dim=0)
    gate,up,down=m.gate_proj.weight,m.up_proj.weight,m.down_proj.weight.T
    shared=order[0]
    matrices=[[v[shared]] for v in (gate,up,down)]
    for i,j in pairs:
        a,b=order[i+1],order[j+1]
        corr=z[:,a].T @ z[:,b]
        # Up and down may be sign-flipped together without changing a neuron.
        cost=corr.abs()+F.normalize(gate[a].float())@F.normalize(gate[b].float()).T
        _,perm=linear_sum_assignment(cost.cpu().numpy(),maximize=True)
        perm=torch.as_tensor(perm,device="cuda")
        b=b[perm]
        sign=torch.where(corr.gather(1,perm[:,None])<0,-1.,1.)
        g=(gate[a].float()+gate[b].float())/2
        u=(up[a].float()+sign*up[b].float())/2
        d=(down[a].float()+sign*down[b].float())/2
        # Calibrate the merged down projection to the mean of both outputs.
        def act(gg,uu):
            return (F.silu(F.linear(sample,gg.half()))*F.linear(sample,uu.half())).float()
        design=act(g,u)
        target=(act(gate[a],up[a])@down[a].float()+act(gate[b],up[b])@down[b].float())/2
        gram=design.T@design
        ridge=gram.diagonal().mean().clamp_min(1e-8)*.05
        gram.diagonal().add_(ridge)
        d=torch.linalg.solve(gram,design.T@target+ridge*d)
        for bank,value in zip(matrices,(g,u,d)):
            bank.append(value.half())
    raw={}
    banks=[]
    for name,chunks in zip(("gate","up","down"),matrices):
        packed=[]
        for t in chunks:
            if name=="down":
                t=t.T
            arr=t.float().contiguous().cpu().numpy()
            if not np.isfinite(arr).all():
                raise ValueError("Non-finite merged weights")
            packed.append(gguf.quantize(arr,Q8))
        raw[name]=np.concatenate([v.reshape(-1) for v in packed]).reshape(
            h if name=="down" else 11*k,-1)
        banks.append([torch.from_numpy(gguf.dequantize(v,Q8)).cuda().half() for v in packed])
    return raw,banks,dict(pairs=pairs,cosine=sim.tolist(),sample_tokens=len(sample))


def layer(m,order,x,test,index,epochs,samples,dest):
    sample=x[torch.randperm(len(x))[:samples]]
    raw,(gate,up,down),report=merge(m,order,sample)
    g,u=torch.cat(gate),torch.cat(up)
    shared=len(order[0])
    optional=torch.stack(down[1:]).transpose(1,2)
    def outputs(teacher,v,_):
        y=teacher.down_proj(activation(teacher,v)).float()
        z=F.silu(F.linear(v,g))*F.linear(v,u)
        common=z[:,:shared]
        parts=torch.bmm(z[:,shared:].reshape(len(v),5,-1).transpose(0,1),optional)
        return common,y,F.linear(common,down[0]).float(),parts.transpose(0,1).float()
    # The fitter uses the order only for counts and the common block width.
    state,metrics=fit_routes(m,x,test,index,epochs,11,order[:6],2,outputs)
    report.update(metrics)
    report["source_groups"]=16
    report["pair_cosines"]=[report["cosine"][a][b] for a,b in report["pairs"]]
    tmp=dest/f"{index}.tmp"
    writer=gguf.GGUFWriter(tmp,"router")
    for name,arr in raw.items():
        writer.add_tensor("merged_"+name,arr,raw_dtype=Q8)
    for key,value in dict(router=state["weight"],bias=state["bias"],scale=state["scale"].reshape(1),
                          a=state["A"].transpose(1,2),b=state["B"].transpose(1,2),
                          offset=state["residual_bias"]).items():
        if not torch.isfinite(value).all():
            raise ValueError("Non-finite calibration")
        writer.add_tensor(key,value.float().contiguous().numpy())
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    tmp.replace(dest/f"{index}.gguf")
    (dest/f"{index}.json").write_text(json.dumps(report,indent=2))
    print(index,report["pairs"],report["pair_cosines"],flush=True)


def main():
    p=argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("run",type=Path)
    p.add_argument("dest",type=Path)
    p.add_argument("--epochs",type=int,default=16)
    p.add_argument("--samples",type=int,default=4096)
    args=p.parse_args()
    root=args.run
    files=sorted(root.glob("layer-*.pt"))
    if len(files)!=32 or args.samples<1 or args.epochs<1:
        p.error("Expected 32 source layers and positive epochs/samples")
    sources=[Path(args.model),*files]
    for path in files:
        idx=int(path.stem.split("-")[1])
        sources.extend(root/s/f"{idx}.f16" for s in ("train","eval"))
    manifest=dict(epochs=args.epochs,samples=args.samples,
                  inputs={str(f.resolve()):[f.stat().st_size,f.stat().st_mtime_ns] for f in sources})
    config=args.dest/"source.json"
    if args.dest.exists():
        if not config.exists() or json.loads(config.read_text())!=manifest:
            p.error("Select a fresh DEST for different source files or settings")
    else:
        args.dest.mkdir()
        config.write_text(json.dumps(manifest,indent=2))
    reader=gguf.GGUFReader(args.model)
    tensors={t.name:t for t in reader.tensors}
    for path in tqdm(files,desc="Merge 10 -> 5"):
        index=int(path.stem.split("-")[1])
        if (args.dest/f"{index}.gguf").exists() and (args.dest/f"{index}.json").exists():
            continue
        torch.manual_seed(42+index)
        m=load_ffn(tensors,index)
        order=torch.load(path,map_location="cuda",weights_only=True)["order"]
        x,test=[inputs(root/s/f"{index}.f16",m.up_proj.in_features) for s in ("train","eval")]
        layer(m,order,x,test,index,args.epochs,args.samples,args.dest)
        del m
    (args.dest/"READY").touch()


if __name__=="__main__":
    main()
