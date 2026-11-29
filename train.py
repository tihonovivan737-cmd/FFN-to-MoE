"""Fit and score one frozen Q8 FFN at a time."""
import argparse
from tqdm import tqdm
import json
import math
from pathlib import Path

import gguf
import numpy as np
import torch
import torch.nn.functional as F
from groups import details, mixed_groups


def load_ffn(tensors, layer):
    m = torch.nn.Module()
    for name in ("up", "gate", "down"):
        t = tensors[f"blk.{layer}.ffn_{name}.weight"]
        width, height = map(int, t.shape)
        linear = torch.nn.Linear(width, height, bias=False, device="cuda", dtype=torch.float16)
        for i in range(0, height, 256):
            arr = gguf.dequantize(t.data[i:i+256], t.tensor_type)
            linear.weight.data[i:i+256].copy_(torch.from_numpy(np.array(arr, copy=True)))
        setattr(m, name+"_proj", linear.requires_grad_(False))
    m.act_fn = F.silu
    return m


def normalize(x):
    return F.normalize(x.float(), dim=-1)*math.sqrt(x.shape[-1])


def inputs(file, width):
    data = np.memmap(file, dtype={".f16": np.float16, ".f32": np.float32}[file.suffix], mode="c")
    if not data.size or data.size % width:
        raise ValueError(f"Invalid activation file {file}")
    return torch.from_numpy(data.reshape(-1, width))


def fit_layer(m, x, test, index, epochs):
    order = mixed_groups(m, x, index)
    targets, dots, norms = [], [], []
    for batch in tqdm(x.split(128), desc="Router targets", unit="batch", leave=False):
        _, y, c = details(m, batch.cuda().half(), order)
        e = (c-y[:, None]).square().mean(-1)
        targets.append(-(e-e.mean(1, keepdim=True))/e.std(1, keepdim=True).clamp_min(1e-8))
        dots.append((c*y[:, None]).sum(-1))
        norms.append(c.square().sum(-1))
    target = torch.cat(targets)
    router = torch.nn.Linear(x.shape[1], 5, device="cuda")
    opt = torch.optim.AdamW(router.parameters(), lr=.001)
    for epoch in range(epochs):
        for ix in tqdm(torch.randperm(len(x)).split(512), desc=f"Layer {index+1} router {epoch+1}/{epochs}", unit="batch", leave=False):
            opt.zero_grad()
            F.mse_loss(router(normalize(x[ix].cuda())), target[ix.cuda()]).backward()
            opt.step()
    with torch.no_grad():
        routes = torch.cat([router(normalize(b.cuda())).argmax(-1) for b in x.split(512)])
        scale = torch.cat(dots).gather(1, routes[:, None]).sum()/torch.cat(norms).gather(1, routes[:, None]).sum().clamp_min(1e-12)
    # Each candidate has a rank-four affine residual from shared activations.
    width, hidden = len(order[0]), x.shape[1]
    a = torch.nn.Parameter(torch.randn(5, width, 4, device="cuda")/math.sqrt(width))
    b = torch.nn.Parameter(torch.zeros(5, 4, hidden, device="cuda"))
    bias = torch.nn.Parameter(torch.zeros(5, hidden, device="cuda"))
    opt = torch.optim.AdamW([a, b, bias], lr=.001)
    def predict(z, c, route):
        result = c[torch.arange(len(z), device=z.device), route]*scale
        for j in range(5):
            ix = route == j
            result[ix] = result[ix] + (z[ix].float() @ a[j]) @ b[j] + bias[j]
        return result
    for epoch in range(3):
        for ix in tqdm(torch.randperm(len(x)).split(256), desc=f"Layer {index+1} correction {epoch+1}/3", unit="batch", leave=False):
            z, y, c = details(m, x[ix].cuda().half(), order)
            opt.zero_grad()
            F.mse_loss(predict(z, c, routes[ix.cuda()]), y).backward()
            opt.step()
    err = energy = correct = 0
    with torch.no_grad():
        for batch in tqdm(test.split(128), desc="Evaluation", unit="batch", leave=False):
            v = batch.cuda()
            z, y, c = details(m, v.half(), order)
            route = router(normalize(v)).argmax(-1)
            correct += (route == (c-y[:, None]).square().mean(-1).argmin(-1)).sum().item()
            err += (predict(z, c, route)-y).square().sum().item()
            energy += y.square().sum().item()
    state = dict(order=[i.cpu() for i in order], weight=router.weight.detach().cpu(),
                 bias=router.bias.detach().cpu(), scale=scale.cpu(), A=a.detach().cpu(),
                 B=b.detach().cpu(), residual_bias=bias.detach().cpu())
    return state, dict(layer=index, train_tokens=len(x), eval_tokens=len(test),
                       relative_squared_error=err/max(energy, 1e-12), oracle_agreement=correct/len(test))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--run", type=Path, default=Path("run"))
    p.add_argument("--epochs", type=int, default=16)
    args = p.parse_args()
    torch.manual_seed(42)
    reader = gguf.GGUFReader(args.model)
    tensors = {t.name:t for t in reader.tensors}
    directory = args.run/"train"
    files = list(directory.glob("*.f16")) or list(directory.glob("*.f32"))
    files.sort(key=lambda f:int(f.stem))
    if not files or args.epochs < 1:
        p.error("capture training activations first and choose positive epochs")
    for file in tqdm(files, desc="Training layers", unit="layer"):
        layer = int(file.stem)
        m = load_ffn(tensors, layer)
        x = inputs(file, m.up_proj.in_features)
        test = inputs(args.run/"eval"/file.name, m.up_proj.in_features)
        state, metrics = fit_layer(m, x, test, layer, args.epochs)
        dst = args.run/f"layer-{layer}.pt"
        torch.save(state, dst.with_suffix(".tmp"))
        dst.with_suffix(".tmp").replace(dst)
        dst.with_suffix(".json").write_text(json.dumps(metrics, indent=2))
        print(metrics, flush=True)
        del m

if __name__ == "__main__":
    main()
