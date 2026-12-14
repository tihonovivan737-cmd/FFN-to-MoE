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


def fit_layer(m, x, test, index, epochs, groups=8):
    order = mixed_groups(m, x, index, groups)
    return fit_routes(m, x, test, index, epochs, groups, order, groups//8, details)


def fit_routes(m, x, test, index, epochs, groups, order, top, details):
    count = len(order)-1

    def choose(scores):
        return scores.topk(top, dim=1).indices

    def combine(base, parts, route):
        rows = torch.arange(len(base), device=base.device)[:, None]
        return base + parts[rows, route].sum(1)

    def errors(y, base, parts):
        return (base[:, None]+parts-y[:, None]).square().mean(-1)
    targets, dots, norms = [], [], []
    for batch in tqdm(x.split(128), desc="Router targets", unit="batch", leave=False):
        _, y, base, parts = details(m, batch.cuda().half(), order)
        e = errors(y, base, parts)
        targets.append(-(e-e.mean(1, keepdim=True))/e.std(1, keepdim=True).clamp_min(1e-8))

    target = torch.cat(targets)
    router = torch.nn.Linear(x.shape[1], count, device="cuda")
    opt = torch.optim.AdamW(router.parameters(), lr=.001)
    for epoch in range(epochs):
        for ix in tqdm(torch.randperm(len(x)).split(512), desc=f"Layer {index+1} router {epoch+1}/{epochs}", unit="batch", leave=False):
            opt.zero_grad()
            F.mse_loss(router(normalize(x[ix].cuda())), target[ix.cuda()]).backward()
            opt.step()
    with torch.no_grad():
        routes = torch.cat([choose(router(normalize(b.cuda()))) for b in x.split(512)])
        for batch, route in zip(tqdm(x.split(128), desc="Fit joint scale", leave=False), routes.split(128)):
            _, y, base, parts = details(m, batch.cuda().half(), order)
            c = combine(base, parts, route)
            dots.append((c*y).sum())
            norms.append(c.square().sum())
        scale = torch.stack(dots).sum()/torch.stack(norms).sum().clamp_min(1e-12)
    # Each candidate has a rank-four affine residual from shared activations.
    width, hidden = len(order[0]), x.shape[1]
    a = torch.nn.Parameter(torch.randn(count, width, 4, device="cuda")/math.sqrt(width))
    b = torch.nn.Parameter(torch.zeros(count, 4, hidden, device="cuda"))
    bias = torch.nn.Parameter(torch.zeros(count, hidden, device="cuda"))
    opt = torch.optim.AdamW([a, b, bias], lr=.001)
    def predict(z, base, parts, route):
        # Compute all low-rank features once, gather only the selected outputs.
        low = torch.matmul(z.float(), a).transpose(0, 1)
        rows = torch.arange(len(z), device=z.device)[:, None]
        correction = (low[rows, route].unsqueeze(2) @ b[route]).squeeze(2) + bias[route]
        return combine(base, parts, route)*scale + correction.mean(1)
    for epoch in range(3):
        for ix in tqdm(torch.randperm(len(x)).split(256), desc=f"Layer {index+1} correction {epoch+1}/3", unit="batch", leave=False):
            z, y, base, parts = details(m, x[ix].cuda().half(), order)
            opt.zero_grad()
            F.mse_loss(predict(z, base, parts, routes[ix.cuda()]), y).backward()
            opt.step()
    err = energy = correct = 0
    with torch.no_grad():
        for batch in tqdm(test.split(128), desc="Evaluation", unit="batch", leave=False):
            v = batch.cuda()
            z, y, base, parts = details(m, v.half(), order)
            route = choose(router(normalize(v)))
            oracle = choose(-errors(y, base, parts))
            correct += (route[:, :, None] == oracle[:, None, :]).any(-1).sum().item()
            err += (predict(z, base, parts, route)-y).square().sum().item()
            energy += y.square().sum().item()
    state = dict(order=[i.cpu() for i in order], weight=router.weight.detach().cpu(),
                 bias=router.bias.detach().cpu(), scale=scale.cpu(), A=a.detach().cpu(),
                 B=b.detach().cpu(), residual_bias=bias.detach().cpu())
    return state, dict(layer=index, train_tokens=len(x), eval_tokens=len(test),
                       relative_squared_error=err/max(energy, 1e-12), groups=groups, top_k=top,
                       oracle_agreement=correct/(len(test)*top))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("model")
    p.add_argument("--run", type=Path, default=Path("run"))
    p.add_argument("--epochs", type=int, default=16)
    p.add_argument("--activations", type=Path)
    p.add_argument("--groups", type=int, choices=(8,16,24,64), default=8)
    args = p.parse_args()
    torch.manual_seed(42)
    reader = gguf.GGUFReader(args.model)
    tensors = {t.name:t for t in reader.tensors}
    source = args.activations or args.run
    directory = source/"train"
    files = list(directory.glob("*.f16")) or list(directory.glob("*.f32"))
    files.sort(key=lambda f:int(f.stem))
    if not files or args.epochs < 1:
        p.error("capture training activations first and choose positive epochs")
    for file in tqdm(files, desc="Training layers", unit="layer"):
        layer = int(file.stem)
        m = load_ffn(tensors, layer)
        x = inputs(file, m.up_proj.in_features)
        test = inputs(source/"eval"/file.name, m.up_proj.in_features)
        state, metrics = fit_layer(m, x, test, layer, args.epochs, args.groups)
        dst = args.run/f"layer-{layer}.pt"
        torch.save(state, dst.with_suffix(".tmp"))
        dst.with_suffix(".tmp").replace(dst)
        dst.with_suffix(".json").write_text(json.dumps(metrics, indent=2))
        print(metrics, flush=True)
        del m

if __name__ == "__main__":
    main()
