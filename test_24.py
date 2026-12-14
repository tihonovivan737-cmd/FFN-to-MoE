"""Exercise 9+3 training, Q8 export and numerical reconstruction at Qwen's width."""
import subprocess
import sys
import tempfile
from pathlib import Path

import gguf
import numpy as np
import torch

rng = np.random.default_rng(42)
width, hidden = 17408, 64
qt = gguf.GGMLQuantizationType.Q8_0


def tensor_map(path):
    reader = gguf.GGUFReader(path)
    return reader, {t.name: t for t in reader.tensors}


with tempfile.TemporaryDirectory(ignore_cleanup_errors=True) as work:
    root = Path(work)
    model = root / "tiny.gguf"
    writer = gguf.GGUFWriter(model, "qwen35")
    for name, shape in (("up", (width, hidden)), ("gate", (width, hidden)),
                        ("down", (hidden, width))):
        values = rng.normal(0, .05, shape).astype("f4")
        writer.add_tensor(f"blk.1.ffn_{name}.weight",
                          gguf.quantize(values, qt), raw_dtype=qt)
    writer.write_header_to_file()
    writer.write_kv_data_to_file()
    writer.write_tensors_to_file()
    writer.close()
    for split in ("train", "eval"):
        (root / split).mkdir()
        rng.normal(size=(64, hidden)).astype("f2").tofile(root / split / "1.f16")
    subprocess.run([sys.executable, "train.py", str(model), "--run", work,
                    "--epochs", "1", "--groups", "24"], check=True)
    state = torch.load(root / "layer-1.pt", weights_only=True)
    groups = [v.numpy() for v in state["order"]]
    assert len(groups) == 16 and len(groups[0]) == 6528
    assert sorted(map(len, groups[1:])) == [725]*10 + [726]*5
    np.testing.assert_array_equal(np.sort(np.concatenate(groups)), np.arange(width))
    assert tuple(state["weight"].shape) == (15, hidden)

    # Every per-expert contribution must agree with direct slicing, including
    # unequal sizes. This catches accidental reshaping across group boundaries.
    from train import load_ffn
    from groups import details
    reader, source = tensor_map(model)
    m = load_ffn(source, 1)
    x = torch.randn(4, hidden, device="cuda", dtype=torch.float16)
    with torch.no_grad():
        shared, dense, base, parts = details(m, x, [a.cuda() for a in state["order"]])
        z = m.act_fn(m.gate_proj(x))*m.up_proj(x)
        reference_base = torch.nn.functional.linear(z[:, groups[0]], m.down_proj.weight[:, groups[0]]).float()
        torch.testing.assert_close(base, reference_base, rtol=2e-3, atol=1e-4)
        torch.testing.assert_close(dense, m.down_proj(z).float())
        for i, group in enumerate(groups[1:]):
            direct = torch.nn.functional.linear(z[:, group], m.down_proj.weight[:, group]).float()
            torch.testing.assert_close(parts[:, i], direct, rtol=2e-3, atol=1e-4)
    del m, x, reader, source
    torch.cuda.empty_cache()

    subprocess.run([sys.executable, "export.py", str(model), "--run", work], check=True)
    assert (root / "packed" / "READY").is_file()
    original_reader, original = tensor_map(model)
    packed_reader, packed = tensor_map(root / "packed" / "routed.gguf")
    side_reader, side = tensor_map(root / "packed" / "1.gguf")
    assert side["router"].data.shape == (15, hidden)
    # gate/up tail stores individually quantized rows in the sidecar.
    for name in ("gate", "up"):
        original_raw = original[f"blk.1.ffn_{name}.weight"].data
        packed_raw = packed[f"blk.1.ffn_{name}.weight"].data
        tail = side[f"{name}_tail"].data
        assert tail.shape[0:2] == (15, 22)
        np.testing.assert_array_equal(packed_raw[:6528], original_raw[groups[0]])
        for i, group in enumerate(groups[1:]):
            start = 6528 + 704*i
            np.testing.assert_array_equal(packed_raw[start:start+704], original_raw[group[:704]])
            np.testing.assert_array_equal(tail[i, :len(group)-704], original_raw[group[704:]])
    ref = gguf.dequantize(original["blk.1.ffn_down.weight"].data, qt)
    raw = packed["blk.1.ffn_down.weight"].data.reshape(-1)
    tail = side["down_tail"].data
    assert tail.shape == (15, hidden, 22)
    offset = hidden*6528//32*34
    nbytes = hidden*704//32*34
    for i, group in enumerate(groups[1:]):
        main = gguf.dequantize(raw[offset:offset+nbytes].reshape(hidden,-1), qt)
        actual = np.concatenate((main, tail[i, :, :len(group)-704]), axis=1)
        # Requantization after column reorder can introduce at most a little more than one Q8 step.
        np.testing.assert_allclose(actual, ref[:, group], atol=.002)
        offset += nbytes
    graph_exe = Path("build/llama-cpu/bin/Release/test_24_graph.exe")
    if graph_exe.exists():
        x_np = rng.normal(size=(3, hidden)).astype("f4")
        (root / "x.bin").write_bytes(x_np.tobytes())
        subprocess.run([str(graph_exe), str(root/"packed"/"routed.gguf"),
                        str(root/"packed"/"1.gguf"), str(root/"x.bin"),
                        str(root/"out.bin")], check=True)
        got = np.fromfile(root/"out.bin", dtype=np.float32).reshape(3, hidden)
        x_cpu = torch.from_numpy(x_np)
        gate_all = torch.from_numpy(gguf.dequantize(original["blk.1.ffn_gate.weight"].data, qt))
        up_all = torch.from_numpy(gguf.dequantize(original["blk.1.ffn_up.weight"].data, qt))
        normalized = torch.nn.functional.normalize(x_cpu,dim=-1)*hidden**.5
        routes = (normalized@state["weight"].T + state["bias"]).topk(3,dim=1).indices
        scale=state["scale"]
        # Reconstruct the exact exported Q8 down matrices, including shared.
        raw_bytes = packed["blk.1.ffn_down.weight"].data.reshape(-1)
        shared_bytes = hidden*6528//32*34
        shared_down = torch.from_numpy(gguf.dequantize(raw_bytes[:shared_bytes].reshape(hidden,-1), qt))
        downs=[]
        offset=shared_bytes
        for i, group in enumerate(groups[1:]):
            main = gguf.dequantize(raw_bytes[offset:offset+nbytes].reshape(hidden,-1),qt)
            downs.append(torch.from_numpy(np.concatenate((main,tail[i,:,:len(group)-704]),axis=1)))
            offset += nbytes
        def q8(value):
            v = np.ascontiguousarray(value.detach().numpy().reshape(1,-1))
            return torch.from_numpy(gguf.dequantize(gguf.quantize(v, qt), qt).reshape(-1))
        expected=[]
        for row, selected in zip(x_cpu,routes):
            row_q=q8(row)
            z = torch.nn.functional.silu(row_q@gate_all[groups[0]].T)*(row_q@up_all[groups[0]].T)
            result=shared_down@q8(z)
            corrections=[]
            for idx in selected.tolist():
                group=groups[idx+1]
                optional=torch.nn.functional.silu(row_q@gate_all[group].T)*(row_q@up_all[group].T)
                result += downs[idx][:,:704]@q8(optional[:704]) + downs[idx][:,704:]@optional[704:]
                corrections.append((z@state["A"][idx])@state["B"][idx]+state["residual_bias"][idx])
            expected.append(result*scale+torch.stack(corrections).mean(0))
        print("got", got[0,:8]); print("expected", torch.stack(expected)[0,:8]); print("scale", scale, "routes", routes)
        torch.testing.assert_close(torch.from_numpy(got),torch.stack(expected),rtol=3e-3,atol=2e-5)
        print("CPU ggml graph agrees with PyTorch reference")
        del raw_bytes, shared_down, downs
    del original_raw, packed_raw, original, packed, side, original_reader, packed_reader, side_reader, ref, raw, tail
print("9+3 synthetic GPU training and export reconstruction passed")
