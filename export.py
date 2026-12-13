"""Create a private-layout Q8 GGUF copy and matching per-layer router files."""
import argparse
from tqdm import tqdm
import shutil
from pathlib import Path
import numpy as np
import torch
import gguf

def main():
    p = argparse.ArgumentParser()
    p.add_argument("model", type=Path)
    p.add_argument("--run", type=Path, default=Path("run"))
    args = p.parse_args()
    reader = gguf.GGUFReader(args.model)
    tensors = {t.name:t for t in reader.tensors}
    root = args.run/"packed"
    root.mkdir(exist_ok=False)
    dst = root/"routed.gguf"
    with args.model.open("rb") as source, dst.open("wb") as dest:
        with tqdm.wrapattr(dest, "write", total=args.model.stat().st_size, desc="Copy GGUF") as progress:
            shutil.copyfileobj(source, progress, length=8*1024*1024)
    files = sorted(args.run.glob("layer-*.pt"))
    if not files:
        raise ValueError("No trained layers")
    with dst.open("r+b") as out:
        for file in tqdm(files, desc="Export", unit="layer"):
            idx = int(file.stem.split("-")[1])
            s = torch.load(file, map_location="cpu", weights_only=True)
            groups = [v.numpy() for v in s["order"]]
            tail = None
            if len(groups) not in (6,41) or len(groups)-1 != len(s["weight"]):
                raise ValueError(f"Unexpected router shape in {file}")
            for name in ("gate", "up", "down"):
                t = tensors[f"blk.{idx}.ffn_{name}.weight"]
                if t.tensor_type != gguf.GGMLQuantizationType.Q8_0:
                    raise ValueError(f"{t.name} requires Q8_0")
                out.seek(t.data_offset)
                if name == "down":
                    # Reorder columns before repacking quantization blocks.
                    matrix = gguf.dequantize(t.data, t.tensor_type)
                    # Keep Q8 blocks intact within each expert. The remainder
                    # goes into the matching sidecar, with padding at EOF of this tensor.
                    width = len(groups[1])
                    aligned = width//32*32
                    if aligned == 0 or len(groups[0]) % 32:
                        raise ValueError(f"Unsupported group width {width}")
                    if aligned != width:
                        ids = np.stack([g[aligned:] for g in groups[1:]])
                        tail = matrix[:,ids].transpose(1,0,2).astype(np.float16)
                    for group in [groups[0]] + [g[:aligned] for g in groups[1:]]:
                        raw = gguf.quantize(np.ascontiguousarray(matrix[:,group]), t.tensor_type)
                        out.write(raw.tobytes())
                    if tail is not None:
                        out.write(bytes(tail.size//32*34))
                    del matrix
                else:
                    for group in groups:
                        out.write(t.data[group].tobytes())
                if out.tell() != t.data_offset+t.data.nbytes:
                    raise ValueError(t.name)
            writer = gguf.GGUFWriter(root/f"{idx}.gguf", "router")
            if tail is not None:
                writer.add_tensor("down_tail", np.ascontiguousarray(tail))
            for key, value in dict(router=s["weight"], bias=s["bias"], scale=s["scale"].reshape(1),
                                  a=s["A"].transpose(1,2), b=s["B"].transpose(1,2),
                                  offset=s["residual_bias"]).items():
                writer.add_tensor(key, value.float().contiguous().numpy())
            writer.write_header_to_file()
            writer.write_kv_data_to_file()
            writer.write_tensors_to_file()
            writer.close()
    (root/"READY").touch()

if __name__ == "__main__":
    main()
