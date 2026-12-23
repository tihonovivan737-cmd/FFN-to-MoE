"""Remove only known temporary artifacts from the new compact run."""
import json
import os
import sys
from pathlib import Path
from suite_results import SCHEMES

LAYERS = range(1,64,2)


def cleanup(root,stage,key,model):
    root=root.resolve(strict=True)
    if not key or (root/".new-suite").read_text()!=key:
        raise RuntimeError("Not the current suite")
    report=json.loads((root/"results.json").read_text())
    def require(files):
        for f in files:
            if f.resolve()!=f or not f.is_file() or (f.name!="READY" and f.stat().st_size==0) or f==model:
                raise RuntimeError(f"Unsafe or missing file: {f}")
    def packed(folder):
        return [folder/f"{layer}.gguf" for layer in LAYERS]
    if stage=="activations":
        for n,name in SCHEMES.items():
            if len(report["layers"][name])!=32 or name+": check calibration" in report["missing"]:
                raise RuntimeError(f"Incomplete training: {name}")
            require([root/f"g{n}"/f"layer-{i}.pt" for i in LAYERS])
        merged=root/"g16"/"merged-five"
        require([merged/"READY",*packed(merged),*[merged/f"{i}.json" for i in LAYERS]])
        files=[root/"g16"/part/f"{i}.f16" for part in ("train","eval") for i in LAYERS]
    else:
        n=int(stage)
        name=SCHEMES[n]
        needed={name}
        if n in (8,64):
            needed.add("cache_"+name)
        if n==16 and report["status"]!="complete":
            raise RuntimeError("Final report incomplete")
        if not needed.issubset(report["series"]) or any(
                x.startswith(tuple(needed)) or x.startswith("question sets") for x in report["missing"]):
            raise RuntimeError(f"Keep export: check results for {name}")
        folder=root/f"g{n}"/"packed"
        files=[folder/"READY",folder/"routed.gguf",*packed(folder)]
    require(files)
    size=sum(p.stat().st_size for p in files)
    for path in files:
        path.unlink()
    if stage!="activations" and not any(folder.iterdir()):
        folder.rmdir()
    print(f"Released {size/1e9:.2f} GB from {stage}")


if __name__=="__main__":
    cleanup(Path(os.environ["SUITE"]),sys.argv[1],os.environ["SUITE_KEY"],
            Path(os.environ["MODEL"]).resolve(strict=True))
