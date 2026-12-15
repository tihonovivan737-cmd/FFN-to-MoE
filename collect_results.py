"""Run from the experiment root. Collect metrics only, without prompts or model weights."""
import json
import subprocess
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

def output(*args):
    try:
        return subprocess.check_output(args, text=True, stderr=subprocess.DEVNULL).strip()
    except (OSError, subprocess.CalledProcessError):
        return None

with ZipFile("qwen-results.zip", "w", ZIP_DEFLATED) as z:
    z.writestr("system.json", json.dumps(dict(
        git=output("git","rev-parse","HEAD"),
        gpu=output("nvidia-smi","--query-gpu=index,name,memory.total,memory.free,driver_version","--format=csv"),
        topology=output("nvidia-smi","topo","-m")),indent=2))
    for root in sorted(Path(".").glob("run*")):
        if not root.is_dir() or root.is_symlink():
            continue
        for path in root.rglob("*"):
            if not path.is_file() or path.is_symlink():
                continue
            if path.name=="predictions.jsonl":
                keys=("task","answer","dense","routed","resident","merged")
                with path.open(encoding="utf-8") as f, z.open(path.as_posix(),"w") as out:
                    for line in f:
                        try:
                            row=json.loads(line)
                        except ValueError:
                            continue
                        out.write((json.dumps({k:row[k] for k in keys if k in row})+"\n").encode())
            elif path.name.endswith("-ppl.log"):
                lines=path.read_text(errors="replace").splitlines()
                z.writestr(path.as_posix(), "\n".join(l[-180:] for l in lines if "Final estimate:" in l or "calculating perplexity over" in l))
            elif path.name=="summary.json" or path.match("layer-*.json") or path.match("*-speed.json") or (path.suffix==".json" and path.stem.isdigit()):
                z.write(path,path.as_posix())
    print(len(z.namelist()),"files in qwen-results.zip")
