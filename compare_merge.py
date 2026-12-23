"""Compare the original Q8 model, 6+2, and paired 6+2 on identical inputs."""
import json
import os
import sys
import tempfile
from pathlib import Path
from compare_tasks import measure, nv, prepare
from hybrid import prompts


def compare(dense, run, merged=None):
    packed=run/"packed"
    for folder in (packed,merged) if merged else (packed,):
        if not (folder/"READY").exists() or len(list(folder.glob("[0-9]*.gguf")))!=32:
            raise RuntimeError(f"Incomplete export {folder}")
    out=Path(tempfile.mkdtemp(prefix="compare-",dir=merged or run))
    print("Results",out,flush=True)
    prompts(out/"prompts",run/"eval.jsonl",0,2)
    base={k:v for k,v in os.environ.items() if not k.startswith("FFN_")}
    modes={
        "dense":(dense,base),
        "resident":(packed/"routed.gguf",dict(base,FFN_ROUTER_DIR=str(packed.resolve()))),
    }
    if merged:
        modes["merged"]=(dense,dict(base,FFN_ROUTER_DIR=str(merged.resolve()),FFN_MERGED="1"))
    results={}
    def save(name):
        print(name,results[name],flush=True)
        (out/"summary.json").write_text(json.dumps(results,indent=2))
    nv.nvmlInit()
    try:
        for name,(model,env) in modes.items():
            ref=out/"resident.tokens" if name=="merged" else "-"
            stats=measure(["build/bin/cache-decode",model,out/"prompts",out/name,ref],env)
            times=list(map(float,(out/f"{name}.times").read_text().split()))
            tokens=(out/f"{name}.tokens").read_text().split()
            if len(times)!=8 or len(tokens)!=512:
                raise RuntimeError("Incomplete decode")
            stats["tokens_per_second"]=512/sum(times)
            if name=="merged":
                stats["matches_of_512"]=sum(a==b for a,b in zip(tokens,ref.read_text().split()))
            results[name]=stats
            save(name)
        rows=prepare(out/"tasks.bin",int(os.getenv("LIMIT","256")))
        for name,(model,env) in modes.items():
            pred=out/f"{name}.answers"
            stats=results[name]
            stats["task_memory"]=measure(["build/bin/choice-eval",model,out/"tasks.bin",pred],env)
            answers=list(map(int,pred.read_text().split()))
            if len(rows)!=len(answers) or not rows:
                raise RuntimeError("Incomplete task evaluation")
            for row,answer in zip(rows,answers):
                row[name]=answer
            stats["accuracy_pct"]={}
            for task in sorted({r["task"] for r in rows})+["Overall"]:
                subset=[r for r in rows if task=="Overall" or r["task"]==task]
                stats["accuracy_pct"][task]=100*sum(r[name]==r["answer"] for r in subset)/len(subset)
            save(name)
            (out/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    finally:
        nv.nvmlShutdown()
    return out


if __name__=="__main__":
    compare(*map(Path,sys.argv[1:]))
