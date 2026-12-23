"""Profile the frozen 6+2 export, then benchmark fixed CPU/GPU placements."""
import json
import os
import tempfile
from pathlib import Path
from collections import Counter


def allocate(counts, budget):
    # All expert matrices cost the same. Keep two distinct GPU slots per layer.
    if not 2*len(counts) <= budget <= 10*len(counts):
        raise ValueError("Invalid total number of resident optional experts")
    ranks = {l: sorted(range(10), key=lambda e: (-c[e],e)) for l,c in counts.items()}
    plan = {l: ids[:2] for l,ids in ranks.items()}
    remaining = sorted((-counts[l][e],l,e) for l,ids in ranks.items() for e in ids[2:])
    for _,l,e in remaining[:budget-2*len(plan)]:
        plan[l].append(e)
    return plan


def prompts(path, source, start, size):
    path.mkdir()
    used = Counter()
    for line in source.read_text(encoding="utf8").splitlines():
        row=json.loads(line)
        d=row["domain"]
        i=used[d]
        used[d]+=1
        if start<=i<start+size:
            (path/f"{i:04}-{d}.txt").write_text(row["text"],encoding="utf8")
    if len(list(path.iterdir()))!=4*size:
        raise ValueError("Need more prompts for each domain")


def main():
    from compare_tasks import measure, nv, prepare
    run=Path(os.environ.get("RUN","run-16-fp16")).resolve()
    packed=run/"packed"
    layers=sorted(int(p.stem) for p in packed.glob("*.gguf") if p.stem.isdigit())
    if not (packed/"READY").exists() or len(layers)!=32 or any(
        json.loads((run/f"layer-{l}.json").read_text()).get("groups")!=16 for l in layers):
        raise ValueError("Expected complete 6+2 run with 32 routed layers")
    out=Path(tempfile.mkdtemp(prefix="hybrid-",dir=run))
    print("Results",out,flush=True)
    env={k:v for k,v in os.environ.items() if not k.startswith("FFN_")}
    env.update(FFN_ROUTER_DIR=str(packed),FFN_CPU_THREADS=os.getenv("FFN_CPU_THREADS","4"))
    source=run/"train.jsonl"
    if not source.exists():
        source=run/"eval.jsonl"
    prompts(out/"calibration",source,0,8)
    prompts(out/"test",run/"eval.jsonl",int(os.getenv("HYBRID_TEST_START","8")),2)
    model=packed/"routed.gguf"
    def decode(name, environment, profile=False):
        ref="-" if profile or name=="resident" else out/"resident.tokens"
        return measure(["build/bin/cache-decode",model,out/("calibration" if profile else "test"),out/name,ref],environment)
    nv.nvmlInit()
    try:
        decode("profile",dict(env,FFN_TRACE="1"),True)
        counts={l:Counter() for l in layers}
        for line in (out/"profile.routes").read_text().splitlines():
            doc,step,l,e=map(int,line.split())
            if not 0<=e<10:
                raise ValueError("Invalid expert index")
            counts[l][e]+=1
        totals={sum(c.values()) for c in counts.values()}
        if len(totals)!=1 or min(totals)<32*64*2:
            raise RuntimeError("Incomplete route trace")
        (out/"counts.json").write_text(json.dumps(counts,indent=2))
        modes={"resident":env}
        for budget in map(int,os.getenv("BUDGETS","128 96").split()):
            plan=allocate(counts,budget)
            for penalty in map(float,os.getenv("PENALTIES","0 0.15").split()):
                name=f"gpu{budget}-p{penalty:g}"
                folder=out/name
                folder.mkdir()
                for l,ids in plan.items():
                    (folder/f"{l}.txt").write_text(" ".join(map(str,[len(ids),penalty,*ids])))
                modes[name]=dict(env,FFN_HYBRID=str(folder))
        results={}
        def save(name):
            print(name,results[name],flush=True)
            (out/"summary.json").write_text(json.dumps(results,indent=2))
        for name,environment in modes.items():
            print("Decode",name,flush=True)
            stats=decode(name,dict(environment,FFN_STATS=str(out/f"{name}.stats")))
            times=list(map(float,(out/f"{name}.times").read_text().split()))
            tokens=(out/f"{name}.tokens").read_text().split()
            ref=(out/"resident.tokens").read_text().split()
            if len(times)!=8 or len(tokens)!=512 or len(ref)!=512:
                raise RuntimeError("Incomplete generation")
            stats.update(tokens_per_second=512/sum(times),matching_greedy_tokens=sum(a==b for a,b in zip(tokens,ref)),compared_tokens=512)
            if name!="resident":
                rows=[list(map(int,s.split())) for s in (out/f"{name}.stats").read_text().splitlines()]
                if len(rows)!=len(layers):
                    raise RuntimeError("Missing CPU routing counters")
                stats["cpu_pct_including_prompts"]=100*sum(r[1] for r in rows)/sum(r[0] for r in rows)
            results[name]=stats
            save(name)
        limit=int(os.getenv("LIMIT","256"))
        if limit<=0:
            return
        rows=prepare(out/"prompts.bin",limit)
        dense=Path(os.getenv("MODEL",Path.home()/"models/Qwen3.8-27B-Q8_0/Qwen3.8-27B-Q8_0.gguf"))
        for name,environment in {"dense":{k:v for k,v in env.items() if k!="FFN_ROUTER_DIR"},**modes}.items():
            pred=out/f"{name}.answers"
            mem=measure(["build/bin/choice-eval",dense if name=="dense" else model,out/"prompts.bin",pred],environment)
            values=list(map(int,pred.read_text().split()))
            if len(values)!=len(rows):
                raise RuntimeError("Incomplete answers")
            for row,value in zip(rows,values):
                row[name]=value
            stats=results.setdefault(name,{})
            stats["task_memory"]=mem
            stats["accuracy_pct"]={}
            for task in sorted({r["task"] for r in rows})+["Overall"]:
                subset=[r for r in rows if task=="Overall" or r["task"]==task]
                stats["accuracy_pct"][task]=100*sum(r[name]==r["answer"] for r in subset)/len(subset)
            save(name)
            (out/"predictions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in rows))
    finally:
        nv.nvmlShutdown()


if __name__=="__main__":
    main()
