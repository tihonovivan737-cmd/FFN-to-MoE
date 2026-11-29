"""Compare measured RAM offload with GPU residency and replay route-cache policies."""
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from compare_tasks import measure, nv


def simulate(events, layers, prompts):
    counts = defaultdict(Counter)
    for doc, step, layer, expert in events:
        if doc < prompts//2:
            counts[layer][expert] += 1
    summary = {}
    for k in (1,2,3):
        pinned = {l: {e for e,_ in counts[l].most_common(k)} for l in layers}
        recent = defaultdict(list)
        hits = fixed = total = 0
        for doc, step, layer, expert in events:
            history = recent[layer]
            if doc >= prompts//2 and step >= 0:
                hits += expert in history
                fixed += expert in pinned[layer]
                total += 1
            if expert in history:
                history.remove(expert)
            history.insert(0,expert)
            del history[k:]
        expected = (prompts-prompts//2)*64*len(layers)
        if total != expected:
            raise RuntimeError(f"Incomplete decode trace: {total}/{expected}")
        summary[k] = dict(lru_hit_pct=100*hits/total, fixed_hit_pct=100*fixed/total)
    return summary


def main():
    run = Path(os.environ.get("RUN","run-full-fp16")).resolve()
    packed = run/"packed"
    if not (packed/"READY").exists():
        raise RuntimeError("Completed routed export required")
    layers = {int(f.stem) for f in packed.glob("*.gguf") if f.stem.isdigit()}
    docs = defaultdict(list)
    for line in (run/"eval.jsonl").read_text().splitlines():
        row = json.loads(line)
        if len(docs[row["domain"]]) < 2:
            docs[row["domain"]].append(row["text"])
    if len(docs)!=4 or any(len(v)!=2 for v in docs.values()):
        raise RuntimeError("Need two prompts per evaluation domain")
    out = Path(tempfile.mkdtemp(prefix="expert-cache-",dir=run))
    prompts = out/"prompts"
    prompts.mkdir()
    for j in range(2):
        for i,domain in enumerate(sorted(docs)):
            (prompts/f"{j}-{i}.txt").write_text(docs[domain][j],encoding="utf8")
    print(f"Results: {out}",flush=True)
    result = {}
    nv.nvmlInit()
    try:
        for mode in ("resident","trace","lru1","packed1","overlap1","lru2","lru3"):
            env = os.environ.copy()
            env.pop("FFN_RAM_SLOTS",None)
            env.pop("FFN_TRACE",None)
            env.pop("FFN_PACKED_CACHE",None)
            env.pop("FFN_OVERLAP_CACHE",None)
            env["FFN_ROUTER_DIR"] = str(packed)
            if mode == "trace":
                env["FFN_TRACE"] = "1"
            if mode.startswith("lru"):
                env["FFN_RAM_SLOTS"] = mode[-1]
            if mode in ("packed1", "overlap1"):
                env["FFN_RAM_SLOTS"] = "1"
                env["FFN_PACKED_CACHE"] = "1"
            if mode == "overlap1":
                env["FFN_OVERLAP_CACHE"] = "1"
            prefix = out/mode
            command = ["build/bin/cache-decode",packed/"routed.gguf",prompts,prefix,
                       "-" if mode=="resident" else out/"resident.tokens"]
            memory = measure(command,env)
            if mode=="trace":
                events = [tuple(map(int,line.split())) for line in prefix.with_suffix(".routes").read_text().splitlines()]
                result["policy_replay"] = simulate(events,layers,8)
            else:
                times = list(map(float,prefix.with_suffix(".times").read_text().split()))
                tokens = prefix.with_suffix(".tokens").read_text().split()
                base = (out/"resident.tokens").read_text().split()
                if len(times)!=8 or len(tokens)!=512 or len(base)!=512:
                    raise RuntimeError("Incomplete generation results")
                result[mode] = dict(**memory, tokens_per_second=512/sum(times),
                                    matching_greedy_tokens=sum(a==b for a,b in zip(tokens,base)),
                                    compared_tokens=len(tokens))
            print(mode,result.get(mode,result.get("policy_replay")),flush=True)
            (out/"summary.json").write_text(json.dumps(result,indent=2))
    finally:
        nv.nvmlShutdown()

if __name__ == "__main__":
    main()
