"""Compare measured RAM offload with GPU residency and replay route-cache policies."""
import json
import os
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from compare_tasks import measure, nv


def simulate(events, layers, prompts, top=8):
    # Replay the same ordered set of selected experts per layer and token.
    grouped = defaultdict(list)
    for doc, step, layer, expert in events:
        grouped[doc, step, layer].append(expert)
    if any(len(ids) != top or len(set(ids)) != top for ids in grouped.values()):
        raise RuntimeError("Expected unique experts per layer and token")
    counts = defaultdict(Counter)
    for doc, step, layer, expert in events:
        if doc < prompts//2:
            counts[layer][expert] += 1
    results = {}
    for capacity in (top, 2*top, 3*top):
        recent = defaultdict(list)
        fixed = {l:set(dict(counts[l].most_common(capacity))) for l in layers}
        fixed_hits = hits = total = 0
        for (doc, step, layer), ids in grouped.items():
            history = recent[layer]
            if doc >= prompts//2 and step >= 0:
                hits += sum(e in history for e in ids)
                fixed_hits += sum(e in fixed[layer] for e in ids)
                total += len(ids)
            # Touch all hits before introducing misses, as in the actual cache.
            for e in ids:
                if e in history:
                    history.remove(e)
                    history.insert(0,e)
            for e in ids:
                if e in history:
                    history.remove(e)
                history.insert(0,e)
                del history[capacity:]
        expected = (prompts-prompts//2)*64*len(layers)*top
        if total != expected:
            raise RuntimeError(f"Incomplete decode trace: {total}/{expected}")
        results[capacity] = dict(lru_hit_pct=100*hits/total, fixed_hit_pct=100*fixed_hits/total, accesses=total)
    return results


def main():
    run = Path(os.environ.get("RUN","run-64-fp16")).resolve()
    packed = run/"packed"
    if not (packed/"READY").exists():
        raise RuntimeError("Completed routed export required")
    layers = {int(f.stem) for f in packed.glob("*.gguf") if f.stem.isdigit()}
    top = json.loads((run/"layer-1.json").read_text())["top_k"]
    if top not in (1,8):
        raise ValueError("Use 3+1 or 24+8")
    modes = ("lru1","packed1","overlap1","lru2","lru3") if top==1 else ("lru8","lru16","lru24")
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
        for mode in ("resident","trace",*modes):
            env = os.environ.copy()
            env.pop("FFN_RAM_SLOTS",None)
            env.pop("FFN_TRACE",None)
            env.pop("FFN_PACKED_CACHE",None)
            env.pop("FFN_OVERLAP_CACHE",None)
            env["FFN_ROUTER_DIR"] = str(packed)
            if mode == "trace":
                env["FFN_TRACE"] = "1"
            if mode.startswith("lru"):
                env["FFN_RAM_SLOTS"] = mode[3:]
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
                result["policy_replay"] = simulate(events,layers,8,top)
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
