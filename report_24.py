"""Run paired 9+3 evaluation and package small result files only."""
import json
import os
import re
import sys
import zipfile
from pathlib import Path

COUNTS = {"ARC-Challenge":1172, "CommonsenseQA":1221, "MMLU-math":270, "MMLU-CS":100}


def scores(rows, limit):
    subsets = {key:[r for r in rows if r["task"] == key][:limit] for key in COUNTS}
    subsets["Overall"] = sum(subsets.values(), [])
    result = {}
    for key, subset in subsets.items():
        n = len(subset)
        correct = [sum(r[m] == r["answer"] for r in subset) for m in ("dense","resident")]
        a,b = correct
        result[key] = dict(n=n, dense_correct=a, routed_correct=b, dense_pct=100*a/n,
                           routed_pct=100*b/n, delta_pp=100*(b-a)/n)
        print(f"{key:18} {n:5} {100*a/n:7.2f}% {100*b/n:7.2f}% {100*(b-a)/n:+7.2f} pp")
    return result


def baseline(run, mode):
    speed = json.loads((run/f"{mode}-speed.json").read_text())[0]["avg_ts"]
    log = (run/f"{mode}-ppl.log").read_text(errors="replace")
    matches = re.findall(r"Final estimate(?: of|:)\s*PPL\s*=\s*([0-9.]+)",log,re.I)
    return dict(bench_tok_s=speed, ppl=float(matches[-1]) if matches else None)


def main(model, run):
    from compare_merge import compare
    layers = [run/f"layer-{i}.json" for i in range(1,64,2)]
    for path in layers:
        info = json.loads(path.read_text())
        if (info["groups"],info["top_k"],info["train_tokens"],info["eval_tokens"]) != (24,3,131072,8192):
            raise ValueError(f"Unexpected calibration: {path}")
    os.environ["LIMIT"] = "1000000"
    out = compare(model,run)
    rows = [json.loads(line) for line in (out/"predictions.jsonl").read_text().splitlines()]
    stats = json.loads((out/"summary.json").read_text())
    report = {}
    for mode,key in [("dense","dense"),("routed","resident")]:
        s = stats[key]
        gb = 2**20/1e9
        rec = baseline(run,mode)
        rec.update(decode_tok_s=s["tokens_per_second"],
                   gen_vram_gb=s["simultaneous_gpu_peak_mib"]*gb,
                   task_vram_gb=s["task_memory"]["simultaneous_gpu_peak_mib"]*gb,
                   gen_rss_gb=s["cpu_peak_rss_mib"]*gb,
                   task_rss_gb=s["task_memory"]["cpu_peak_rss_mib"]*gb)
        print(mode, json.dumps(rec,indent=2))
        if rec["ppl"] is None:
            print("Check PPL manually in",run/f"{mode}-ppl.log")
        report[mode] = rec
    for name,limit in [("first_256_per_task",256),("full",None)]:
        print(name, "       N     Dense    Routed   Delta")
        report[name] = scores(rows,limit)
    if any(report["full"][k]["n"] != n for k,n in COUNTS.items()):
        print("WARNING: dataset sizes changed vs historical run")
    (out/"report.json").write_text(json.dumps(report,indent=2))
    archive = out.with_suffix(".zip")
    with zipfile.ZipFile(archive,"x",zipfile.ZIP_DEFLATED) as z:
        for path in layers + list(run.glob("*-speed.json")) + list(run.glob("*-ppl.log")):
            z.write(path,path.name)
        for pattern in ("*.json","*.jsonl","*.times","*.tokens","*.answers"):
            for path in out.glob(pattern):
                z.write(path,"comparison/"+path.name)
    print("ZIP:",archive.resolve())


if __name__ == "__main__":
    main(*map(Path,sys.argv[1:]))
