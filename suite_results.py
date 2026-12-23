"""One portable JSON, no model files, prompt text or environment secrets."""
import argparse
import hashlib
import json
from pathlib import Path
from report_24 import baseline, COUNTS

SCHEMES = {8:"3+1",16:"6+2",24:"9+3",64:"24+8"}


def evaluate(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    result = {}
    for key,limit in (("first_256_per_task",256),("full",None)):
        tasks = {t:[r for r in rows if r["task"] == t][:limit] for t in COUNTS}
        tasks["Overall"] = sum(tasks.values(),[])
        metrics = {}
        for task,items in tasks.items():
            n=len(items)
            if not n:
                raise ValueError(f"No {task} items in {path}")
            correct={m:sum(r[m]==r["answer"] for r in items)
                     for m in items[0] if m not in ("answer","task","choices","prompt")}
            metrics[task]={"n":n,"correct":correct,"accuracy_pct":{m:100*c/n for m,c in correct.items()},
                           "delta_pp_vs_dense":{m:100*(c-correct["dense"])/n for m,c in correct.items()}}
        result[key]=metrics
    # Retain aligned answers for paired tests without distributing dataset text.
    result["paired"]=[dict(prompt_sha256=hashlib.sha256(r["prompt"].encode()).hexdigest(),
                           **{k:v for k,v in r.items() if k!="prompt"}) for r in rows]
    return result


def summarize(root,partial):
    missing=[]
    results={"status":"partial","units":"GB = 1e9 bytes; raw memory also in MiB",
             "router_epochs":16,"correction_epochs":3,"seed":42,"series":{},
             "benchmarks":{},"layers":{},"missing":missing}
    for key in ("gpu.txt","revision.txt","model.sha256"):
        results[key]= (root/key).read_text().strip()
    def read(path):
        return json.loads(path.read_text())
    def add(name,folder,pattern,required,questions=True):
        files=list(folder.glob(pattern+"/summary.json"))
        if len(files)!=1:
            missing.append(name)
            return
        src=files[0]
        stats=read(src)
        if not required.issubset(stats):
            missing.append(name+": incomplete modes")
        for entry in stats.values():
            for m in (entry,entry.get("task_memory",{})):
                for k,v in list(m.items()):
                    if k.endswith("_mib"):
                        m[k[:-3]+"gb"]={i:x*2**20/1e9 for i,x in v.items()} if isinstance(v,dict) else v*2**20/1e9
        record={"stats":stats}
        results["series"][name]=record
        if questions:
            pred=src.parent/"predictions.jsonl"
            if pred.exists():
                record.update(evaluate(pred))
                if not required.issubset(record["full"]["Overall"]["correct"]):
                    missing.append(name+": missing answers")
                if any(record["full"][t]["n"]!=n for t,n in COUNTS.items()):
                    missing.append(name+": changed dataset sizes")
            else:
                missing.append(name+": no predictions")
    def bench(folder,mode,label):
        if (folder/f"{mode}-speed.json").is_file() and (folder/f"{mode}-ppl.log").is_file():
            rec=baseline(folder,mode)
            rec["bench_raw"]=read(folder/f"{mode}-speed.json")
            results["benchmarks"][label]=rec
            if rec["ppl"] is not None:
                return
        missing.append(label+": missing benchmark or PPL")
    for n,name in SCHEMES.items():
        folder=root/f"g{n}"
        info=[read(p) for p in sorted(folder.glob("layer-*.json"))]
        results["layers"][name]=info
        if len(info)!=32 or any(v["groups"]!=n or v["top_k"]!=n//8 or
                v["train_tokens"]!=131072 or v["eval_tokens"]!=8192 for v in info):
            missing.append(name+": check calibration")
        for mode in ("dense","routed"):
            bench(folder,mode,name+"/"+mode)
        add(name,folder,"compare-*",{"dense","resident"})
    add("cache_3+1",root/"g8","expert-cache-*",
        {"resident","policy_replay","lru1","lru2","lru3","packed1","overlap1"},False)
    add("cache_24+8",root/"g64","expert-cache-*",
        {"resident","policy_replay","lru8","lru16","lru24"},False)
    add("hybrid",root/"g16","hybrid-*",
        {"dense","resident","gpu128-p0","gpu128-p0.15","gpu96-p0","gpu96-p0.15"})
    merged=root/"g16/merged-five"
    add("merged",merged,"compare-*",{"dense","resident","merged"})
    results["layers"]["merged"]=[read(p) for p in sorted(merged.glob("[0-9]*.json"))]
    if len(results["layers"]["merged"])!=32:
        missing.append("merged: missing layers")
    bench(root/"g16","merged","merged")
    fingerprints={tuple(r["prompt_sha256"] for r in series["paired"])
                  for series in results["series"].values() if "paired" in series}
    if len(fingerprints)>1:
        missing.append("question sets differ between runs")
    if not missing:
        results["status"]="complete"
    target=root/"results.json"
    tmp=target.with_suffix(".tmp")
    tmp.write_text(json.dumps(results,ensure_ascii=False,allow_nan=False),encoding="utf8")
    tmp.replace(target)
    print(results["status"],target.resolve())
    if missing and not partial:
        raise RuntimeError(missing)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("root",type=Path)
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    summarize(args.root,args.partial)
