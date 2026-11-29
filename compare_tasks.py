"""Paired multiple-choice accuracy and process memory on the existing GGUF export."""
import argparse
import json
import os
import struct
import subprocess
import tempfile
import time
from pathlib import Path

from datasets import load_dataset
import pynvml as nv

TASKS = [
    ("ARC-Challenge", "allenai/ai2_arc", "ARC-Challenge", "test"),
    ("CommonsenseQA", "tau/commonsense_qa", None, "validation"),
    ("MMLU-math", "cais/mmlu", "high_school_mathematics", "test"),
    ("MMLU-CS", "cais/mmlu", "high_school_computer_science", "test"),
]


def prepare(path, limit):
    rows = []
    with path.open("wb") as out:
        for name, repo, config, split in TASKS:
            data = load_dataset(repo, config, split=split).shuffle(seed=42)
            for row in data.select(range(min(limit, len(data)))):
                choices = row["choices"]
                if isinstance(choices, dict):
                    answer = choices["label"].index(row["answerKey"])
                    choices = choices["text"]
                else:
                    answer = int(row["answer"])
                options = "\n".join(f"{chr(65+i)}. {v}" for i,v in enumerate(choices))
                prompt = f"Choose the correct answer.\n\n{row['question']}\n{options}\nAnswer:"
                raw = prompt.encode()
                out.write(struct.pack("<II", len(raw), len(choices)) + raw)
                rows.append(dict(task=name, prompt=prompt, choices=len(choices), answer=answer))
    return rows


def measure(command, env):
    handles = [nv.nvmlDeviceGetHandleByIndex(i) for i in range(nv.nvmlDeviceGetCount())]
    peaks = {}
    simultaneous = rss = 0
    with subprocess.Popen(command, env=env) as proc:
        try:
            while proc.poll() is None:
                sample = {}
                for i, handle in enumerate(handles):
                    for gpu_proc in nv.nvmlDeviceGetComputeRunningProcesses(handle):
                        if gpu_proc.pid == proc.pid:
                            value = gpu_proc.usedGpuMemory
                            if value is None or value >= 2**63:
                                raise RuntimeError("NVML cannot report per-process GPU memory")
                            sample[i] = value
                            peaks[i] = max(peaks.get(i, 0), value)
                simultaneous = max(simultaneous, sum(sample.values()))
                try:
                    for line in Path(f"/proc/{proc.pid}/status").read_text().splitlines():
                        if line.startswith("VmHWM:"):
                            rss = max(rss, int(line.split()[1])*1024)
                except FileNotFoundError:
                    pass
                time.sleep(.1)
        finally:
            if proc.poll() is None:
                proc.terminate()
        if proc.wait():
            raise RuntimeError(f"Scorer failed: {command[1]}")
    if len(peaks) != 2 or not simultaneous:
        raise RuntimeError(f"Expected memory measurements for two GPUs, observed {peaks}")
    return dict(gpu_peak_mib={i: round(v/2**20,1) for i,v in peaks.items()},
                simultaneous_gpu_peak_mib=round(simultaneous/2**20,1),
                cpu_peak_rss_mib=round(rss/2**20,1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("model", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("--limit", type=int, default=256)
    args = parser.parse_args()
    if args.limit < 1:
        parser.error("limit must be positive")
    packed = args.run/"packed"
    if not (packed/"READY").is_file():
        parser.error("Missing finished export")
    out = Path(tempfile.mkdtemp(prefix="tasks-", dir=args.run))
    print(f"Results: {out}", flush=True)
    prompts = out/"prompts.bin"
    rows = prepare(prompts, args.limit)
    memory = {}
    nv.nvmlInit()
    try:
        for mode, model in [("dense",args.model), ("routed",packed/"routed.gguf")]:
            env = os.environ.copy()
            env.pop("FFN_ROUTER_DIR", None)
            if mode == "routed":
                env["FFN_ROUTER_DIR"] = str(packed.resolve())
            predictions = out/f"{mode}.txt"
            memory[mode] = measure(["build/bin/choice-eval",model,prompts,predictions], env)
            values = list(map(int, predictions.read_text().splitlines()))
            if len(values) != len(rows):
                raise RuntimeError("Incomplete predictions")
            for row, prediction in zip(rows, values):
                row[mode] = prediction
    finally:
        nv.nvmlShutdown()
    with (out/"predictions.jsonl").open("w") as f:
        for row in rows:
            print(json.dumps(row),file=f)
    accuracy = {}
    print("Task                 N    Dense    Routed    Delta(pp)   Retained")
    for name in [t[0] for t in TASKS]+["Overall"]:
        subset = [r for r in rows if name == "Overall" or r["task"] == name]
        n = len(subset)
        d, r = [sum(x[mode] == x["answer"] for x in subset) for mode in ("dense","routed")]
        retained = r/d if d else None
        accuracy[name] = dict(n=n, dense_correct=d, routed_correct=r, retention=retained)
        ratio = f"{retained:.1%}" if retained is not None else "n/a"
        print(f"{name:17} {n:4}   {d/n:6.1%}   {r/n:6.1%}   {100*(r-d)/n:+8.2f}   {ratio}")
    print(json.dumps(memory,indent=2))
    (out/"summary.json").write_text(json.dumps(dict(accuracy=accuracy,memory=memory),indent=2))

if __name__ == "__main__":
    main()
