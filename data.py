"""Stream distinct documents, balance tasks and reserve independent sources."""
import argparse
import time
import random
from collections import Counter
from tqdm import tqdm
import hashlib
import json
from pathlib import Path
from datasets import load_dataset

# domain, repository, configuration, fields, held-out source
SOURCES = [
    ("text", "Salesforce/wikitext", "wikitext-103-raw-v1", ["text"], False),
    ("text", "fancyzhx/ag_news", None, ["text"], False),
    ("text", "abisee/cnn_dailymail", "3.0.0", ["article", "highlights"], True),
    ("code", "google-research-datasets/mbpp", "full", ["text", "code"], False),
    ("code", "iamtarun/python_code_instructions_18k_alpaca", None, ["instruction", "output"], False),
    ("code", "google/code_x_glue_ct_code_to_text", "python", ["docstring", "code"], True),
    ("math", "openai/gsm8k", "main", ["question", "answer"], False),
    ("math", "EleutherAI/hendrycks_math", "algebra", ["problem", "solution"], False),
    ("math", "microsoft/orca-math-word-problems-200k", None, ["question", "answer"], True),
    ("qa", "rajpurkar/squad", None, ["question", "context"], False),
    ("qa", "allenai/sciq", None, ["question", "correct_answer", "support"], False),
    ("qa", "google/boolq", None, ["question", "passage"], True),
]

DOMAINS = ["code", "math", "text", "qa"]


def fingerprint(text):
    return hashlib.sha256(" ".join(text.split()).encode()).hexdigest()


def collect(domain, split, held, target, previous):
    rows = []
    seen = previous.copy()
    pool = []
    for d, repo, config, fields, test in SOURCES:
        if (d, test) == (domain, held):
            stream = load_dataset(repo, config, split="train", streaming=True)
            pool.append((repo, fields, iter(stream.shuffle(seed=42, buffer_size=512))))
    count = 0
    bar = tqdm(total=target, desc=f"{split}/{domain}", unit="doc")
    while count < target and pool:
        for source in pool.copy():
            repo, fields, stream = source
            row = next(stream, None)
            if row is None:
                pool.remove(source)
                continue
            value = "\n".join(str(row[f]) for f in fields).strip()
            key = fingerprint(value[:8192])
            if len(value) < 80 or key in seen:
                continue
            seen.add(key)
            rows.append(dict(source=repo, domain=domain, text=value[:8192]))
            count += 1
            bar.update(1)
            if count == target:
                break
    bar.close()
    if count != target:
        raise RuntimeError(f"{domain}: collected {count}/{target}")
    return rows


def retry_collect(*args):
    for attempt in range(6):
        try:
            return collect(*args)
        except Exception as exc:
            response = getattr(exc, "response", None)
            if attempt == 5 or getattr(response, "status_code", None) != 429:
                raise
            delay = response.headers.get("Retry-After", "")
            seconds = max(1, int(delay)) if delay.isdigit() else 300
            print(f"HF 429 on {args[1]}/{args[0]}, retry {attempt+1}/5 in {seconds}s", flush=True)
            time.sleep(seconds)


def read_rows(path, domains, held, target, seen):
    if not path.exists():
        return None
    with path.open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    if Counter(r["domain"] for r in rows) != Counter({d: target for d in domains}):
        return None
    allowed = {(d, repo) for d, repo, _, _, test in SOURCES if test == held}
    if any((r["domain"], r["source"]) not in allowed or fingerprint(r["text"]) in seen for r in rows):
        return None
    print(f"Reusing {path} ({len(rows)} documents)", flush=True)
    return rows


def save_rows(path, rows):
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", encoding="utf8") as out:
        for row in rows:
            print(json.dumps(row, ensure_ascii=False), file=out)
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-domain", type=int, default=4096)
    p.add_argument("--eval-per-domain", type=int, default=256)
    p.add_argument("--output", type=Path, default=Path("run"))
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    seen = set()
    for split, held, target in [("eval", True, a.eval_per_domain), ("train", False, a.per_domain)]:
        path = a.output / f"{split}.jsonl"
        rows = read_rows(path, DOMAINS, held, target, seen)
        if rows is None:
            rows = []
            for domain in DOMAINS:
                part = a.output / f"{split}-{domain}.jsonl"
                batch = read_rows(part, [domain], held, target, seen)
                if batch is None:
                    batch = retry_collect(domain, split, held, target, seen)
                    save_rows(part, batch)
                seen.update(fingerprint(r["text"]) for r in batch)
                rows.extend(batch)
            random.Random(42).shuffle(rows)
            save_rows(path, rows)
        else:
            seen.update(fingerprint(r["text"]) for r in rows)
        # Length-prefixed UTF-8 preserves code indentation for the native tokenizer.
        with (a.output / f"{split}.bin").open("wb") as out:
            for row in rows:
                raw = row["text"].encode()
                out.write(len(raw).to_bytes(4, "little") + raw)

if __name__ == "__main__":
    main()

