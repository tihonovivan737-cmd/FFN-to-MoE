"""Stream distinct documents, balance tasks and reserve independent sources."""
import argparse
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

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--per-domain", type=int, default=4096)
    p.add_argument("--eval-per-domain", type=int, default=256)
    p.add_argument("--output", type=Path, default=Path("run"))
    a = p.parse_args()
    a.output.mkdir(exist_ok=True, parents=True)
    seen = set()
    for split, held, target in [("eval", True, a.eval_per_domain), ("train", False, a.per_domain)]:
        rows = []
        for domain in ["code", "math", "text", "qa"]:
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
                    key = hashlib.sha256(" ".join(value.split()).encode()).hexdigest()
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
        import random
        random.Random(42).shuffle(rows)
        with (a.output / f"{split}.jsonl").open("w", encoding="utf8") as out:
            for row in rows:
                print(json.dumps(row, ensure_ascii=False), file=out)
        # Length-prefixed UTF-8 preserves code indentation for the native tokenizer.
        with (a.output / f"{split}.bin").open("wb") as out:
            for row in rows:
                raw = row["text"].encode()
                out.write(len(raw).to_bytes(4, "little") + raw)

if __name__ == "__main__":
    main()

