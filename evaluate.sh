#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:-"$HOME/models/Qwen3.8-27B-Q8_0/Qwen3.8-27B-Q8_0.gguf"}
RUN=${RUN:-run}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
unset FFN_ROUTER_DIR
test -s "$MODEL"
test -f "$RUN/packed/READY"
python3 - "$RUN" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
with (root/"heldout.txt").open("w") as out:
    for line in (root/"eval.jsonl").open():
        print(json.loads(line)["text"][:2048], end="\n\n", file=out)
PY
for mode in dense routed; do
    weights="$MODEL"
    if [[ "$mode" == routed ]]; then
        FFN_ROUTER_DIR="$(realpath "$RUN/packed")"
        export FFN_ROUTER_DIR
        weights="$RUN/packed/routed.gguf"
    fi
    build/bin/llama-bench -m "$weights" -ngl 999 -sm layer -ts 1/1 -p 0 -n 128 -r 5 -o json > "$RUN/$mode-speed.json"
    build/bin/llama-perplexity -m "$weights" -ngl 999 -sm layer -ts 1,1 -c 512 -f "$RUN/heldout.txt" 2>&1 | tee "$RUN/$mode-ppl.log"
done
