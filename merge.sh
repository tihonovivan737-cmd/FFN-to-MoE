#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
MODEL=${MODEL:-"$HOME/models/Qwen3.8-27B-Q8_0/Qwen3.8-27B-Q8_0.gguf"}
RUN=${RUN:-run-16-fp16}
DEST=${DEST:-"$RUN/merged-five"}
test -s "$MODEL"
test -f "$RUN/packed/READY"
test -s "$RUN/eval.jsonl"
python -m pip install scipy nvidia-ml-py
python patch_backend.py
cmake -S . -B build
cmake --build build --parallel "${JOBS:-4}" --target cache-decode choice-eval
if [[ ! -f "$DEST/READY" ]]; then
    python merge.py "$MODEL" "$RUN" "$DEST" --samples "${SAMPLES:-4096}" --epochs "${EPOCHS:-16}"
fi
python compare_merge.py "$MODEL" "$RUN" "$DEST"
