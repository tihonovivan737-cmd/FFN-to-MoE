#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
source .venv/bin/activate
python -m pip install nvidia-ml-py
cmake -S . -B build
cmake --build build --parallel "${JOBS:-4}" --target choice-eval
python compare_tasks.py "${MODEL:-$HOME/models/Qwen3.8-27B-Q8_0/Qwen3.8-27B-Q8_0.gguf}" "${RUN:-run-full-fp16}" --limit "${LIMIT:-256}"
