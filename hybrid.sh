#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source .venv/bin/activate
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
lscpu
free -h
nvidia-smi topo -m
python -m pip install nvidia-ml-py
python patch_backend.py
cmake -S . -B build
cmake --build build --parallel "${JOBS:-4}" --target cache-decode choice-eval
python hybrid.py
