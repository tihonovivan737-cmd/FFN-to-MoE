#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
source .venv/bin/activate
python -m pip install nvidia-ml-py
python patch_backend.py
cmake -S . -B build
cmake --build build --parallel "${JOBS:-4}" --target cache-decode cache-check
build/bin/cache-check
FFN_PACKED_CACHE=1 build/bin/cache-check
FFN_PACKED_CACHE=1 FFN_OVERLAP_CACHE=1 build/bin/cache-check
python cache_experiment.py
