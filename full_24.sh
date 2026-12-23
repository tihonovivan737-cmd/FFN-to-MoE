#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MODEL=${MODEL:-"$HOME/models/Qwen3.8-27B-Q8_0/Qwen3.8-27B-Q8_0.gguf"}
export RUN=${RUN:-"run-24-$(date +%Y%m%d-%H%M%S)"}
export STRIDE=2 EXPERT_GROUPS=24 EPOCHS=16 PER_DOMAIN=4096 EVAL_PER_DOMAIN=256
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
unset REUSE_FROM
for key in ${!FFN_@}; do unset "$key"; done
[[ -s "$MODEL" ]] || { echo "Missing MODEL: $MODEL"; exit 1; }
echo "RUN=$RUN"
if [[ ${1:-} == --score-only ]]; then
    test -f "$RUN/packed/READY"
else
    [[ $# == 0 && ! -e "$RUN" ]] || { echo "Use a fresh RUN or --score-only"; exit 1; }
    bash run.sh
fi
source .venv/bin/activate
python -m pip install nvidia-ml-py
cmake --build build --parallel "${JOBS:-4}" --target choice-eval cache-decode
python -u report_24.py "$MODEL" "$RUN"
