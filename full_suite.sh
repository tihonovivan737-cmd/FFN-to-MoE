#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
export MODEL=${MODEL:-"$HOME/models/Qwen3.8-27B-Q8_0/Qwen3.8-27B-Q8_0.gguf"}
export SUITE=${SUITE:-"run-all-$(date +%Y%m%d-%H%M%S)"}
export STRIDE=2 EPOCHS=16 PER_DOMAIN=4096 EVAL_PER_DOMAIN=256 SAMPLES=4096
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export HYBRID_TEST_START=0
export LIMIT=1000000 BUDGETS="128 96" PENALTIES="0 0.15"
unset REUSE_FROM DEST RUN
for key in ${!FFN_@}; do unset "$key"; done
[[ -s "$MODEL" ]] || { echo "Missing model: $MODEL"; exit 1; }
mkdir "$SUITE"
echo "Directory: $SUITE"
df -h "$SUITE"
free -h
nvidia-smi --query-gpu=name,memory.free --format=csv | tee "$SUITE/gpu.txt"
git rev-parse HEAD > "$SUITE/revision.txt"
sha256sum "$MODEL" > "$SUITE/model.sha256"
trap 'if [[ -x .venv/bin/python ]]; then .venv/bin/python suite_results.py "$SUITE" --partial || true; fi' ERR
for n in 16 8 24 64; do
    export RUN="$SUITE/g$n" EXPERT_GROUPS="$n"
    if [[ $n != 16 ]]; then export REUSE_FROM="$SUITE/g16"; fi
    echo "=== $n groups: calibration, training, benchmark and PPL ==="
    bash run.sh
    if [[ $n == 16 ]]; then
        .venv/bin/python -m pip install nvidia-ml-py scipy
        cmake --build build --parallel "${JOBS:-4}" --target choice-eval cache-decode
    fi
    .venv/bin/python -u compare_merge.py "$MODEL" "$RUN"
    .venv/bin/python suite_results.py "$SUITE" --partial
done
for n in 8 64; do
    RUN="$SUITE/g$n" bash cache_experiment.sh
    .venv/bin/python suite_results.py "$SUITE" --partial
done
export RUN="$SUITE/g16"
bash hybrid.sh
.venv/bin/python suite_results.py "$SUITE" --partial
bash merge.sh
.venv/bin/python suite_results.py "$SUITE" --partial
export FFN_MERGED=1 FFN_ROUTER_DIR="$(realpath "$RUN/merged-five")"
build/bin/llama-bench -m "$MODEL" -ngl 999 -sm layer -ts 1/1 -p 0 -n 128 -r 5 -o json > "$RUN/merged-speed.json"
build/bin/llama-perplexity -m "$MODEL" -ngl 999 -sm layer -ts 1,1 -c 512 -f "$RUN/heldout.txt" 2>&1 | tee "$RUN/merged-ppl.log"
.venv/bin/python suite_results.py "$SUITE"
