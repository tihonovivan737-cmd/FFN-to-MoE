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
mkdir -- "$SUITE"
export SUITE_KEY=$(python3 -c "import secrets; print(secrets.token_hex(16))")
printf "%s" "$SUITE_KEY" > "$SUITE/.new-suite"
echo "Directory: $SUITE"
df -h "$SUITE"
free -h
nvidia-smi --query-gpu=name,memory.free --format=csv | tee "$SUITE/gpu.txt"
git rev-parse HEAD > "$SUITE/revision.txt"
sha256sum "$MODEL" > "$SUITE/model.sha256"
trap 'if [[ -x .venv/bin/python ]]; then .venv/bin/python suite_results.py "$SUITE" --partial || true; fi' ERR
export RUN="$SUITE/g16" EXPERT_GROUPS=16
bash run.sh --train-only
source .venv/bin/activate
python -m pip install nvidia-ml-py scipy
cmake --build build --parallel "${JOBS:-4}" --target choice-eval cache-decode
for n in 8 24 64; do
    echo "=== Training $n groups from shared activations ==="
    folder="$SUITE/g$n"
    mkdir "$folder"
    cp "$RUN/eval.jsonl" "$folder/eval.jsonl"
    python train.py "$MODEL" --run "$folder" --activations "$RUN" --epochs "$EPOCHS" --groups "$n"
done
python merge.py "$MODEL" "$RUN" "$RUN/merged-five" --samples "$SAMPLES" --epochs "$EPOCHS"
python suite_results.py "$SUITE" --partial
python suite_cleanup.py activations
unset EXPERT_GROUPS
for n in 8 24 64 16; do
    export RUN="$SUITE/g$n"
    echo "=== Export and test $n groups ==="
    python export.py "$MODEL" --run "$RUN"
    bash evaluate.sh
    python -u compare_merge.py "$MODEL" "$RUN"
    python suite_results.py "$SUITE" --partial
    case "$n" in
      8|64) bash cache_experiment.sh ;;
      16)
        bash hybrid.sh
        python suite_results.py "$SUITE" --partial
        bash merge.sh
        python suite_results.py "$SUITE" --partial
        (
          export FFN_MERGED=1 FFN_ROUTER_DIR="$(realpath "$RUN/merged-five")"
          build/bin/llama-bench -m "$MODEL" -ngl 999 -sm layer -ts 1/1 -p 0 -n 128 -r 5 -o json > "$RUN/merged-speed.json"
          build/bin/llama-perplexity -m "$MODEL" -ngl 999 -sm layer -ts 1,1 -c 512 -f "$RUN/heldout.txt" 2>&1 | tee "$RUN/merged-ppl.log"
        )
        ;;
    esac
    if [[ $n == 16 ]]; then
        python suite_results.py "$SUITE"
    else
        python suite_results.py "$SUITE" --partial
    fi
    python suite_cleanup.py "$n"
    df -h "$SUITE"
done
echo "Results: $(realpath "$SUITE/results.json")"
