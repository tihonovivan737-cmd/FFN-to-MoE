#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:-"$HOME/models/Qwen3.8-27B-Q8_0/Qwen3.8-27B-Q8_0.gguf"}
RUN=${RUN:-run}
STRIDE=${STRIDE:-2}
export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
unset FFN_ROUTER_DIR
test -s "$MODEL"
nvcc=$(command -v "${CUDACXX:-nvcc}" || true)
if [[ -z "$nvcc" && -z "${CUDACXX:-}" ]]; then
    for root in "${CUDAToolkit_ROOT:-}" "${CUDA_HOME:-}" /usr/local/cuda /usr/local/cuda-*; do
        if [[ -n "$root" && -x "$root/bin/nvcc" ]]; then
            nvcc="$root/bin/nvcc"
            break
        fi
    done
fi
if [[ ! -f "$nvcc" || ! -x "$nvcc" ]]; then
    echo "CUDA compiler unavailable. Set CUDACXX=/absolute/path/to/nvcc or install the CUDA compiler for your toolkit." >&2
    exit 1
fi
echo "CUDA compiler: $nvcc"
"$nvcc" --version
if [[ ! -d llama.cpp ]]; then
    git clone --depth 1 --branch b11443 https://github.com/ggml-org/llama.cpp llama.cpp
fi
python3 -m venv .venv --system-site-packages
source .venv/bin/activate
python -m pip install torch datasets numpy tqdm ./llama.cpp/gguf-py
python -c 'import torch; assert torch.cuda.device_count() >= 2, "two visible CUDA devices required"'
python patch_backend.py
cmake -S . -B build -DGGML_CUDA=ON -DCMAKE_CUDA_COMPILER:FILEPATH="$nvcc" -DCMAKE_CUDA_ARCHITECTURES=86 -DLLAMA_BUILD_TOOLS=ON -DLLAMA_BUILD_COMMON=ON -DLLAMA_BUILD_TESTS=OFF -DCMAKE_BUILD_TYPE=Release -DCMAKE_RUNTIME_OUTPUT_DIRECTORY="$PWD/build/bin"
cmake --build build --parallel "${JOBS:-4}" --target capture llama-bench llama-perplexity llama-cli
python data.py --output "$RUN" --per-domain "${PER_DOMAIN:-4096}" --eval-per-domain "${EVAL_PER_DOMAIN:-256}"
for split in train eval; do
    build/bin/capture "$MODEL" "$RUN/$split.bin" "$RUN/$split" "$STRIDE"
done
python train.py "$MODEL" --run "$RUN" --epochs "${EPOCHS:-16}"
python export.py "$MODEL" --run "$RUN"
python - "$RUN" <<'PY'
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
        export FFN_ROUTER_DIR="$PWD/$RUN/packed"
        FFN_ROUTER_DIR="$(realpath "$RUN/packed")"
        weights="$RUN/packed/routed.gguf"
    fi
    build/bin/llama-bench -m "$weights" -ngl 999 -sm layer -ts 1,1 -p 0 -n 128 -r 5 -o json > "$RUN/$mode-speed.json"
    build/bin/llama-perplexity -m "$weights" -ngl 999 -sm layer -ts 1,1 -c 512 -f "$RUN/heldout.txt" 2>&1 | tee "$RUN/$mode-ppl.log"
done
