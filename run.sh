#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
MODEL=${MODEL:-"$HOME/models/Qwen3.8-27B-Q8_0/Qwen3.8-27B-Q8_0.gguf"}
EXPERT_GROUPS=${EXPERT_GROUPS:-8}
case "$EXPERT_GROUPS" in
    8) RUN=${RUN:-run} ;;
    16) RUN=${RUN:-run-16-fp16} ;;
    24) RUN=${RUN:-run-24-fp16} ;;
    64) RUN=${RUN:-run-64-fp16} ;;
    *) echo "EXPERT_GROUPS must be 8, 16, 24 or 64" >&2; exit 1 ;;
esac
if [[ -e "$RUN/packed" ]]; then
    echo "$RUN/packed already exists. Choose a fresh RUN." >&2
    exit 1
fi
unset FFN_RAM_SLOTS FFN_OVERLAP_CACHE FFN_PACKED_CACHE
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
cmake --build build --parallel "${JOBS:-4}" --target experiment-tools
if [[ -n "${REUSE_FROM:-}" ]]; then
    # Read the completed Qwen run in place. Never capture into the source directory.
    python - "$REUSE_FROM" "$STRIDE" <<'PY'
import json, sys
from pathlib import Path
root = Path(sys.argv[1])
stride = int(sys.argv[2])
if not 1 <= stride <= 64:
    raise ValueError("Invalid stride")
layers = set(range(stride-1,64,stride))
for split in ("train", "eval"):
    files = list((root/split).glob("*.f16"))
    if {int(f.stem) for f in files} != layers:
        raise ValueError(f"Missing or incompatible activations in {root/split}. Run without REUSE_FROM.")
    for f in files:
        metrics = json.loads((root/f"layer-{f.stem}.json").read_text())
        if not f.stat().st_size or f.stat().st_size != metrics[split+"_tokens"]*5120*2:
            raise ValueError(f"Incomplete activations: {f}")
PY
    test -s "$REUSE_FROM/eval.jsonl"
    mkdir "$RUN"
    cp "$REUSE_FROM/eval.jsonl" "$RUN/eval.jsonl"
else
    python data.py --output "$RUN" --per-domain "${PER_DOMAIN:-4096}" --eval-per-domain "${EVAL_PER_DOMAIN:-256}"
    for split in train eval; do
        build/bin/capture "$MODEL" "$RUN/$split.bin" "$RUN/$split" "$STRIDE"
    done
fi
python train.py "$MODEL" --run "$RUN" --activations "${REUSE_FROM:-$RUN}" --epochs "${EPOCHS:-16}" --groups "$EXPERT_GROUPS"
if [[ ${1:-} == --train-only ]]; then exit 0; fi
python export.py "$MODEL" --run "$RUN"
MODEL="$MODEL" RUN="$RUN" bash evaluate.sh
