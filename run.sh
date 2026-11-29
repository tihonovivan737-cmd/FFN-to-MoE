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
cmake --build build --parallel "${JOBS:-4}" --target experiment-tools
python data.py --output "$RUN" --per-domain "${PER_DOMAIN:-4096}" --eval-per-domain "${EVAL_PER_DOMAIN:-256}"
for split in train eval; do
    build/bin/capture "$MODEL" "$RUN/$split.bin" "$RUN/$split" "$STRIDE"
done
python train.py "$MODEL" --run "$RUN" --epochs "${EPOCHS:-16}"
python export.py "$MODEL" --run "$RUN"
MODEL="$MODEL" RUN="$RUN" bash evaluate.sh
