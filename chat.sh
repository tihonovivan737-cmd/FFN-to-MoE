#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

RUN=${RUN:-run-full-fp16}
PACKED="$RUN/packed"
if [[ ! -f "$PACKED/READY" || ! -s "$PACKED/routed.gguf" ]]; then
    echo "Готовая модель не найдена в $PACKED. Укажите RUN=путь_к_результатам." >&2
    exit 1
fi

# Every exported sparse layer must have its router sidecar.
shopt -s nullglob
layers=("$RUN"/layer-*.pt)
if (( ${#layers[@]} == 0 )); then
    echo "Не найдены файлы слоёв в $RUN." >&2
    exit 1
fi
for layer in "${layers[@]}"; do
    index="${layer##*/layer-}"
    index="${index%.pt}"
    if [[ ! -s "$PACKED/$index.gguf" ]]; then
        echo "Не найден роутер для слоя $index: $PACKED/$index.gguf" >&2
        exit 1
    fi
done

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export FFN_ROUTER_DIR
FFN_ROUTER_DIR="$(realpath "$PACKED")"
unset FFN_RAM_SLOTS FFN_PACKED_CACHE FFN_OVERLAP_CACHE FFN_TRACE

python3 patch_backend.py
cmake -S . -B build
cmake --build build --parallel "${JOBS:-4}" --target llama-completion

echo "Модель 3+1: $PACKED/routed.gguf. Выход: Ctrl+C."
exec build/bin/llama-completion \
    -m "$PACKED/routed.gguf" \
    -ngl 999 -sm layer -ts 1,1 \
    --conversation --interactive-first --jinja \
    -c "${CONTEXT:-4096}" -n "${MAX_TOKENS:-512}" \
    --temp "${TEMPERATURE:-0.6}" --top-p 0.95 --top-k 20 \
    --repeat-penalty 1.1 "$@"
