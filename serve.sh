#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"

RUN=${RUN:-run-full-fp16}
PACKED="$RUN/packed"
if [[ ! -f "$PACKED/READY" || ! -s "$PACKED/routed.gguf" ]]; then
    echo "Готовая модель не найдена в $PACKED. Укажите RUN=путь_к_результатам." >&2
    exit 1
fi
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
        echo "Не найден роутер для слоя $index." >&2
        exit 1
    fi
done

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-0,1}
export FFN_ROUTER_DIR
FFN_ROUTER_DIR="$(realpath "$PACKED")"
unset FFN_RAM_SLOTS FFN_PACKED_CACHE FFN_OVERLAP_CACHE FFN_TRACE
python3 patch_backend.py
ui_dist=build/llama.cpp/tools/ui/dist
if [[ -f "$ui_dist/index.html" ]]; then
    ui_complete=true
    for asset in manifest.webmanifest sw.js build.json version.json; do
        [[ -f "$ui_dist/$asset" ]] || ui_complete=false
    done
    for pattern in 'bundle*.js' 'bundle*.css' 'workbox*.js'; do
        compgen -G "$ui_dist/$pattern" > /dev/null || ui_complete=false
    done
    if [[ "$ui_complete" == false ]]; then
        ui_backup="$(mktemp -d "build/llama.cpp/tools/ui/incomplete-dist.XXXXXX")"
        mv "$ui_dist" "$ui_backup/dist"
        echo "Неполные UI-файлы сохранены в $ui_backup/dist."
    fi
fi
cmake -S . -B build -DLLAMA_BUILD_SERVER=ON -DLLAMA_BUILD_UI=OFF -DLLAMA_USE_PREBUILT_UI=OFF
cmake --build build --parallel "${JOBS:-4}" --target llama-server

echo "API доступен на http://127.0.0.1:${PORT:-8080}/v1"
exec build/bin/llama-server \
    -m "$PACKED/routed.gguf" --alias qwen-3plus1 \
    -ngl 999 -sm layer -ts 1,1 --jinja \
    --host 127.0.0.1 --port "${PORT:-8080}" \
    --parallel 1 -c "${CONTEXT:-8192}" "$@"
