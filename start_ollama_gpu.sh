#!/usr/bin/env bash
set -euo pipefail

# RTX 4060 Ti 8 ГБ: экономим KV-cache и не допускаем умножения контекста
# параллельными запросами. Модели и запросы остаются полностью локальными.
export CUDA_VISIBLE_DEVICES="${CUDA_VISIBLE_DEVICES:-0}"
export OLLAMA_FLASH_ATTENTION="${OLLAMA_FLASH_ATTENTION:-1}"
export OLLAMA_KV_CACHE_TYPE="${OLLAMA_KV_CACHE_TYPE:-q8_0}"
export OLLAMA_NUM_PARALLEL="${OLLAMA_NUM_PARALLEL:-1}"
export OLLAMA_MAX_LOADED_MODELS="${OLLAMA_MAX_LOADED_MODELS:-2}"
export OLLAMA_CONTEXT_LENGTH="${OLLAMA_CONTEXT_LENGTH:-8192}"
export OLLAMA_NO_CLOUD="${OLLAMA_NO_CLOUD:-1}"
export OLLAMA_HOST="${OLLAMA_HOST:-127.0.0.1:11434}"

if curl --silent --fail --max-time 2 "http://${OLLAMA_HOST}/api/version" >/dev/null 2>&1; then
  echo "Ollama уже принимает запросы по адресу ${OLLAMA_HOST}."
  exit 1
fi

echo "Запуск Ollama: Flash Attention, KV q8_0, один параллельный запрос, GPU 0."
exec ollama serve
