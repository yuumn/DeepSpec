#!/usr/bin/env bash
set -euo pipefail

repo_root="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
TRAIN_DATA_PATH="${TRAIN_DATA_PATH:-${repo_root}/train_datasets/qwen3_4b/perfectblend_train_regen.jsonl}"
MODEL_PATH="${MODEL_PATH:-${repo_root}/../models/Qwen/Qwen3-4B}"
# The converter writes one file, ${OUTPUT_DIR}/cache_tokens.parquet.
OUTPUT_DIR="${OUTPUT_DIR:-${repo_root}/train_datasets/qwen3_4b_cache_tokens}"
CHAT_TEMPLATE="${CHAT_TEMPLATE:-qwen}"
MAX_LENGTH="${MAX_LENGTH:-4096}"
NUM_WORKERS="${NUM_WORKERS:-8}"

export TOKENIZERS_PARALLELISM=false
export OMP_NUM_THREADS=1
python_bin="${PYTHON:-python}"
if [[ -z "${PYTHON:-}" && -x "${repo_root}/.venv/bin/python" ]]; then
    python_bin="${repo_root}/.venv/bin/python"
fi
exec "${python_bin}" "${repo_root}/scripts/data/train_data_to_cache_token.py" \
    --train-data-path "${TRAIN_DATA_PATH}" \
    --model-path "${MODEL_PATH}" \
    --output-dir "${OUTPUT_DIR}" \
    --chat-template "${CHAT_TEMPLATE}" \
    --max-length "${MAX_LENGTH}" \
    --num-workers "${NUM_WORKERS}" "$@"
