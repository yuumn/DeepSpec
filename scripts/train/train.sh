#!/usr/bin/env bash
repo_root=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
source "${repo_root}/.venv/bin/activate"

timestamp=$(date +%Y%m%d_%H%M%S)
spec_mode=${spec_mode:-dspark}
model=${model:-qwen3_4b}

train_data_path="${train_data_path:-${repo_root}/train_datasets/${model}_cache_tokens}"
export WANDB_PROJECT=${WANDB_PROJECT:-deepspec-${model}-${spec_mode}${ENABLE_EAGLE31}}
export WANDB_NAME=${WANDB_NAME:-${model}-${spec_mode}${ENABLE_EAGLE31}-perfectblend}

export CUDA_VISIBLE_DEVICES=${CUDA_VISIBLE_DEVICES:-4,5,6,7}
export CHECKPOINTS_DIR=${CHECKPOINTS_DIR:-/home/yeh/workspace/icml/nfs_mnt/DeepSpec_checkpoints/${spec_mode}_${model}_${timestamp}}
mkdir -p ${CHECKPOINTS_DIR}

set_proxy
export WANDB_HTTPS_PROXY=${WANDB_HTTPS_PROXY:-${http_proxy}}
export WANDB_HTTPS_PROXY=${WANDB_HTTPS_PROXY:-${https_proxy}}

python ${repo_root}/train.py \
    --config "${repo_root}/config/${spec_mode}/${spec_mode}_${model}.py" \
    --opts "data.train_data_path=${train_data_path}" \
    --opts "train.local_batch_size=1" \
    --opts "train.num_train_epochs=10" \
    --opts "logging.logging_steps=1" \
    --opts "logging.checkpointing_steps=500" \
    "$@" \
    2>&1 | tee -a ${CHECKPOINTS_DIR}/train.log
