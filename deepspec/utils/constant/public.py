import os

## cache dir
CACHE_DIR = os.path.expanduser("~/.cache/deepspec")

## model_name_or_path
# QWEN_3_4B = "Qwen/Qwen3-4B"
QWEN_3_4B = "/home/yeh/workspace/icml/models/Qwen/Qwen3-4B"
# QWEN_3_8B = "Qwen/Qwen3-8B"
QWEN_3_8B = "/home/yeh/workspace/icml/models/Qwen/Qwen3-8B"
QWEN_3_14B = "Qwen/Qwen3-14B"
GEMMA_4_12B = "google/gemma-4-12B-it"

_output_root = os.environ.get("CHECKPOINTS_DIR")
assert _output_root, "Set CHECKPOINTS_DIR to a non-empty output directory."
_output_root = os.path.expanduser(_output_root)
BASE_TB_DIR = os.path.join(_output_root, "tensorboard")
BASE_CKPT_DIR = os.path.join(_output_root, "checkpoints")

## auto eval
auto_eval_command = None
