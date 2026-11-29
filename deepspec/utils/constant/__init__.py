from pathlib import Path

try:
    import hfai
    from .internal import *
except:
    from .public import *

QWEN_3_4B_TRAIN_DATA = str(
    Path(__file__).resolve().parents[3] / "train_datasets/qwen3_4b/perfectblend_train_regen.jsonl"
)
