from deepspec.eval.dspark import Qwen3DSparkEvaluator
from deepspec.modeling.dflash import Qwen3DFlashModel, Qwen3DFlash2Model


class Qwen3DFlashEvaluator(Qwen3DSparkEvaluator):
    # Slot zero supplies the known anchor. Only the mask slots predict new tokens.
    first_prediction_slot = 1
    draft_model_cls = Qwen3DFlashModel


class Qwen3DFlash2Evaluator(Qwen3DFlashEvaluator):
    draft_model_cls = Qwen3DFlash2Model
