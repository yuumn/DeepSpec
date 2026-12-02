import os
import time
from typing import Optional

from torch.utils.tensorboard import SummaryWriter

from deepspec.utils import ensure_dir, is_global_main_process, print_on_global_main
from deepspec.utils.metrics import add_metric, flush, reset
import wandb
from wandb import Run


_writer: Optional[SummaryWriter] = None
_wandb_run: Optional["Run"] = None
_logging_steps: int = 1
_session_start_wall: Optional[float] = None
_session_start_step: int = 0


def init(
    *,
    logging_steps: int,
    tensorboard_dir: Optional[str] = None,
    wandb_project: str = "deepspec",
    wandb_name: Optional[str] = None,
) -> None:
    global _writer, _wandb_run, _logging_steps
    _logging_steps = int(logging_steps)
    if tensorboard_dir is not None and is_global_main_process():
        ensure_dir(tensorboard_dir)
        _writer = SummaryWriter(tensorboard_dir)

        _wandb_run = wandb.init(
            project=(
                os.environ.get("WANDB_PROJECT")
                or os.environ.get("wandb_project")
                or wandb_project
            ),
            name=os.environ.get("WANDB_NAME") or os.environ.get("wandb_name") or wandb_name,
            settings={"disable_git": True, "save_code": False},
        )

def start_session(*, global_step: int) -> None:
    global _session_start_wall, _session_start_step
    reset()
    _session_start_wall = time.time()
    _session_start_step = int(global_step)


def on_optimizer_step(
    *,
    global_step: int,
    next_micro_step: int,
    micro_batches_per_epoch: int,
    max_train_steps: int,
    learning_rate: float,
    grad_norm: float,
):
    add_metric("lr", learning_rate, reduction="last", tag="train")
    add_metric("grad_norm", grad_norm, reduction="last", tag="train")

    if global_step % _logging_steps != 0:
        return None

    summary = flush()
    if is_global_main_process():
        _write_scalars(summary, global_step=global_step)
        _print_summary(
            summary=summary,
            global_step=global_step,
            next_micro_step=next_micro_step,
            micro_batches_per_epoch=micro_batches_per_epoch,
            max_train_steps=max_train_steps,
        )
        if _wandb_run is not None:
            try:
                _wandb_run.log(summary, step=global_step, commit=True)
            except Exception as exc:
                print_on_global_main(f"W&B logging failed. Continuing with local logs. {exc}")
                _finish_wandb(exit_code=1)
    return summary


def close(*, exit_code: int = 0) -> None:
    global _writer
    writer, _writer = _writer, None
    try:
        if writer is not None:
            writer.close()
    finally:
        _finish_wandb(exit_code=exit_code)


def _finish_wandb(*, exit_code: int) -> None:
    global _wandb_run
    run, _wandb_run = _wandb_run, None
    if run is not None:
        try:
            run.finish(exit_code=exit_code)
        except Exception as exc:
            print_on_global_main(f"W&B finalization failed. {exc}")


def _write_scalars(summary, *, global_step: int) -> None:
    if _writer is None:
        return
    for key, value in summary.items():
        _writer.add_scalar(key, value, global_step)


def _print_summary(
    *,
    summary,
    global_step: int,
    next_micro_step: int,
    micro_batches_per_epoch: int,
    max_train_steps: int,
) -> None:
    session_start_wall = _session_start_wall
    if session_start_wall is None:
        session_start_wall = time.time()
    current_epoch = next_micro_step // micro_batches_per_epoch + 1
    session_elapsed = time.time() - session_start_wall
    completed_session_steps = global_step - _session_start_step
    remaining_steps = max(max_train_steps - global_step, 0)
    remaining_min = (
        session_elapsed * remaining_steps / max(completed_session_steps, 1)
    ) / 60
    loss_text = ""
    if "train/loss" in summary:
        loss_text = f" loss={summary['train/loss']:.4f}"
    print_on_global_main(
        f"epoch={current_epoch} "
        f"step={global_step}/{max_train_steps}"
        f"{loss_text} "
        f"| elapsed={session_elapsed / 60:.1f}min"
        f" | remaining={remaining_min:.1f}min"
    )
