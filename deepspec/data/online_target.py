from dataclasses import dataclass

import torch
import torch.distributed as dist
import torch.nn.functional as F


@dataclass(frozen=True)
class TargetForwardResult:
    target_hidden_states: torch.Tensor
    target_last_hidden_states: torch.Tensor


def _get_target_backbone(target_model):
    model_type = str(target_model.config.model_type)
    if model_type in ("gemma4", "gemma4_unified"):
        if hasattr(target_model, "language_model"):
            return target_model.language_model
        if hasattr(target_model, "model") and hasattr(target_model.model, "language_model"):
            return target_model.model.language_model
        assert False, "Gemma4 target model must expose a text language_model."
    return getattr(target_model, "model", target_model)


def _get_hook_tensor(output):
    if isinstance(output, torch.Tensor):
        return output
    if isinstance(output, (tuple, list)) and output:
        first = output[0]
        if isinstance(first, torch.Tensor):
            return first
    raise TypeError(f"Unsupported target hook output type: {type(output)!r}")


def run_target_forward_with_hooks(
    *,
    target_model,
    input_ids: torch.Tensor,
    attention_mask: torch.Tensor,
    target_layer_ids,
    output_slice=None,
):
    backbone = _get_target_backbone(target_model)
    layer_modules = backbone.layers
    target_layer_ids = [int(layer_id) for layer_id in target_layer_ids]
    captured_hidden_states = {}
    handles = []

    def select_output(tensor):
        tensor = tensor.detach()
        if output_slice is None:
            return tensor
        # Copy just the local rows so a hook never retains a full TP batch.
        return tensor[output_slice].clone(memory_format=torch.contiguous_format)

    def capture_layer(layer_id: int):
        def hook(_module, _inputs, output):
            captured_hidden_states[layer_id] = select_output(_get_hook_tensor(output))

        return hook

    try:
        if -1 in target_layer_ids:
            handles.append(
                backbone.embed_tokens.register_forward_hook(capture_layer(-1))
            )
        for layer_id in target_layer_ids:
            if layer_id < 0:
                continue
            handles.append(
                layer_modules[layer_id].register_forward_hook(capture_layer(layer_id))
            )

        with torch.no_grad():
            target_output = target_model(
                input_ids=input_ids,
                attention_mask=attention_mask,
                output_hidden_states=False,
                use_cache=False,
            )
            target_last_hidden_states = select_output(target_output.last_hidden_state)
            target_hidden_states = torch.cat(
                [captured_hidden_states[layer_id] for layer_id in target_layer_ids],
                dim=-1,
            )
    finally:
        for handle in handles:
            handle.remove()
        captured_hidden_states.clear()

    return TargetForwardResult(
        target_hidden_states=target_hidden_states,
        target_last_hidden_states=target_last_hidden_states,
    )


@torch.no_grad()
def add_online_targets(batch, target_model, target_layer_ids):
    input_ids, attention_mask = batch["input_ids"], batch["attention_mask"]
    output_slice = None
    world_size = dist.get_world_size()
    if world_size > 1:
        batch_size, local_length = input_ids.shape
        max_length = input_ids.new_tensor(local_length)
        dist.all_reduce(max_length, op=dist.ReduceOp.MAX)
        # All TP ranks need identical inputs, ordered by the owning draft rank.
        tokens = torch.stack((input_ids, attention_mask), dim=1)
        tokens = F.pad(tokens, (0, int(max_length.item()) - local_length))
        gathered = tokens.new_empty((world_size * batch_size, *tokens.shape[1:]))
        dist.all_gather_into_tensor(gathered, tokens)
        input_ids, attention_mask = gathered.unbind(dim=1)
        start = dist.get_rank() * batch_size
        output_slice = (slice(start, start + batch_size), slice(local_length))

    # The TP row-parallel projections already reduce the layer outputs onto
    # every device. Keep this rank's examples at the hooks, before concatenation.
    result = run_target_forward_with_hooks(
        target_model=target_model,
        input_ids=input_ids,
        attention_mask=attention_mask,
        target_layer_ids=target_layer_ids,
        output_slice=output_slice,
    )
    padding = ~batch["attention_mask"].bool().unsqueeze(-1)
    batch["target_hidden_states"] = result.target_hidden_states.masked_fill_(padding, 0)
    batch["target_last_hidden_states"] = result.target_last_hidden_states.masked_fill_(padding, 0)
    return batch
