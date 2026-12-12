"""Qwen3 draft models for evaluating SpecForge DFlash and DFlash2 exports."""

import torch
from torch import nn
from torch.nn import functional as F

from deepspec.modeling.dspark.qwen3.modeling import Qwen3DSparkDecoderLayer, Qwen3DSparkModel
from deepspec.utils.sampling import sample_tokens


class Qwen3DFlashModel(Qwen3DSparkModel):
    def compute_logits(self, hidden_states):
        return self.lm_head(hidden_states).float()


class GroupedCausalConv(nn.Module):
    """Convolve both sides of a sublayer with kernels derived from its input."""

    def __init__(self, config):
        super().__init__()
        self.block_size = config.block_size
        self.taps = config.conv_kernel_size
        self.group_size = config.conv_group_size
        if not 1 <= self.taps <= self.block_size or config.hidden_size % self.group_size:
            raise ValueError("Invalid DFlash2 convolution dimensions")
        self.groups = config.hidden_size // self.group_size
        self.base_kernel = nn.Parameter(torch.zeros(2, self.taps, config.hidden_size))
        self.kernel_projection = nn.Linear(config.hidden_size, 2 * self.taps * self.groups, bias=False)

    def convolve(self, hidden, coefficients, side):
        # [B, blocks, slots, groups, channels per group]. Left padding restarts at each anchor.
        blocks = hidden.unflatten(1, (-1, self.block_size)).unflatten(-1, (self.groups, self.group_size))
        base = self.base_kernel[side].unflatten(-1, (self.groups, self.group_size))
        kernels = coefficients.unflatten(1, (-1, self.block_size)).unsqueeze(-1) + base
        out = kernels[:, :, :, 0] * blocks
        for tap in range(1, self.taps):
            shifted = F.pad(blocks[:, :, :-tap], (0, 0, 0, 0, tap, 0))
            out = out + kernels[:, :, :, tap] * shifted
        return out.reshape_as(hidden)

    def prepare(self, hidden):
        coefficients = self.kernel_projection(hidden).unflatten(-1, (2, self.taps, self.groups))
        before, after = coefficients.unbind(dim=-3)
        return self.convolve(hidden, before, 0), after


class Qwen3DFlash2DecoderLayer(Qwen3DSparkDecoderLayer):
    def __init__(self, config, layer_idx):
        super().__init__(config, layer_idx)
        self.attention_conv = GroupedCausalConv(config)
        self.mlp_conv = GroupedCausalConv(config)

    def forward(self, hidden_states, past_key_value=None, **kwargs):
        update, kernel = self.attention_conv.prepare(self.input_layernorm(hidden_states))
        update = self.self_attn(hidden_states=update, past_key_values=past_key_value, **kwargs)[0]
        hidden_states = hidden_states + self.attention_conv.convolve(update, kernel, 1)
        update, kernel = self.mlp_conv.prepare(self.post_attention_layernorm(hidden_states))
        return hidden_states + self.mlp_conv.convolve(self.mlp(update), kernel, 1)


class CandidateSelector(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hidden_projection = nn.Linear(config.hidden_size, config.selector_rank, bias=False)
        self.predecessor_codebook = nn.Parameter(torch.zeros(config.vocab_size, config.selector_rank))
        self.successor_codebook = nn.Parameter(torch.zeros(config.vocab_size, config.selector_rank))

    def walk(self, candidate_ids, unary_scores, hidden_states, previous, temperature):
        context = self.hidden_projection(hidden_states)
        successors = self.successor_codebook[candidate_ids]
        tokens, rows = [], []
        for slot in range(candidate_ids.size(1)):
            state = self.predecessor_codebook[previous] * context[:, slot]
            transition = torch.einsum("br,bkr->bk", state, successors[:, slot])
            scores = unary_scores[:, slot] + transition
            chosen = sample_tokens(scores[:, None], temperature)
            previous = candidate_ids[:, slot].gather(1, chosen).squeeze(1)
            tokens.append(previous)
            rows.append(scores)
        return torch.stack(tokens, dim=1), torch.stack(rows, dim=1)


class Qwen3DFlash2Model(Qwen3DFlashModel):
    decoder_layer_cls = Qwen3DFlash2DecoderLayer
    _no_split_modules = ["Qwen3DFlash2DecoderLayer"]

    def __init__(self, config):
        super().__init__(config)
        self.candidate_selector = CandidateSelector(config)
        self.post_init()

    def sample_draft_tokens(self, base_logits, *, first_prev_token_ids, temperature=0.0, hidden_states):
        scores, candidates = base_logits.topk(self.config.selector_top_k, dim=-1)
        scores = scores * self.config.output_multiplier
        cap = self.config.final_logit_softcapping
        if cap is not None:
            scores = (scores / cap).tanh() * cap
        tokens, rows = self.candidate_selector.walk(
            candidates, scores, hidden_states, first_prev_token_ids, temperature
        )
        # DeepSpec verifies against the conditional proposal distribution on the full vocabulary.
        logits = torch.full_like(base_logits, -torch.inf)
        if temperature < 1e-5:
            # A tie among top-k candidates must assign mass to the token the walk chose.
            logits.scatter_(-1, tokens.unsqueeze(-1), 0.0)
        else:
            logits.scatter_(-1, candidates, rows)
        return tokens, logits
