"""Diagonal attention-probe refresh for the Lumina-DiMOO Llama blocks."""

from dataclasses import dataclass, field
from types import SimpleNamespace

import torch
import torch.nn.functional as F
from torch import nn


@dataclass
class KV:
    key: torch.Tensor
    value: torch.Tensor


@dataclass
class BranchState:
    step: int = 0
    previous_ids: torch.Tensor | None = None
    probes: torch.Tensor | None = None
    probe_reference: torch.Tensor | None = None
    boundary: torch.Tensor | None = None
    kv: list[KV] = field(default_factory=list)


def _heads(x, n):
    return x.unflatten(-1, (n, x.shape[-1] // n)).transpose(1, 2)


def _qk(block, x_norm, length, positions=None):
    q = block.q_proj(x_norm)
    k = block.k_proj(x_norm)
    if block.q_norm is not None and block.k_norm is not None:
        q, k = block.q_norm(q).to(k.dtype), block.k_norm(k).to(k.dtype)
    q = _heads(q, block.config.n_heads)
    k = _heads(k, block.config.effective_n_kv_heads)
    rope = block.rotary_emb
    if positions is None:
        return rope(q, k)
    sin, cos = rope.get_rotary_embedding(length, q.device)
    sin, cos = sin.index_select(2, positions), cos.index_select(2, positions)
    dtype = torch.float32 if block.config.rope_full_precision else q.dtype
    q_out = rope.apply_rotary_pos_emb(sin.to(dtype), cos.to(dtype), q.to(dtype))
    k_out = rope.apply_rotary_pos_emb(sin.to(dtype), cos.to(dtype), k.to(dtype))
    return q_out.to(q.dtype), k_out.to(k.dtype)


def _attention(block, q, k, v):
    result = block._scaled_dot_product_attention(q, k, v, is_causal=False)
    return block.attn_out(result.transpose(1, 2).contiguous().flatten(2))


def _ffn(block, x):
    normalized = block.ff_norm(x)
    return block.ff_out(block.act(block.ff_proj(normalized)) * block.up_proj(normalized))


def _attention_rows(query, key):
    # Only probe rows are materialized; the main attention uses the native SDPA path.
    if query.size(1) != key.size(1):
        key = key.repeat_interleave(query.size(1) // key.size(1), dim=1)
    scores = (query @ key.transpose(-1, -2)).float() / query.size(-1) ** 0.5
    return scores.softmax(dim=-1)


class DiagonalProbeCache(nn.Module):
    """Keep a separate cache and diagonal probe reference for each CFG branch."""

    def __init__(self, model, options, *, profile_control=False):
        super().__init__()
        self.module = model
        self.options = options
        self.profile_control = profile_control
        self.states = {"cond": BranchState(), "uncond": BranchState()}
        self.steps = []
        self.events = []

    def _start_control(self):
        if self.profile_control:
            start = torch.cuda.Event(enable_timing=True)
            start.record()
            return start
        return None

    def _end_control(self, start):
        if start is not None:
            end = torch.cuda.Event(enable_timing=True)
            end.record()
            self.events.append((start, end))

    def _full(self, input_ids, state=None):
        core = self.module.model
        x = core.transformer.emb_drop(core.transformer.wte(input_ids))
        length = input_ids.shape[1]
        for index, block in enumerate(core.transformer.blocks):
            normalized = block.attn_norm(x)
            q, k = _qk(block, normalized, length)
            v = _heads(block.v_proj(normalized), block.config.effective_n_kv_heads)
            if state is not None:
                state.kv.append(KV(k, v))
                if index + 1 == self.options.split_layer:
                    start = self._start_control()
                    state.probe_reference = _attention_rows(q.index_select(2, state.probes), k)
                    self._end_control(start)
            x = x + _attention(block, q, k, v)
            x = x + _ffn(block, x)
            if state is not None and index + 1 == self.options.split_layer:
                state.boundary = x
        return x

    def _sparse_a(self, input_ids, state, changed, mask, stat):
        core = self.module.model
        blocks = core.transformer.blocks
        split = self.options.split_layer
        length = input_ids.shape[1]
        shallow = changed.clone()
        shallow[state.probes] = True
        shallow_indices = shallow.nonzero(as_tuple=True)[0]
        deep_indices = (shallow | mask).nonzero(as_tuple=True)[0]
        x = core.transformer.emb_drop(core.transformer.wte(input_ids.index_select(1, shallow_indices)))
        stat["rows"] = [shallow_indices.numel()] * split + [deep_indices.numel()] * (len(blocks) - split)
        for index, block in enumerate(blocks):
            if index == split:
                state.boundary.index_copy_(1, shallow_indices, x)
                x = state.boundary.index_select(1, deep_indices)
            indices = shallow_indices if index < split else deep_indices
            normalized = block.attn_norm(x)
            q, k = _qk(block, normalized, length, indices)
            v = _heads(block.v_proj(normalized), block.config.effective_n_kv_heads)
            kv = state.kv[index]
            kv.key.index_copy_(2, indices, k)
            kv.value.index_copy_(2, indices, v)
            if index + 1 == split:
                start = self._start_control()
                probe_rows = torch.searchsorted(indices, state.probes)
                observed = _attention_rows(q.index_select(2, probe_rows), kv.key)
                score = F.cosine_similarity(observed, state.probe_reference, dim=-1).mean(dim=1).amin().item()
                self._end_control(start)
                stat["probe_similarity"] = score
                if score < self.options.probe_threshold:
                    stat["discarded_rows"] = indices.numel() * (index + 1)
                    return None
            x = x + _attention(block, q, kv.key, kv.value)
            x = x + _ffn(block, x)
        # Keep the same LM-head shape as dense. The sampler consumes the fresh mask rows.
        full = x.new_zeros(1, length, x.shape[-1])
        full.index_copy_(1, deep_indices, x)
        return full

    def _init_probes(self, state, mask):
        visual = mask.nonzero(as_tuple=True)[0]
        count = min(self.options.probes, visual.numel())
        sample = torch.linspace(0, visual.numel() - 1, count, device=mask.device).long()
        state.probes = visual.index_select(0, sample)

    def _refresh(self, input_ids, state, stat, reason):
        state.kv.clear()
        state.boundary = None
        state.probe_reference = None
        stat["refresh"] = reason
        stat["rows"] = [input_ids.shape[1]] * len(self.module.model.transformer.blocks)
        return self._full(input_ids, state)

    def _forward_a(self, input_ids, state, changed, mask, stat):
        if state.step == 0:
            self._init_probes(state, mask)
            return self._refresh(input_ids, state, stat, "initial")

        hidden = self._sparse_a(input_ids, state, changed, mask, stat)
        if hidden is not None:
            return hidden
        return self._refresh(input_ids, state, stat, "probe")

    def _changed(self, input_ids, state):
        if state.previous_ids is None:
            return torch.ones_like(input_ids[0], dtype=torch.bool)
        return input_ids[0] != state.previous_ids[0]

    def _forward_hidden(self, input_ids, state, stat):
        changed = self._changed(input_ids, state)
        x = self._forward_a(input_ids, state, changed, input_ids[0] == self.options.mask_token, stat)
        # The sampler updates its input tensor in place after this forward.
        state.previous_ids = input_ids.clone()
        return x

    def forward(self, input_ids, *, infer, cat="", **kwargs):
        if cat not in self.states:
            return self.module(input_ids, infer=infer, cat=cat, **kwargs)
        core = self.module.model
        state = self.states[cat]
        length = input_ids.shape[1]
        stat = {"branch": cat, "step": state.step, "length": length, "rows": []}
        x = self._forward_hidden(input_ids, state, stat)

        state.step += 1
        self.steps.append(stat)
        x = core.transformer.ln_f(x)
        logits = F.linear(x, core.transformer.wte.weight) if core.config.weight_tying else core.transformer.ff_out(x)
        if core.config.scale_logits:
            logits.mul_(core.config.d_model ** -0.5)
        return SimpleNamespace(logits=logits)

    def control_ms(self):
        return sum(start.elapsed_time(end) for start, end in self.events) if self.profile_control else None
