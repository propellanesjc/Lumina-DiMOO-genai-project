"""Checkpoint-compatible inference for the published DiMOO-Shortcut.

Architecture reference: https://github.com/Kaiwen-Zhu/MIGM-Shortcut
"""

from copy import copy
import math

import torch
from torch import nn

from model.modeling_llada import BufferCache, LLaDALlamaBlock, LayerNorm


class TimestepEmbedder(nn.Module):
    def __init__(self, width):
        super().__init__()
        intermediate = round(math.sqrt(256 * width))
        self.mlp = nn.Sequential(nn.Linear(256, intermediate), nn.SiLU(), nn.Linear(intermediate, width))
        frequencies = torch.exp(-math.log(10000) * torch.arange(128, dtype=torch.float32) / 128)
        self.register_buffer("frequencies", frequencies, persistent=False)

    def forward(self, mask_ratio):
        angles = (mask_ratio.float() * 1000)[:, None] * self.frequencies[None, :]
        return self.mlp(torch.cat((angles.cos(), angles.sin()), dim=-1))


class ShortcutCrossAttention(LLaDALlamaBlock):
    def forward(self, features, tokens, positions):
        normalized = self.attn_norm(features)
        tokens = self.attn_norm(tokens)
        head_dim = self.config.d_model // self.config.n_heads
        q = self.q_proj(normalized).unflatten(-1, (self.config.n_heads, head_dim)).transpose(1, 2)
        k = self.k_proj(tokens).unflatten(-1, (self.config.effective_n_kv_heads, head_dim)).transpose(1, 2)
        v = self.v_proj(tokens).unflatten(-1, (self.config.effective_n_kv_heads, head_dim)).transpose(1, 2)

        if self.config.rope:
            original_dtype = q.dtype
            dtype = torch.float32 if self.config.rope_full_precision else original_dtype
            sin, cos = self.rotary_emb.get_rotary_embedding(q.size(2), q.device)
            sin, cos = sin.to(dtype), cos.to(dtype)
            q = self.rotary_emb.apply_rotary_pos_emb(sin, cos, q.to(dtype)).to(original_dtype)
            k = self.rotary_emb.apply_rotary_pos_emb(
                sin.index_select(2, positions), cos.index_select(2, positions), k.to(dtype)
            ).to(original_dtype)

        attention = self._scaled_dot_product_attention(q, k, v, is_causal=False)
        residual = features + self.attn_out(attention.transpose(1, 2).contiguous().flatten(2))
        normalized = self.ff_norm(residual)
        return residual + self.ff_out(self.act(self.ff_proj(normalized)) * self.up_proj(normalized))


class DiMOOShortcut(nn.Module):
    """One cross-attention block and one self-attention block at half width."""

    def __init__(self, base_config):
        super().__init__()
        config = copy(base_config)
        config.init_device = "cpu"
        width = config.d_model
        config.d_model = width // 2
        cache = BufferCache()

        self.proj_in = nn.Linear(width, config.d_model)
        self.new_token_proj_in = nn.Linear(width, config.d_model)
        self.proj_out = nn.Linear(config.d_model, width)
        self.blocks = nn.ModuleList([nn.ModuleDict({
            "cross_attn": ShortcutCrossAttention(0, config, cache),
            "self_attn": LLaDALlamaBlock(0, config, cache),
        })])
        self.ln_f = LayerNorm.build(config)
        self.time_embedder = TimestepEmbedder(config.d_model)
        self.adaLN_modulation = nn.Linear(config.d_model, 2 * config.d_model)

    def forward(self, features, token_embeddings, token_positions, mask_ratio):
        block = self.blocks[0]
        hidden = self.proj_in(features)
        tokens = self.new_token_proj_in(token_embeddings)
        hidden = block["cross_attn"](hidden, tokens, token_positions)
        hidden, _ = block["self_attn"](hidden)
        hidden = self.ln_f(hidden)
        scale, shift = self.adaLN_modulation(self.time_embedder(mask_ratio)).unsqueeze(1).chunk(2, dim=-1)
        return features + self.proj_out(hidden * (1 + scale) + shift)


def load_dimoo_shortcut(base_config, checkpoint, device):
    model = DiMOOShortcut(base_config)
    weights = torch.load(checkpoint, map_location="cpu", weights_only=True, mmap=True)
    model.load_state_dict(weights, strict=True)
    return model.to(device).eval()
