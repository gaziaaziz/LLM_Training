import math

import torch
from torch import nn
from modelConfig import ModelConfig


class GQA(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()

        # assert config.q_heads % config.kv_heads == 0
        # assert config.model_dim % config.q_heads == 0
        # assert (config.model_dim // config.q_heads) % 2 == 0

        self.model_dim = config.model_dim
        self.q_heads = config.q_heads
        self.kv_heads = config.kv_heads
        self.head_dim = config.model_dim // config.q_heads
        self.group_size = config.q_heads // config.kv_heads

        self.Wq = nn.Linear(config.model_dim, self.head_dim * config.q_heads, bias=False)
        self.Wk = nn.Linear(config.model_dim, self.head_dim * config.kv_heads, bias=False)
        self.Wv = nn.Linear(config.model_dim, self.head_dim * config.kv_heads, bias=False)
        self.out = nn.Linear(config.model_dim, config.model_dim, bias=False)

        # RoPE tables, computed once: (max_seq_len, head_dim // 2)
        half_dim = self.head_dim // 2
        inv_freq = 1.0 / (10000 ** (torch.arange(half_dim) / half_dim))
        angles = torch.arange(config.seq_len)[:, None] * inv_freq[None, :]
        self.register_buffer("rope_cos", angles.cos(), persistent=False)
        self.register_buffer("rope_sin", angles.sin(), persistent=False)

    def apply_rope(self, x, start_pos = 0):
        # x: (B, heads, seq_len, head_dim)
        T = x.shape[2]
        half_dim = self.head_dim // 2

        cos = self.rope_cos[start_pos:T+start_pos][None, None, :, :]
        sin = self.rope_sin[start_pos:T+start_pos][None, None, :, :]

        x1 = x[..., :half_dim]
        x2 = x[..., half_dim:]

        return torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)

    def forward(self, x, cache=None, start_pos=0):
        B, T, _ = x.shape

        Q = self.Wq(x).view(B, T, self.q_heads, self.head_dim)
        K = self.Wk(x).view(B, T, self.kv_heads, self.head_dim)
        V = self.Wv(x).view(B, T, self.kv_heads, self.head_dim)

        # Put heads before sequence
        Q = Q.permute(0, 2, 1, 3)
        K = K.permute(0, 2, 1, 3)
        V = V.permute(0, 2, 1, 3)

        Q = self.apply_rope(Q, start_pos)
        K = self.apply_rope(K, start_pos)

        if cache is not None:
            if "k" in cache:
                K = torch.cat([cache["k"], K], dim=2)
                V = torch.cat([cache["v"], V], dim=2)
            cache["k"] = K
            cache["v"] = V
        
        T_k = K.shape[2]

        # Adjacent query heads share a KV head: q head h uses kv head h // group_size
        # Q: (B, kv_heads, group_size, T, D)
        Q = Q.reshape(B, self.kv_heads, self.group_size, T, self.head_dim)

        # K/V: (B, kv_heads, 1, T, D), shared across the group
        K = K.unsqueeze(2)
        V = V.unsqueeze(2)

        attn_scores = torch.einsum("bpgmd,bpgnd->bpgmn", Q, K)
        attn_scores = attn_scores / math.sqrt(self.head_dim)

        # Causal mask
        mask = torch.triu(
            torch.ones(T, T_k, device=x.device, dtype=torch.bool), diagonal=start_pos+1
        )
        attn_scores = attn_scores.masked_fill(mask, float("-inf"))

        attn_weights = torch.softmax(attn_scores, dim=-1)

        output = torch.einsum("bpgmn,bpgnd->bpgmd", attn_weights, V)

        # (B, kv_heads, group, T, D) -> (B, T, kv_heads, group, D) -> (B, T, model_dim)
        output = output.permute(0, 3, 1, 2, 4).contiguous()
        output = output.view(B, T, self.model_dim)

        return self.out(output)
