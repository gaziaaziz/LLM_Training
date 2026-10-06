import torch
from torch import nn
import math


class GQA(nn.Module):
    def __init__(self, model_dim, q_heads, kv_heads):
        super().__init__()

        assert q_heads % kv_heads == 0
        assert model_dim % q_heads == 0
        assert (model_dim // q_heads) % 2 == 0

        self.model_dim = model_dim
        self.q_heads = q_heads
        self.kv_heads = kv_heads
        self.hq_dim = model_dim // q_heads
        self.group_size = q_heads // kv_heads

        self.Wq = nn.Linear(
            model_dim,
            self.hq_dim * q_heads
        )

        self.Wk = nn.Linear(
            model_dim,
            self.hq_dim * kv_heads
        )

        self.Wv = nn.Linear(
            model_dim,
            self.hq_dim * kv_heads
        )

        self.out = nn.Linear(
            model_dim,
            model_dim
        )

    def apply_rope(self, x):

        # x: (B, heads, seq_len, head_dim)

        B, H, T, D = x.shape

        half_dim = D // 2

        positions = torch.arange(
            T,
            device=x.device
        )

        inv_freq = 1.0 / (
            10000 ** (
                torch.arange(
                    0,
                    half_dim,
                    device=x.device
                ) / half_dim
            )
        )

        angles = positions[:, None] * inv_freq[None, :]

        cos = angles.cos()[None, None, :, :]
        sin = angles.sin()[None, None, :, :]

        x1 = x[..., :half_dim]
        x2 = x[..., half_dim:]

        rotated = torch.cat(
            [
                x1 * cos - x2 * sin,
                x1 * sin + x2 * cos
            ],
            dim=-1
        )

        return rotated

    def forward(self, x):

        B, T, _ = x.shape

        Q = self.Wq(x)
        K = self.Wk(x)
        V = self.Wv(x)

        Q = Q.view(
            B, T,
            self.q_heads,
            self.hq_dim
        )

        K = K.view(
            B, T,
            self.kv_heads,
            self.hq_dim
        )

        V = V.view(
            B, T,
            self.kv_heads,
            self.hq_dim
        )

        # Put heads before sequence
        Q = Q.permute(0, 2, 1, 3)
        K = K.permute(0, 2, 1, 3)
        V = V.permute(0, 2, 1, 3)

        # Q: (B, q_heads,  T, D)
        # K: (B, kv_heads, T, D)
        # V: (B, kv_heads, T, D)

        Q = self.apply_rope(Q)
        K = self.apply_rope(K)

        Q = Q.view(
            B,
            self.group_size,
            self.kv_heads,
            T,
            self.hq_dim
        )

        # K/V are shared across groups
        K = K.unsqueeze(1)
        V = V.unsqueeze(1)

        # K/V:
        # (B, 1, kv_heads, T, D)

        attn_scores = torch.einsum(
            "bgpmd,bgpnd->bgpmn",
            Q,
            K
        )

        attn_scores = attn_scores / math.sqrt(
            self.hq_dim
        )

        # 7. Causal mask
        mask = torch.triu(
            torch.ones(
                T, T,
                device=x.device,
                dtype=torch.bool
            ),
            diagonal=1
        )

        attn_scores = attn_scores.masked_fill(
            mask,
            float("-inf")
        )

        attn_weights = torch.softmax(
            attn_scores,
            dim=-1
        )

        output = torch.einsum(
            "bgpmn,bgpnd->bgpmd",
            attn_weights,
            V
        )

        output = output.permute(
            0, 3, 1, 2, 4
        ).contiguous()

        output = output.view(
            B,
            T,
            self.model_dim
        )

        output = self.out(output)

        return output