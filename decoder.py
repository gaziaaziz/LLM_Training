import torch
from torch import nn
from gqa import GQA
from feed_forward import FeedForward

class Decoder(nn.Module):
    def __init__(self, model_dim, hidden_dim, q_heads, kv_heads):
        super().__init__()
        self.rmsnorm = nn.RMSNorm(model_dim)
        self.gqa = GQA(model_dim, q_heads, kv_heads)
        self.ffnorm = nn.RMSNorm(model_dim)
        self.ffn = FeedForward(model_dim, hidden_dim)


    def forward(self, x):
        x = x + self.gqa(self.rmsnorm(x))
        x = x + self.ffn(self.ffnorm(x))

        return x


