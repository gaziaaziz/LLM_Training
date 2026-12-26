from torch import nn
from gqa import GQA
from feed_forward import FeedForward
from modelConfig import ModelConfig


class Decoder(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.attn_norm = nn.RMSNorm(config.model_dim)
        self.gqa = GQA(config)
        self.ffn_norm = nn.RMSNorm(config.model_dim)
        self.ffn = FeedForward(config)

    def forward(self, x, cache=None, start_pos=0):
        x = x + self.gqa(self.attn_norm(x), cache=cache, start_pos=start_pos)
        x = x + self.ffn(self.ffn_norm(x))

        return x
