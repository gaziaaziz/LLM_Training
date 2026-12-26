from torch import nn
from decoder import Decoder
from modelConfig import ModelConfig


class Model(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.embedding_layer = nn.Embedding(config.vocab_size, config.model_dim)
        self.decoder_stack = nn.ModuleList(
            [Decoder(config) for _ in range(config.no_of_layers)]
        )
        self.final_rms = nn.RMSNorm(config.model_dim)
        self.final_layer = nn.Linear(config.model_dim, config.vocab_size, bias=False)

        self.apply(self._init_weights)

        # Weight tying (after init so both share the same initialized tensor)
        self.final_layer.weight = self.embedding_layer.weight

    @staticmethod
    def _init_weights(module):
        if isinstance(module, (nn.Linear, nn.Embedding)):
            nn.init.normal_(module.weight, mean=0.0, std=0.02)

    def forward(self, x, caches=None, start_pos=0):
        # x: (B, T) token ids -> (B, T, vocab_size) raw logits
        x = self.embedding_layer(x)

        for i, layer in enumerate(self.decoder_stack):
            layer_cache = caches[i] if caches is not None else None
            x = layer(x, layer_cache, start_pos)


        x = self.final_rms(x)

        return self.final_layer(x)
