from dataclasses import dataclass


@dataclass
class ModelConfig:
    vocab_size: int
    model_dim: int
    no_of_layers: int
    hidden_dim: int
    seq_len: int
    q_heads: int
    kv_heads: int

    def __post_init__(self):
        assert self.q_heads % self.kv_heads == 0, "q_heads must be divisible by kv_heads"
        assert self.model_dim % self.q_heads == 0, "model_dim must be divisible by q_heads"

    @property
    def head_dim(self):
        return self.model_dim // self.q_heads


LLAMA_3_2_1B = ModelConfig(
    vocab_size=128256,
    model_dim=2048,
    no_of_layers=16,
    hidden_dim=8192,
    seq_len=131072,
    q_heads=32,
    kv_heads=8,
)

LLAMA_3_2_3B = ModelConfig(
    vocab_size=128256,
    model_dim=3072,
    no_of_layers=28,
    hidden_dim=8192,
    seq_len=131072,
    q_heads=24,
    kv_heads=8,
)