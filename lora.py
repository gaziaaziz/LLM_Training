import torch
from torch import nn


class LoRALinear(nn.Module):
    def __init__(self, base, r=8, alpha=16):
        super().__init__()
        self.base = base
        self.base.weight.requires_grad = False
        self.in_features = self.base.in_features
        self.out_features = self.base.out_features
        self.A = nn.Parameter(torch.randn(r, self.in_features, device=self.base.weight.device) * 0.01)
        self.B = nn.Parameter(torch.zeros(self.out_features, r, device=self.base.weight.device))
        self.scale = alpha / r

    def forward(self, x):
        return self.base(x) + self.scale * (x @ self.A.T @ self.B.T)


def add_lora(model, r=8, alpha=16, targets=("Wq", "Wk", "Wv", "out"),
             ffn_targets=("fc1", "fc2", "fc3")):
    for p in model.parameters():
        p.requires_grad = False

    for block in model.decoder_stack:
        for name in targets:                       # attention layers
            original = getattr(block.gqa, name)
            setattr(block.gqa, name, LoRALinear(original, r, alpha))
        for name in ffn_targets:                   # feed-forward layers
            original = getattr(block.ffn, name)
            setattr(block.ffn, name, LoRALinear(original, r, alpha))

    return model


def merged_state_dict(model):
    merged = {}
    with torch.no_grad():
        for k, v in model.state_dict().items():
            if k.endswith(".base.weight"):
                path = k.removesuffix(".base.weight")              
                layer = model.get_submodule(path)                   
                merged[path + ".weight"] = v + layer.scale * (layer.B @ layer.A)
            elif k.endswith(".A") or k.endswith(".B"):
                continue                                            
            else:
                merged[k] = v                                       
    return merged


def lora_state_dict(model):
    return {k: v for k, v in model.state_dict().items() if k.endswith(".A") or k.endswith(".B")}


if __name__ == "__main__":
    layer = nn.Linear(384, 128, bias=False)
    lora = LoRALinear(layer)
    x = torch.randn(2, 10, 384)
    print("step 1 | same output at start:", torch.allclose(layer(x), lora(x)))
    print("step 1 | trainable numbers:", sum(p.numel() for p in lora.parameters() if p.requires_grad))

    from modelConfig import ModelConfig
    from model import Model

    config = ModelConfig(vocab_size=50257, model_dim=384, no_of_layers=6,
                         hidden_dim=1024, seq_len=256, q_heads=6, kv_heads=2)
    model = Model(config)
    tokens = torch.randint(0, 50257, (2, 16))

    with torch.no_grad():
        before = model(tokens)
        add_lora(model)
        after = model(tokens)

    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    total = sum(p.numel() for p in model.parameters())
    print("step 2 | same output after wrapping:", torch.allclose(before, after))
    print(f"step 2 | trainable: {trainable:,} of {total:,} ({100 * trainable / total:.2f}%)")
    print("step 2 | Wq is now:", model.decoder_stack[0].gqa.Wq)