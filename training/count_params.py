from train import Trainer


def count_params(model):
    # parameters() de-duplicates shared tensors, so the tied embedding/output weight is counted once
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    embedding = model.embedding_layer.weight.numel()
    return total, trainable, embedding


def main():
    model = Trainer().model
    total, trainable, embedding = count_params(model)

    print(f"Total params:         {total:,} ({total / 1e6:.2f}M)")
    print(f"Trainable params:     {trainable:,}")
    print(f"Embedding params:     {embedding:,} (tied with output layer)")
    print(f"Non-embedding params: {total - embedding:,} ({(total - embedding) / 1e6:.2f}M)")

    print("\nPer-module breakdown:")
    for name, module in model.named_children():
        n = sum(p.numel() for p in module.parameters())
        print(f"  {name:<16} {n:>12,}")


if __name__ == "__main__":
    main()
