
"""Tokenize input.txt with GPT-2 BPE and save training/validation token IDs."""
import numpy as np
import tiktoken


def prepare_shakespeare():
    enc = tiktoken.get_encoding("gpt2")

    with open("input.txt", "r", encoding="utf-8") as f:
        text = f.read()

    split = int(0.9 * len(text))

    train_ids = enc.encode_ordinary(text[:split])
    val_ids = enc.encode_ordinary(text[split:])

    assert max(train_ids + val_ids) < enc.n_vocab

    np.array(train_ids, dtype=np.uint16).tofile("shakespeare_train.bin")
    np.array(val_ids, dtype=np.uint16).tofile("shakespeare_val.bin")

    print(f"Train: {len(train_ids):,} tokens, Val: {len(val_ids):,} tokens")


if __name__ == "__main__":
    prepare_shakespeare()
