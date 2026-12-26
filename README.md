# LLM Training from Scratch

A small Llama-style language model built from scratch in PyTorch, then pretrained, improved, sped up and fine-tuned, to learn every stage of how modern LLMs are made. Trained on a single NVIDIA A100 (40 GB) on the Texas A&M Grace cluster.

The final model writes simple children's stories and, after instruction tuning, follows prompts such as required words, features and a plot summary.

## Pipeline

| Stage | What was done | Main files |
|---|---|---|
| 1. Model | Decoder-only transformer with GQA, RoPE, SwiGLU, RMSNorm and weight tying | `modelConfig.py`, `model.py`, `decoder.py`, `gqa.py`, `feed_forward.py` |
| 2. Data | GPT-2 tokenization of Shakespeare, TinyStories V2 and TinyStories-Instruct into `uint16` token files | `prepare_shakespeare.py`, `prepare_tinystories.py`, `prepare_data.py` |
| 3. Pretraining | Training loop with AdamW, warmup + cosine decay, bf16, `torch.compile`, checkpoints and metrics | `train.py`, `main.py`, `train.slurm` |
| 4. Generation | Sampling with temperature, top-k and top-p, plus a KV cache | `generator.py`, `gqa.py` |
| 5. Full fine-tuning | Instruction tuning on TinyStories-Instruct from the pretrained checkpoint | `finetune.py`, `finetune.slurm` |
| 6. LoRA | Low-rank adapters written from scratch, with merged checkpoints | `lora.py`, `finetune_lora.py`, `finetune_lora.slurm` |

## Model

| Setting | Value |
|---|---|
| Parameters | 28.7M (19.3M of them in the embedding table, shared with the output layer) |
| Layers | 6 decoder blocks, pre-norm with residual connections |
| Width | 384 |
| Attention | Grouped-query attention: 6 query heads share 2 key/value heads (head size 64) |
| Positions | Rotary position embeddings (RoPE) |
| Feed-forward | SwiGLU, hidden size 1,024 |
| Normalization | RMSNorm |
| Tokenizer | GPT-2 BPE via `tiktoken` (50,257 tokens) |

## Results

### Pretraining on TinyStories V2 (540.7M tokens, about one pass)

| Run | Context | Training recipe | Validation loss | Time |
|---|---|---|---|---|
| Shakespeare (302K tokens) | 128 | constant learning rate | 4.68 best, then overfit to 7.27 | minutes |
| TinyStories, first run | 128 | constant learning rate 3e-4 | 1.622 | 2 h 24 min |
| TinyStories, improved | 256 | warmup + cosine decay, weight decay on matrices only, bf16, `torch.compile` | **1.404** | 47 min |

Moving from Shakespeare to TinyStories fixed overfitting (more data, not a different model). The improved recipe lowered loss and ran about 3 times faster per step.

### Instruction tuning on TinyStories-Instruct (637.8M tokens available, 20M used)

All runs start from the improved pretrained model and train for 5,000 steps at 4,096 tokens per step.

| Method | Setup | Trainable parameters | Best validation loss |
|---|---|---|---|
| Full fine-tuning | context 256, random windows | 28.7M | 1.616 |
| Full fine-tuning | context 512, windows aligned to examples | 28.7M | **1.543** |
| LoRA r=8, attention | context 512 | 122,880 (0.43%) | 1.872 |
| LoRA r=8, attention | context 256 | 122,880 | 1.885 |
| LoRA r=32, attention | context 256 | 491,520 | 1.843 |
| LoRA r=8, attention, learning rate 1e-3 | context 256 | 122,880 | 1.856 |
| LoRA r=8, attention + feed-forward, learning rate 1e-3 | context 256 | 325,632 (1.12%) | 1.793 |

Findings:

- Fine-tuned models follow the prompt's required words far more often than the pretrained model, and write complete, grammatical stories. Features like "BadEnding" are still often ignored.
- LoRA stayed well behind full fine-tuning. Context length was not the cause (256 and 512 gave the same result). Adding the feed-forward layers helped most, more than raising the rank or the learning rate.
- A LoRA adapter is 0.51 MB, against 116 MB for a full checkpoint. Saved checkpoints are merged, so they load and run like a normal model.

Training curves are in `results/`.

## Running it

### Setup

```bash
uv sync
```

### 1. Get the data

```bash
mkdir -p TinyStoriesData TinyStoriesInstructData
wget -P TinyStoriesData https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-train.txt
wget -P TinyStoriesData https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/TinyStoriesV2-GPT4-valid.txt
wget -P TinyStoriesInstructData https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/main/TinyStories-Instruct-train.txt
wget -P TinyStoriesInstructData https://huggingface.co/datasets/roneneldan/TinyStoriesInstruct/resolve/main/TinyStories-Instruct-valid.txt
```

### 2. Tokenize

```bash
uv run prepare_tinystories.py
```

Set the input and output paths in the `__main__` block for each dataset. Each story or example is tokenized and followed by the end-of-text token (50256).

### 3. Pretrain

```bash
sbatch train.slurm        # runs main.py
```

Settings are the defaults of `Trainer` in `train.py`. Checkpoints go to `checkpoints/`, metrics to `metrics.csv`.

### 4. Generate

```bash
uv run generator.py
```

Choose the checkpoint and prompts in the `__main__` block. An empty prompt writes a story from scratch.

### 5. Fine-tune

```bash
sbatch finetune.slurm        # full fine-tuning (finetune.py)
sbatch finetune_lora.slurm   # LoRA (finetune_lora.py)
```

Each launcher sets its own learning rate, context, checkpoint folder and metrics file. Instruction prompts use the training data's format:

```
Words: umbrella, river, brave
Features: Dialogue, BadEnding
Summary: A little boy loses his umbrella in the river and tries to get it back.
Story: 
```

### Notes for clusters

- The Slurm scripts are written for TAMU Grace; change the account, partition and paths for another system.
- `torch.compile` writes many small cache files. The scripts point the Triton and Inductor caches at scratch storage to avoid home-folder file limits.
- Datasets, checkpoints and logs are excluded by `.gitignore`.

## Key lessons

- **Data before architecture:** the first model overfit because 28.7M parameters saw only 302K tokens; more data fixed it, not a different model.
- **Check speed when data grows:** memory-mapping a 1 GB file on a network drive made training 10 times slower; loading it into RAM fixed it.
- **Learning-rate schedules matter:** with a constant rate the loss flattened halfway; cosine decay kept it improving.
- **bf16 and `torch.compile`** gave about 3 times the speed with no loss in quality.
- **A KV cache must change only speed:** verified by identical greedy output with and without it.
- **Fine-tuning data shape matters:** examples longer than the context, or windows starting mid-example, hide the instructions from the model.
- **Change one thing at a time:** each experiment kept tokens per step and other settings fixed so results could be compared.