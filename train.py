import csv
import math
import os

import torch
import torch.optim as optim
import torch.nn.functional as F

from modelConfig import ModelConfig
from model import Model
from prepare_data import PrepareData
from torch.utils.data import DataLoader, RandomSampler
from tqdm import tqdm
from lora import add_lora, merged_state_dict, lora_state_dict

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
class Trainer():
    def __init__(self, 
                train_path= "TinyStoriesData/tinystories_train.bin",
                val_path= "TinyStoriesData/tinystories_val.bin",
                chckpnt_path= None,
                lr= 3e-4,
                min_lr= 3e-5,
                warmup_steps= 2_000,
                max_steps= 130_000,
                eval_interval= 2_000,
                eval_steps= 200,
                checkpoint_dir= "checkpoints",
                metrics_path= "metrics.csv",
                block_size= 256,
                batch_size= 16,
                aligned= False,
                use_lora= False,
                lora_r= 8,
                lora_alpha= 16):
        self.train_path = train_path
        self.val_path = val_path
        self.batch_size = batch_size  # keep batch_size x block_size = 4,096 tokens per step
        self.block_size = block_size  # context length; also sets the RoPE table size below
        self.aligned = aligned        # True: every window starts at the beginning of an example
        self.use_lora = use_lora      # True: freeze the model and train only small LoRA matrices
        self.lora_r = lora_r
        self.lora_alpha = lora_alpha
        self.lr = lr                # peak learning rate
        self.min_lr = min_lr            # learning rate at the last step
        self.warmup_steps = warmup_steps
        self.max_steps = max_steps
        self.eval_interval = eval_interval
        self.eval_steps = eval_steps
        self.config = ModelConfig(
            vocab_size=50257,
            model_dim=384,
            no_of_layers=6,
            hidden_dim=1024,
            seq_len=self.block_size,
            q_heads=6,
            kv_heads=2,
        )
        self.model = Model(self.config).to(device)
        if chckpnt_path is not None:
            checkpoint = torch.load(chckpnt_path, weights_only=False, map_location=device)
            self.model.load_state_dict(checkpoint["model_state_dict"])
            print(f"Loaded {chckpnt_path} (step {checkpoint['step']:,}, val loss {checkpoint['val_loss']:.4f})")
        if self.use_lora:
            # After loading (so the trained weights get wrapped) and before compiling
            # (so the compiled model includes the LoRA side paths)
            add_lora(self.model, self.lora_r, self.lora_alpha)
            trainable = sum(p.numel() for p in self.model.parameters() if p.requires_grad)
            total = sum(p.numel() for p in self.model.parameters())
            print(f"LoRA on (r={self.lora_r}, alpha={self.lora_alpha}): "
                  f"{trainable:,} of {total:,} parameters trainable ({100 * trainable / total:.2f}%)")
        # Compiled copy used for forward passes; self.model is still used for saving,
        # so checkpoint keys stay the same and generator.py can load them
        self.compiled_model = torch.compile(self.model) if device == "cuda" else self.model
        self.checkpoint_dir = checkpoint_dir
        self.chckpnt_path = chckpnt_path
        self.metrics_path = metrics_path


    def prepare_dataloaders(self):
        self.train_dataset = PrepareData(self.block_size, self.train_path, aligned=self.aligned)
        self.val_dataset = PrepareData(self.block_size, self.val_path, aligned=self.aligned)

        # Sampling with replacement draws random windows in small chunks, so no full-dataset
        # permutation is built (that would be GBs of memory for a large dataset)
        self.train_dataloader = self.make_loader(self.train_dataset, self.max_steps)
        self.train_eval_loader = self.make_loader(self.train_dataset, self.eval_steps)
        self.val_loader = self.make_loader(self.val_dataset, self.eval_steps)

    def make_loader(self, dataset, no_of_batches):
        sampler = RandomSampler(dataset, replacement=True, num_samples=no_of_batches * self.batch_size)
        return DataLoader(dataset, batch_size= self.batch_size, sampler= sampler, drop_last= True)

    def count_tokens(self):
        train_tokens = len(self.train_dataset.data)
        val_tokens = len(self.val_dataset.data)
        total_tokens = self.max_steps * self.tokens_per_step
        print(
            f"Dataset tokens | Train: {train_tokens:,} | Val: {val_tokens:,}\n"
            f"Training tokens processed | Per step: {self.tokens_per_step:,} | "
            f"Total ({self.max_steps:,} steps): {total_tokens:,} "
            f"(~{total_tokens / train_tokens:.1f} passes over the train set)\n"
            f"Context {self.block_size} | Batch {self.batch_size} | "
            f"Aligned windows: {self.aligned} ({len(self.train_dataset):,} train windows)"
        )
        return train_tokens, val_tokens

    def get_lr(self, step):
        # Linear warmup, then cosine decay from self.lr down to self.min_lr
        if step <= self.warmup_steps:
            return self.lr * step / self.warmup_steps
        progress = (step - self.warmup_steps) / (self.max_steps - self.warmup_steps)
        return self.min_lr + 0.5 * (self.lr - self.min_lr) * (1 + math.cos(math.pi * progress))

    def save_checkpoint(self, path, optimizer, step, val_loss):
        if self.use_lora:
            # Small file with only the trained LoRA matrices, to compare sizes
            torch.save(lora_state_dict(self.model), path.replace(".pt", "_lora_only.pt"))
        torch.save(
            {
                "step": step,
                "tokens_seen": step * self.tokens_per_step,
                # With LoRA: A and B folded into normal weights, so generator.py loads it as usual
                "model_state_dict": merged_state_dict(self.model) if self.use_lora else self.model.state_dict(),
                "optimizer_state_dict": optimizer.state_dict(),
                "val_loss": val_loss,
                "config": self.config,
            },
            path,
        )


    def train(self):
        self.prepare_dataloaders()
        self.tokens_per_step = self.batch_size * self.block_size
        if self.use_lora:
            # Only the LoRA matrices are trainable; no weight decay, which would pull
            # the learned change back towards zero
            trainable = [p for p in self.model.parameters() if p.requires_grad]
            param_groups = [{"params": trainable, "weight_decay": 0.0}]
        else:
            # Weight decay only on matrices; none on 1-D parameters (RMSNorm scales)
            decay = [p for p in self.model.parameters() if p.dim() >= 2]
            no_decay = [p for p in self.model.parameters() if p.dim() < 2]
            param_groups = [
                {"params": decay, "weight_decay": 0.1},
                {"params": no_decay, "weight_decay": 0.0},
            ]
        optimizer = optim.AdamW(param_groups, lr=self.lr, betas=(0.9, 0.95))

        self.count_tokens()

        os.makedirs(self.checkpoint_dir, exist_ok=True)
        best_val_loss = float("inf")
        with open(self.metrics_path, "w", newline="") as f:
            csv.writer(f).writerow(["step", "tokens_seen", "train_loss", "train_acc", "val_loss", "val_acc"])

        self.model.train()

        # Progress bar over all steps; shows the average training loss of recent steps
        pbar = tqdm(self.train_dataloader, desc="Training", total=self.max_steps)
        running_loss = 0.0
        log_every = 50

        for step, (x, y) in enumerate(pbar, start=1):
            lr = self.get_lr(step)
            for group in optimizer.param_groups:
                group["lr"] = lr

            x = x.to(device)
            y = y.to(device)
            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = self.compiled_model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1)
                )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
            optimizer.step()

            # detach() keeps the sum on the GPU; .item() is called only every log_every steps,
            # because it makes the CPU wait for the GPU
            running_loss += loss.detach()
            if step % log_every == 0:
                pbar.set_postfix(loss=f"{running_loss.item() / log_every:.4f}", lr=f"{lr:.2e}")
                running_loss = 0.0

            if step % self.eval_interval != 0 and step != self.max_steps:
                continue

            avg_train_loss, train_acc, avg_val_loss, val_acc = self.eval()
            self.model.train()
            tqdm.write(
                f"Step {step}/{self.max_steps} | "
                f"Train Loss: {avg_train_loss:.4f} | Train Acc: {train_acc:.4f} | "
                f"Validation Loss: {avg_val_loss:.4f} | Validation Acc: {val_acc:.4f}"
            )

            with open(self.metrics_path, "a", newline="") as f:
                csv.writer(f).writerow([step, step * self.tokens_per_step, avg_train_loss, train_acc, avg_val_loss, val_acc])

            self.save_checkpoint(os.path.join(self.checkpoint_dir, "latest.pt"), optimizer, step, avg_val_loss)
            if avg_val_loss < best_val_loss:
                best_val_loss = avg_val_loss
                self.save_checkpoint(os.path.join(self.checkpoint_dir, "best.pt"), optimizer, step, avg_val_loss)
                tqdm.write(f"New best model saved (val loss {best_val_loss:.4f})")

    def eval(self):
        self.model.eval()
        avg_train_loss, train_acc = self.evaluate(self.train_eval_loader, "Eval (train)")
        avg_val_loss, val_acc = self.evaluate(self.val_loader, "Eval (val)")
        return avg_train_loss, train_acc, avg_val_loss, val_acc

    @torch.no_grad()
    def evaluate(self, loader, desc):
        # Estimates loss/accuracy on eval_steps random batches rather than the full split
        losses = []
        correct = total = 0

        for x, y in tqdm(loader, desc=desc, leave=False):
            x = x.to(device)
            y = y.to(device)

            with torch.autocast(device_type=device, dtype=torch.bfloat16, enabled=(device == "cuda")):
                logits = self.compiled_model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1)
                )

            losses.append(loss.item())
            correct += (logits.argmax(dim=-1) == y).sum().item()
            total += y.numel()

        return sum(losses) / len(losses), correct / total