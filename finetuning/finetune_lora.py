from train import Trainer

if __name__ == "__main__":
    trainer = Trainer(train_path="TinyStoriesInstructData/tinystoriesinstruct_train.bin",
                      val_path="TinyStoriesInstructData/tinystoriesinstruct_valid.bin",
                      chckpnt_path="checkpoints/best.pt",   # the 256-context pretrained model
                      lr=1e-3,            # higher than full fine-tuning: few, zero-started matrices
                      min_lr=1e-4,
                      warmup_steps=100,
                      max_steps=5000,
                      eval_interval=500,
                      eval_steps=200,
                      checkpoint_dir="checkpoints_lora_256_lr1e-3",
                      metrics_path="metrics_lora_256_lr1e-3.csv",
                      block_size=256,     # same data setup as the full fine-tune, for a fair comparison
                      batch_size=16,
                      aligned=True,
                      use_lora=True,
                      lora_r=8,
                      lora_alpha=16)
    trainer.train()