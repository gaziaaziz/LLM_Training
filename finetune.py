from train import Trainer

if __name__ == "__main__":
    trainer = Trainer(train_path="TinyStoriesInstructData/tinystoriesinstruct_train.bin",
                      val_path="TinyStoriesInstructData/tinystoriesinstruct_valid.bin",
                      chckpnt_path="checkpoints/best.pt",   
                      lr=3e-5,
                      min_lr=3e-6,
                      warmup_steps=100,
                      max_steps=5000,
                      eval_interval=500,
                      eval_steps=200,
                      checkpoint_dir="checkpoints_sft",
                      metrics_path="metrics_sft.csv",
                      block_size=512,     
                      batch_size=8,       
                      aligned=True)       
    trainer.train()