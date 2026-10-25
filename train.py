import torch
import torch.optim as optim
import torch.nn.functional as F

from modelConfig import ModelConfig
from model import Model
from prepare_data import PrepareData
from torch.utils.data import DataLoader
from tqdm import tqdm

device = (
    "cuda" if torch.cuda.is_available()
    else "mps" if torch.backends.mps.is_available()
    else "cpu"
)
class Trainer():
    def __init__(self):
        self.batch_size = 32
        self.block_size = 128
        self.lr = 3e-4
        self.config = ModelConfig(
            vocab_size=50257,
            model_dim=384,
            no_of_layers=6,
            hidden_dim=1024,
            seq_len=128,
            q_heads=6,
            kv_heads=2,
        )
        self.model = Model(self.config).to(device)



    def prepare_dataloaders(self):
        self.train_dataset = PrepareData(self.block_size, "train")
        self.val_dataset = PrepareData(self.block_size, "val")

        self.train_dataloader = DataLoader(self.train_dataset, batch_size= self.batch_size, shuffle= True, drop_last= True)
        self.val_loader = DataLoader(self.val_dataset, batch_size= self.batch_size, shuffle= False, drop_last= True)


    def train(self):
        self.prepare_dataloaders()
        self.no_of_epochs = 20
        self.no_of_steps = len(self.train_dataset) // self.batch_size
        optimizer = optim.AdamW(
            self.model.parameters(),
            lr=self.lr,
            weight_decay=0.1,
            betas=(0.9, 0.95),
        )

        train_iterator = iter(self.train_dataloader)

        for epoch in range(self.no_of_epochs):
            self.model.train()

            for step in tqdm(range(self.no_of_steps), desc=f"Epoch {epoch + 1}/{self.no_of_epochs}"):
                try:
                    x, y = next(train_iterator)
                except StopIteration:
                    train_iterator = iter(self.train_dataloader)
                    x, y = next(train_iterator)

                x = x.to(device)
                y = y.to(device)
                logits = self.model(x)
                loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y.reshape(-1)
                )

                optimizer.zero_grad()
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
            avg_train_loss, avg_val_loss = self.eval()
            print(
                f"Step {epoch + 1}/{self.no_of_epochs} | "
                f"Train Loss: {avg_train_loss:.4f} | "
                f"Validation Loss: {avg_val_loss:.4f}"
            )
    def eval(self):
        val_iterator = iter(self.val_loader)

        train_losses = []
        val_losses = []

        self.model.eval()

        with torch.no_grad():
            eval_steps = len(self.train_dataset) // self.batch_size

            train_eval_iterator = iter(self.train_dataloader)

            for _ in tqdm(range(eval_steps), desc="Eval (train)", leave=False):
                try:
                    x_eval, y_eval = next(train_eval_iterator)
                except StopIteration:
                    train_eval_iterator = iter(self.train_dataloader)
                    x_eval, y_eval = next(train_eval_iterator)

                x_eval = x_eval.to(device)
                y_eval = y_eval.to(device)

                logits = self.model(x_eval)

                eval_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y_eval.reshape(-1)
                )

                train_losses.append(eval_loss.item())

            eval_steps = len(self.val_dataset) // self.batch_size
            for _ in tqdm(range(eval_steps), desc="Eval (val)", leave=False):
                try:
                    x_val, y_val = next(val_iterator)
                except StopIteration:
                    val_iterator = iter(self.val_loader)
                    x_val, y_val = next(val_iterator)

                x_val = x_val.to(device)
                y_val = y_val.to(device)

                logits = self.model(x_val)

                val_loss = F.cross_entropy(
                    logits.reshape(-1, logits.size(-1)),
                    y_val.reshape(-1)
                )

                val_losses.append(val_loss.item())

        avg_train_loss = sum(train_losses) / len(train_losses)
        avg_val_loss = sum(val_losses) / len(val_losses)
        return avg_train_loss, avg_val_loss
    
        

