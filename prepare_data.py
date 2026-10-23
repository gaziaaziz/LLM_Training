import torch
from torch.utils.data import Dataset, DataLoader
import numpy as np

class PrepareData(Dataset):
    def __init__(self, block_size, split):
        super().__init__()
        self.block_size = block_size
        filenames = {
            "train" : "shakespeare_train.bin",
            "val" : "shakespeare_val.bin"
        }
        if split not in filenames:
            raise ValueError("split must be 'train' or 'val'")
        self.data = np.memmap(filenames[split], dtype = np.uint16, mode = "r")

    def __len__(self):
        if len(self.data) <= self.block_size:
            raise ValueError("Dataset must contain more tokens than block_size")
        return len(self.data) - self.block_size
    
    def __getitem__(self, index):
        x = torch.tensor(self.data[index : index + self.block_size].astype(np.int64), dtype= torch.long)
        y = torch.tensor(self.data[index + 1: index + self.block_size + 1].astype(np.int64), dtype= torch.long)
        return x, y
    
def prepare_dataloaders():
    block_size = 128
    batch_size = 32

    train_dataset = PrepareData(block_size, "train")
    val_dataset = PrepareData(block_size, "val")

    train_dataloader = DataLoader(train_dataset, batch_size= batch_size, shuffle= True, drop_last= True)
    val_loader = DataLoader(val_dataset, batch_size= batch_size, shuffle= False, drop_last= True)
    return train_dataloader, val_loader