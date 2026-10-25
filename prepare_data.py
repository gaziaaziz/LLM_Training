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
    
