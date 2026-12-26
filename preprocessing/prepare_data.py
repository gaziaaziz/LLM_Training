import torch
from torch.utils.data import Dataset
import numpy as np

EOT = 50256   

class PrepareData(Dataset):
    def __init__(self, block_size, path, aligned=False):
        super().__init__()
        self.block_size = block_size
        self.data = np.fromfile(path, dtype=np.uint16)

        if len(self.data) <= self.block_size:
            raise ValueError("Dataset must contain more tokens than block_size")

        if aligned:
            starts = np.where(self.data == EOT)[0] + 1
            starts = np.concatenate([[0], starts])
            starts = starts[starts + self.block_size + 1 <= len(self.data)]
            self.starts = starts.astype(np.int64)
        else:
            self.starts = None

    def __len__(self):
        if self.starts is not None:
            return len(self.starts)
        return len(self.data) - self.block_size

    def __getitem__(self, index):
        start = self.starts[index] if self.starts is not None else index
        x = torch.tensor(self.data[start : start + self.block_size].astype(np.int64), dtype=torch.long)
        y = torch.tensor(self.data[start + 1 : start + self.block_size + 1].astype(np.int64), dtype=torch.long)
        return x, y