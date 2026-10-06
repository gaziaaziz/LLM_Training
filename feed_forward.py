import torch
from torch import nn as nn
import torch.nn.functional as F

class FeedForward(nn.Module):
    def __init__(self, model_dim, hidden_dim):
        super().__init__()
        self.model_dim = model_dim
        self.fc1 = nn.Linear(in_features= self.model_dim, out_features= hidden_dim)
        self.fc2 = nn.Linear(in_features= self.model_dim, out_features= hidden_dim)
        self.fc3 = nn.Linear(in_features= hidden_dim, out_features= self.model_dim)

    
    def forward(self, x):
        gate = F.silu(self.fc1(x))
        up = self.fc2(x)
        down = self.fc3(gate * up)

        return down