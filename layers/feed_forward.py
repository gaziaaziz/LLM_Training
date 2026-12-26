from torch import nn
import torch.nn.functional as F
from modelConfig import ModelConfig


class FeedForward(nn.Module):
    def __init__(self, config: ModelConfig):
        super().__init__()
        self.model_dim = config.model_dim
        self.fc1 = nn.Linear(config.model_dim, config.hidden_dim, bias=False)
        self.fc2 = nn.Linear(config.model_dim, config.hidden_dim, bias=False)
        self.fc3 = nn.Linear(config.hidden_dim, config.model_dim, bias=False)
    def forward(self, x):
        gate = F.silu(self.fc1(x))
        up = self.fc2(x)
        down = self.fc3(gate * up)

        return down
