import torch
from torch import nn
from decoder import Decoder

class Model(nn.Module):
    def __init__(self, vocab_size, model_dim, num_layers, hidden_dim, q_heads, kv_heads):
        super().__init__()
        self.embedding_layer = nn.Embedding(vocab_size, model_dim)
        self.decoder_stack = nn.ModuleList()
        for _ in range(num_layers):
            self.decoder_stack.append(Decoder(model_dim, hidden_dim, q_heads, kv_heads))
        self.final_rms = nn.RMSNorm(hidden_dim)
        self.final_layer = nn.Linear(hidden_dim, vocab_size)
    

    def forward(self, x):
        x = self.embedding_layer(x)
        
        for layer in self.decoder_stack:
            x = layer(x)
        
        x = self.final_rms(x)

        x = self.final_layer(x)

        return nn.functional.softmax(x)



        
