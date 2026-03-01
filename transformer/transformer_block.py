import torch
import torch.nn as nn
import math
from attention import SelfAttention

class TransformerBlock(nn.Module):

    #a transformer is just attention connected to a mlp with normalizations in between for compressing and decompressing vectors
    def __init__(self, embed_dim):
        super().__init__()
        self.attention = SelfAttention(embed_dim=embed_dim)
        
        self.ln1 = nn.LayerNorm(embed_dim)
        self.ln2 = nn.LayerNorm(embed_dim)

        self.mlp = nn.Sequential(
            nn.Linear(embed_dim, 4*embed_dim),
            nn.GELU(), #guassian error linear unit, smoother than relu for gradient propogation
            nn.Linear(4*embed_dim, embed_dim)
        )

    def forward(self, x): 
        
        x_norm = self.ln1(x)
        attn_out = self.attention(x_norm)
        x = x + attn_out

        x_norm = self.ln2(x)
        mlp_out = self.mlp(x_norm)
        x = x + mlp_out

        return x
