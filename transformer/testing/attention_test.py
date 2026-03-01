import torch
from attention import SelfAttention
from transformer_block import TransformerBlock
from model import MiniGPT

# embed_dim = 8
# attention = SelfAttention(embed_dim)
# B = 2   # batch size
# T = 4   # sequence length
# C = embed_dim

# x = torch.randn(B, T, C)

# out = attention(x)

# # print(out.shape)

# x = torch.zeros(1, 4, embed_dim)

# # Make future token very large
# x[0, 3] = 1000

# out = attention(x)

# # print(out)

#transformer test
block = TransformerBlock(embed_dim=16)

x = torch.randn(2, 5, 16)

out = block(x)

print(out.shape)


