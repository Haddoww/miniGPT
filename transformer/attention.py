import torch
import torch.nn as nn
import math

class SelfAttention(nn.Module):

    def __init__(self, embed_dim):
        super().__init__()

        # TODO:
        # Create linear layer for queries
        # Input: embed_dim
        # Output: embed_dim
        #
        # Name: self.query
        self.query = nn.Linear(embed_dim,embed_dim)



        # TODO:
        # Create linear layer for keys
        # Input: embed_dim
        # Output: embed_dim
        #
        # Name: self.key
        self.key = nn.Linear(embed_dim,embed_dim)



        # TODO:
        # Create linear layer for values
        # Input: embed_dim
        # Output: embed_dim
        #
        # Name: self.value
        self.value = nn.Linear(embed_dim,embed_dim)



    def forward(self, x):
        #THE ROW IS THE CURRNET TOKENA DN THE COL IS THE TOKEN BEING ATTENDED TO
        #We have to block future attention, so scores[0,3] is invalid, but scores[3,0] is valid



        # x shape: (B, T, embed_dim)
        B,T,C = x.shape

        Q = self.query(x)
        K = self.key(x)
        V = self.value(x)

        key_transpose = torch.transpose(K, -1, -2)
        scores = torch.matmul(Q,key_transpose)
        scores = scores/math.sqrt(x.shape[-1])

        # print("scores before mask")
        # print(scores[0])

        mask = torch.triu(torch.ones(T, T, device=x.device), diagonal=1).bool()
        #triu sets all elements except for the top triangle to zeros, then convert to True and False
        #the upper triangle is where the future tokens live
        
        # print("mask")
        # print(mask)

        scores = scores.masked_fill(mask, float('-inf'))
        #turn all the True values to -inf and the False ones to the score value
        
        # print("scores after mask")
        # print(scores[0])

        attn = torch.softmax(scores, dim=-1)
        #get relative percentage, setting -inf to 
        out = torch.matmul(attn, V)
        #weighted sum of past values

        return out
class MultiHeadAttention(nn.Module):

    def __init__(self, embed_dim, num_heads):
        super().__init__()

        # 1. Store num_heads and calculate head_dim (embed_dim / num_heads)
        #    make sure embed_dim is divisible by num_heads
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads

        # 2. Create a list of SelfAttention heads using nn.ModuleList
        #    each head should use head_dim, not embed_dim
        self.heads = nn.ModuleList([SelfAttention(self.head_dim) for _ in range(num_heads)])

        # 3. Create a linear projection layer that maps from
        #    embed_dim back to embed_dim (combines all head outputs)
        self.proj = nn.Linear(embed_dim, embed_dim)

    def forward(self, x):

        # 4. Run each head in self.heads on x and collect outputs
        #    each output will be shape (B, T, head_dim)

        x_splits = torch.split(x, self.head_dim, dim=-1)
        #split x into chunks before passing them in because x is of size embed_dim and thats too big for the heads
        #the last dimension is the embedding dimension size, so by splitting we break it up evenly

        #shape: (2, 16, 32)
        # 2 sequences, 16 tokens each, 32 dimensional embedding per token


        #x_splits[0] — shape (2, 16, 8)  # dimensions 0-7
        #x_splits[1] — shape (2, 16, 8)  # dimensions 8-15
        #x_splits[2] — shape (2, 16, 8)  # dimensions 16-23
        #x_splits[3] — shape (2, 16, 8)  # dimensions 24-31


        head_outputs = [self.heads[i](x_splits[i]) for i in range(self.num_heads)]

        # 5. Concatenate all head outputs along the last dimension
        #    result should be shape (B, T, embed_dim)
        out = torch.cat(head_outputs, dim=-1)
        #stitch all the splits back together

        # 6. Pass through the projection layer
        return self.proj(out)
