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