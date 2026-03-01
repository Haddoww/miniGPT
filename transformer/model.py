import torch
import torch.nn as nn
import torch.nn.functional as F
from transformer_block import TransformerBlock

class MiniGPT(nn.Module):

    # This function runs when you create the model
    # It initializes all layers and parameters
    def __init__(self, vocab_size, embed_dim, context_length, num_layers):
        super().__init__()

        self.token_embedding = nn.Embedding(
            num_embeddings=vocab_size, #size of vocab
            embedding_dim=embed_dim
        ) #What does this symbol mean
        #Each token needs its own embedding vector to convert tokens to numerical representations
        #Unique representation for every token in the vocab


        self.position_embedding = nn.Embedding(
            num_embeddings=context_length,
            embedding_dim=embed_dim
        ) #Where is this symbol located
        #This tells the difference between sentences with the same words in a different order
        #Allows to extract the meaning out of that
        #"The dog bit the man"
        #"The man bit the dog"


        self.blocks = nn.Sequential(
            *[TransformerBlock(embed_dim) for _ in range(num_layers)]
        )

        self.ln_final = nn.LayerNorm(embed_dim)


        self.lm_head = nn.Linear(embed_dim, vocab_size)
        #project from embedding to logits over the vocabulary

    def forward(self, idx):
        B,T = idx.shape
        token_embeds = self.token_embedding(idx)
        #convert token ids into embeddings
        

        positions = torch.arange(T, device=idx.device)
        #create list of numbers counting up to T

        position_embeds = self.position_embedding(positions)
        #convert positions into embeddings

        x = token_embeds + position_embeds
        #broadcasting for desired output shape
        
        x = self.blocks(x)
        x = self.ln_final(x)
        logits = self.lm_head(x)

        return logits
