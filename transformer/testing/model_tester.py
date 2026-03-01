from model import MiniGPT
import torch

#model_shape test
model = MiniGPT(vocab_size=100,
    embed_dim=32,
    context_length=16,
    num_layers=2
)

x = torch.randint(0, 100, (4, 10))

logits = model(x)

print(logits.shape)