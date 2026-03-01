from model import MiniGPT
import torch
from torch import nn
from torch.utils.data import DataLoader
from dataset import CharDataset

def main():
    num_epochs = 100

    dataset = CharDataset("input.txt", context_length=16)
    loader = DataLoader(
        dataset,
        batch_size=32,
        shuffle=True
    )

    model = MiniGPT(
        vocab_size=dataset.vocab_size,
        embed_dim=32,
        context_length=16,
        num_layers=2
    )
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=3e-4
    )
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)

    criterion = nn.CrossEntropyLoss()

    model.train()
    for epoch in range(num_epochs):
        for xb, yb in loader:
            xb = xb.to(device)
            yb = yb.to(device)

            logits = model(xb)

            B,T,C = logits.shape
            logits = logits.view(B*T, C)
            yb = yb.view(B*T)

            loss = criterion(logits, yb)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            print(f"Epoch {epoch} | Loss: {loss.item():.4f}")    


if __name__ == "__main__":
    main()