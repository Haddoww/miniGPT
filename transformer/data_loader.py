from torch.utils.data import DataLoader
from dataset import CharDataset

dataset = CharDataset("input.txt", context_length=16)
loader = DataLoader(
    dataset,
    batch_size=32,
    shuffle=True
)

x, y = next(iter(loader))