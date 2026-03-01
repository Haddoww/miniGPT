import torch
from torch.utils.data import Dataset

class CharDataset(Dataset):
    def __init__(self, file_path, context_length=256):
        with open(file_path, 'r', encoding='utf-8') as f:
            self.text = f.read()

        #creating vocabulary for model
        chars = sorted(list(set(self.text)))
        self.vocab_size = len(chars)

        #create mappings
        self.char_to_idx = {ch: i for i, ch in enumerate(chars)}
        self.idx_to_char = {i: i for i, ch in enumerate(chars)}
    
        #encode the dataset
        self.data = torch.tensor(
            [self.char_to_idx[ch] for ch in self.text],
            dtype=torch.long
        )
        self.context_length = context_length

    def __len__(self):
        #number of possible sequences
        return len(self.data) - self.context_length
    
    def __getitem__(self, idx):
        #encode sequence
        x = self.data[idx: idx + self.context_length]
        #teaches next token prediction
        y = self.data[idx + 1: idx + self.context_length + 1]
        return x, y
    
        # Text:     hello world
        # Tokens:   [7,4,11,11,14, ...]

        # Input:    [7,4,11,11]
        # Target:   [4,11,11,14]
