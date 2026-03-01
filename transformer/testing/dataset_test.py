from dataset import CharDataset

dataset = CharDataset("input.txt", context_length=16)

print("Vocab size:", dataset.vocab_size)
print("Dataset size:", len(dataset))

x, y = dataset[1]

print("Input:", x)
print("Target:", y)