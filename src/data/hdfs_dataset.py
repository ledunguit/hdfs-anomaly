import torch
from torch.utils.data import Dataset
import random

class HDFSDataset(Dataset):
    def __init__(self, split='train', vocab_size=50, seq_len=20, size=1000):
        # TODO: replace with real HDFS log parsing
        self.split = split
        self.vocab_size = vocab_size
        self.size = size
        self.seq_len = seq_len
        random.seed(0 if split=='train' else 1)
        self.data = []
        for _ in range(size):
            seq = [random.randint(0, vocab_size-1) for _ in range(seq_len)]
            label = random.randint(0,1)
            self.data.append((seq, label))
        self.vocab_size = vocab_size

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        return torch.tensor(self.data[idx][0]), torch.tensor(self.data[idx][1])

def collate_fn(batch):
    X, y = zip(*batch)
    return torch.stack(X), torch.tensor(y)
