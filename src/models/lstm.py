import torch
from torch import nn

class LSTMClassifier(nn.Module):
    def __init__(self, input_dim, hidden_dim, num_classes=2, num_layers=1):
        super().__init__()
        self.embedding = nn.Embedding(input_dim, hidden_dim)
        self.lstm = nn.LSTM(hidden_dim, hidden_dim, num_layers, batch_first=True)
        self.fc = nn.Linear(hidden_dim, num_classes)

    def forward(self, x):
        # x: [batch, seq_len]
        emb = self.embedding(x)
        out, (hn, cn) = self.lstm(emb)
        logits = self.fc(hn[-1])
        return logits
