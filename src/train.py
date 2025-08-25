import torch
from torch import nn, optim
from torch.utils.data import DataLoader
from sklearn.metrics import classification_report
from data.hdfs_dataset import HDFSDataset, collate_fn
from models.lstm import LSTMClassifier
import yaml
from tqdm import tqdm

def train():
    # Load config
    with open("src/config.yaml") as f:
        config = yaml.safe_load(f)

    # Dataset
    train_ds = HDFSDataset(split='train')
    test_ds = HDFSDataset(split='test')
    train_loader = DataLoader(train_ds, batch_size=config['batch_size'],
                              collate_fn=collate_fn, shuffle=True)
    test_loader = DataLoader(test_ds, batch_size=config['batch_size'],
                             collate_fn=collate_fn)

    model = LSTMClassifier(input_dim=train_ds.vocab_size,
                           hidden_dim=config['hidden_dim'],
                           num_classes=2)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config['lr'])

    # Training loop
    for epoch in range(config['epochs']):
        model.train()
        total_loss = 0
        # ✅ dùng tqdm để hiển thị progress theo batch
        for X, y in tqdm(train_loader, desc=f"Epoch {epoch+1}/{config['epochs']}"):
            optimizer.zero_grad()
            y_pred = model(X)
            loss = criterion(y_pred, y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item()

        avg_loss = total_loss / len(train_loader)
        print(f"Epoch {epoch+1}, Loss={avg_loss:.4f}")

    # Evaluation
    model.eval()
    all_preds, all_labels = [], []
    with torch.no_grad():
        for X, y in tqdm(test_loader, desc="Evaluating"):
            y_pred = model(X)
            preds = y_pred.argmax(dim=1).cpu().numpy()
            all_preds.extend(preds)
            all_labels.extend(y.cpu().numpy())
    print(classification_report(all_labels, all_preds, digits=4))


if __name__ == "__main__":
    if torch.backends.mps.is_available():
        train()
    else:
        print("MPS is not available")
