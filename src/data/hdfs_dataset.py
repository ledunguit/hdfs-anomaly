import torch
from torch.utils.data import Dataset
import pandas as pd
from collections import defaultdict
import os

class HDFSDataset(Dataset):
    def __init__(self, root_dir=".dataset/hdfs", split="train", seq_len=20):
        """
        HDFS log dataset loader.
        - root_dir: thư mục chứa HDFS_2k.log_structured.csv
        - split: 'train' hoặc 'test'
        - seq_len: độ dài sequence (pad hoặc cắt)
        """
        structured_file = os.path.join(root_dir, "HDFS.log_structured.csv")
        if not os.path.exists(structured_file):
            raise FileNotFoundError(f"Không tìm thấy file {structured_file}, hãy chạy parse_hdfs.py trước")

        # Load structured log
        df = pd.read_csv(structured_file)
        if "BlockId" not in df.columns:
            raise KeyError("File structured thiếu cột 'BlockId'. Hãy chạy src/utils/parser-log.py để sinh lại.")

        # Load labels
        label_file = os.path.join(root_dir, "anomaly_label.csv")
        if not os.path.exists(label_file):
            raise FileNotFoundError(f"Không tìm thấy file {label_file}")
        labels_df = pd.read_csv(label_file)
        labels_df["Label"] = labels_df["Label"].map({"Normal": 0, "Anomaly": 1})

        # Merge labels vào log theo BlockId
        df = df.merge(labels_df, on="BlockId", how="inner")

        # Chia theo yêu cầu: train chỉ Normal, test gồm cả hai
        if split == "train":
            df = df[df["Label"] == 0]
        else:
            df = df

        # Gom log theo BlockId (sau khi đã lọc theo split)
        block_dict = defaultdict(list)
        block_label = {}
        for _, row in df.iterrows():
            block_dict[row["BlockId"]].append(row["EventId"])
            block_label[row["BlockId"]] = row["Label"]

        # Map EventId -> index
        event_ids = sorted(df["EventId"].unique())
        self.event2idx = {e: i+1 for i, e in enumerate(event_ids)}  # +1 để chừa index=0 cho PAD
        self.vocab_size = len(self.event2idx) + 1  # thêm PAD token

        # Tạo dataset: mỗi block = 1 sequence
        self.data = []
        for block, events in block_dict.items():
            seq = [self.event2idx[e] for e in events]
            # padding/cut để bằng seq_len
            if len(seq) < seq_len:
                seq = seq + [0] * (seq_len - len(seq))
            else:
                seq = seq[:seq_len]

            label = int(block_label.get(block, 0))
            self.data.append((seq, label))

        # Không chia 80/20 nữa; chia theo nhãn như trên

    def __len__(self):
        return len(self.data)

    def __getitem__(self, idx):
        seq, label = self.data[idx]
        return torch.tensor(seq, dtype=torch.long), torch.tensor(label, dtype=torch.long)

def collate_fn(batch):
    X, y = zip(*batch)
    return torch.stack(X), torch.tensor(y)
