import numpy as np
import pandas as pd
import torch


class HRCSDataset(torch.utils.data.Dataset):
    """A custom Dataset class for handling encodings and labels for training and
    evaluation.
    """

    def __init__(self, data_path, tokenizer):
        df = pd.read_parquet(data_path)
        self.label = list(df)[:-1]
        self.class_counts = np.sum(df[df.columns[:-1]].to_numpy(), axis=0)

        self.encodings = tokenizer(df["text"].tolist(), truncation=True, padding=True)
        self.y = [r for r in df[df.columns[:-1]].to_numpy()]

    def __getitem__(self, idx):
        X = {key: torch.tensor(val[idx]) for key, val in self.encodings.items()}
        y = self.y[idx].astype(np.float32).tolist()
        return X, y

    def __len__(self):
        return len(self.y)
