import numpy as np
import pandas as pd
import polars as pl
import torch
from transformers import DataCollatorWithPadding


class HRCSDataset(torch.utils.data.Dataset):
    """A custom Dataset class for handling encodings and labels for training and
    evaluation.

    Texts are tokenized without padding; use ``collate_fn`` with the DataLoader
    so each batch is padded only to its own longest sequence.
    """

    def __init__(self, data_paths, tokenizer, max_length):
        if isinstance(data_paths, str):
            df = pd.read_parquet(data_paths)
        else:
            df = pd.concat(
                [pd.read_parquet(path) for path in data_paths],
                ignore_index=True
            )

        self.label = list(df)[:-1]
        self.class_counts = np.sum(df[df.columns[:-1]].to_numpy(), axis=0)

        self.encodings = tokenizer(
            df["text"].tolist(), truncation=True, max_length=max_length
        )
        self.y = torch.tensor(df[df.columns[:-1]].to_numpy(), dtype=torch.float32)
        self.collate_fn = HRCSCollator(tokenizer)

    def __getitem__(self, idx):
        X = {key: val[idx] for key, val in self.encodings.items()}
        return X, self.y[idx]

    def __len__(self):
        return len(self.y)


class HRCSCollator:
    """Pads each batch to its longest sequence and stacks the labels."""

    def __init__(self, tokenizer):
        self.pad = DataCollatorWithPadding(tokenizer, return_tensors="pt")

    def __call__(self, batch):
        inputs, labels = zip(*batch)
        return self.pad(list(inputs)), torch.stack(labels)


class EmbeddingDataset(torch.utils.data.Dataset):
    """A custom Dataset class for handling encodings and labels for training and
    evaluation.

    Texts are tokenized without padding; use ``collate_fn`` with the DataLoader
    so each batch is padded only to its own longest sequence.
    """

    def __init__(self, embedding_path, layers):
        df = pl.read_parquet(embedding_path)

        X = df.with_columns(
            pl.concat_arr([df[f"layer_{layer}"] for layer in layers])
            .alias('X')
        )

        self.X = torch.tensor(X.get_column('X').to_list(), dtype=torch.float32)
        self.dimensions = len(self.X[0])

        label = df.get_column('labels').to_list()
        df = df.drop('labels')

        self.n_classes = len(label[0])
        self.y = torch.tensor(label, dtype=torch.float32)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]

    def __len__(self):
        return len(self.y)
