import json
from pathlib import Path

import click
import numpy as np
from sklearn.metrics import f1_score
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import AutoTokenizer, AutoModelForSequenceClassification

from dataset import HRCSDataset
import utils


def get_val_probabilities(model, val_loader):
    device = utils.init_device()
    model = model.to(device)
    model.eval()
    sigmoids = []
    ys = []

    with torch.no_grad():
        for X, y in tqdm(val_loader, desc="Inference"):
            inputs = {key: value.to(device) for key, value in X.items()}
            y = y.to(device)
            outputs = model(**inputs).logits
            probs = torch.sigmoid(outputs)
            sigmoids.append(probs.cpu().numpy())
            ys.append(y.cpu().numpy())

    probs = np.vstack(sigmoids)

    collapse = (probs >= 0.5).sum(axis=1) > 5
    probs[collapse] = 0.0
    probs[collapse, 7] = 1.0

    return probs, np.vstack(ys)


def thresholds_grid_search(probs, targets, step=0.01):
    num_classes = targets.shape[1]
    best_thresholds = np.full(num_classes, 0.5)
    candidates = np.arange(0.05, 0.96, step)

    for c in tqdm(range(num_classes), desc="Threshold Search"):
        best_score = None
        for threshold in candidates:
            preds = (probs[:, c] >= threshold).astype(int)
            score = f1_score(targets[:, c], preds, zero_division=0)
            if best_score is None or score > best_score:
                best_score = score
                best_thresholds[c] = threshold

    return best_thresholds


@click.command()
@click.argument('model-dir')
@click.argument('val-path')
@click.option('--step', default=0.01, help='Step size for threshold grid search')
def tune_thresholds(model_dir, val_path, step=0.01):
    config = utils.load_yaml_config('config/train_config.yaml')
    max_length = config["training_settings"]["max_length"]

    tokenizer = AutoTokenizer.from_pretrained(config["training_settings"]["model"])

    validation_dataset = HRCSDataset(val_path, tokenizer, max_length)

    model = AutoModelForSequenceClassification.from_pretrained(
        model_dir,
        use_safetensors=True,
        num_labels=len(validation_dataset.label),
        problem_type="multi_label_classification",
        attn_implementation="sdpa"
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        batch_size=config["training_settings"]["per_device_train_batch_size"],
        collate_fn=validation_dataset.collate_fn
    )

    probs, targets = get_val_probabilities(model, validation_loader)
    best_thresholds = thresholds_grid_search(probs, targets, step=step)

    print("Best thresholds:", best_thresholds)

    Path(model_dir, "best_thresholds.json").write_text(
        json.dumps({"best_thresholds": best_thresholds.tolist()}, indent=2)
    )

    return best_thresholds


if __name__ == "__main__":
    tune_thresholds()
