import os

import click
import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from sklearn.metrics import f1_score
from tqdm import tqdm
import wandb

from dataset import EmbeddingDataset
from model import ClassifierHead
import tracking
import utils


def init_output_bias(layer, pos, neg, pos_weight=None, weight_scale=0.01):
    """Initialise an output layer's bias to the class prior log-odds.

    The constant logit minimising BCEWithLogitsLoss(pos_weight=w) is
    log(w * pos / neg), so the initial predictions match the (weighted)
    label base rates rather than starting at 0.5.

    Args:
        layer (nn.Linear): Final linear layer producing the logits.
        pos (torch.Tensor): Positive count per label.
        neg (torch.Tensor): Negative count per label.
        pos_weight (torch.Tensor, optional): pos_weight passed to the loss.
        weight_scale (float): Factor to shrink the layer's weights by so the
            initial logits are dominated by the bias.
    """
    device = layer.bias.device
    prior = pos.float().clamp(min=1) / neg.float().clamp(min=1)
    bias = torch.log(prior.to(device))

    if pos_weight is not None:
        bias = bias + torch.log(pos_weight.to(device))

    with torch.no_grad():
        layer.bias.copy_(bias)
        layer.weight.mul_(weight_scale)


class EarlyStopping:
    def __init__(self, patience=3, delta=1e-4):
        self.patience = patience
        self.delta = delta
        self.best_score = None
        self.early_stop = False
        self.counter = 0
        self.best_model_state = None

    def __call__(self, val_loss, model):
        score = -val_loss

        if self.best_score is None:
            self.best_score = score

            self.best_model_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

        elif not torch.isfinite(torch.as_tensor(val_loss)):
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        elif score < self.best_score + self.delta:
            self.counter += 1
            if self.counter >= self.patience:
                self.early_stop = True
        else:
            self.best_score = score

            self.best_model_state = {
                k: v.detach().cpu().clone() for k, v in model.state_dict().items()
            }

            self.counter = 0

    def load_best_model(self, model):
        model.load_state_dict(self.best_model_state)


def validation(model, eval_data, device, loss_fn):
    model.eval()
    test_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.inference_mode():
        for inputs, labels in tqdm(eval_data, desc="Eval:"):
            labels = labels.to(device)
            inputs = inputs.to(device)
            logits = model(inputs)

            test_loss += loss_fn(logits, labels).item() * labels.size(0)
            all_labels.append(labels.cpu())
            all_predictions.append((logits >= 0).cpu())

    labels = torch.cat(all_labels).numpy()
    predictions = torch.cat(all_predictions).numpy()

    val_metrics = {
        "validation_loss": test_loss / len(eval_data.dataset),
        "validation_f1_micro": f1_score(
            labels,
            predictions,
            average="micro",
            zero_division=0
        ),
        "validation_f1_macro": f1_score(
            labels,
            predictions,
            average="macro",
            zero_division=0
        ),
    }

    tracking.log_to_wandb(val_metrics, 'wandb')

    return val_metrics


def train(train_dataset, validation_dataset, model_path):
    """Finetune a model from the config for the UKHRA data.

    Args:
        train_dataset (HRCSDataset): Training dataset.
        model_path (str): Path to save model.
        config (dict): Configuration dictionary.

    Returns:
        dict: Test loss and F1 scores.
    """
    device = utils.init_device()
    tracking.log_to_wandb({"device": device}, 'wandb')

    model = ClassifierHead(
        n_layers=13,
        hidden_size=768,
        output_size=train_dataset.n_classes,
        bottleneck=256
    )

    model.to(device)

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=128
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        batch_size=128
    )

    pos = train_dataset.y.sum(0)
    neg = len(train_dataset) - pos
    pos_weight = (neg / pos.clamp(min=1)).sqrt().clamp(max=50).to(device)

    # pos_weight = None

    loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)

    init_output_bias(model.mlp[-1], pos, neg, pos_weight)

    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]

    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": 0.01},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=0.001,
    )

    early_stopping = EarlyStopping(patience=5, delta=0)

    for epoch in range(50):
        model.train()
        total_loss = 0.0

        for inputs, labels in tqdm(train_loader, desc=f'Epoch: {epoch}'):
            labels = labels.to(device)
            inputs = inputs.to(device)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(inputs)
                loss = loss_fn(logits, labels)

            loss.backward()
            optimizer.step()

            total_loss += loss.item() * labels.size(0)

        epoch_loss = total_loss / len(train_dataset)
        tracking.log_to_wandb({"epoch": epoch + 1, "train_loss": epoch_loss}, 'wandb')

        val_metrics = validation(model, validation_loader, device, loss_fn)
        early_stopping(val_metrics['validation_loss'], model)
        if early_stopping.early_stop:
            break

    early_stopping.load_best_model(model)
    torch.save(model.state_dict(), f"{model_path}/model.pt")


@click.command()
@click.argument('train-path')
@click.argument('validation-path')
@click.argument('model-dir')
def run_training(train_path, validation_path, model_dir):
    timestamp = pd.Timestamp.now().strftime("%Y%m%d%H%M%S")

    model_path = f"{model_dir}/head/head_{timestamp}"
    os.makedirs(model_path)

    layers = [i * -1 for i in range(0, int(12) + 1)]
    train_dataset = EmbeddingDataset(train_path, layers)
    validation_dataset = EmbeddingDataset(validation_path, layers)

    wandb.init(project='hrcs_hc_tagger_custom_head')
    wandb.log({"model_path": model_path})

    train(train_dataset, validation_dataset, model_path=model_path)


if __name__ == "__main__":
    run_training()
