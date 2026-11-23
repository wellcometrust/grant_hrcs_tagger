import copy
import os

import click
import pandas as pd
import torch
from torch.utils.data import DataLoader
import torch.nn as nn
from sklearn.metrics import f1_score
from transformers import AutoTokenizer
from tqdm import tqdm
import wandb

import utils
from model import get_model
from dataset import HRCSDataset
import tracking


class EarlyStopping:
    def __init__(self, patience=5, delta=0):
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
            self.best_model_state = copy.deepcopy(model.state_dict())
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
            self.best_model_state = copy.deepcopy(model.state_dict())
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
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels = torch.stack(labels, dim=1).to(device=device, dtype=torch.float32)
            logits = model(**inputs).logits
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


def train(train_dataset, validation_dataset, model_path, config):
    """Finetune a model from the config for the UKHRA data.

    Args:
        train_dataset (HRCSDataset): Training dataset.
        model_path (str): Path to save model.
        config (dict): Configuration dictionary.

    Returns:
        dict: Test loss and F1 scores.
    """
    device = utils.init_device()
    tracking.log_to_wandb({"device": device}, config["training_settings"]["report_to"])

    tracking.log_to_wandb(
        {"num_labels": len(train_dataset.label)},
        config["training_settings"]["report_to"]
    )

    training_settings = config["training_settings"]
    model = get_model(training_settings["model"], len(train_dataset.label))
    model.to(device)

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=training_settings["per_device_train_batch_size"],
    )

    validation_loader = DataLoader(
        validation_dataset,
        shuffle=False,
        batch_size=training_settings["per_device_train_batch_size"],
    )

    loss_fn = nn.BCEWithLogitsLoss()

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=training_settings["learning_rate"],
        weight_decay=training_settings["weight_decay"],
    )

    early_stopping = EarlyStopping(patience=5, delta=0)

    for epoch in range(training_settings["num_train_epochs"]):
        model.train()
        total_loss = 0.0

        for inputs, labels in tqdm(train_loader, desc=f'Epoch: {epoch}'):
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels = torch.stack(labels, dim=1).to(device=device, dtype=torch.float32)

            optimizer.zero_grad(set_to_none=True)

            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(**inputs).logits
                loss = loss_fn(logits, labels)
                loss.backward()
                optimizer.step()

            total_loss += loss.item() * labels.size(0)

        epoch_loss = total_loss / len(train_dataset)
        tracking.log_to_wandb(
            {"epoch": epoch + 1, "train_loss": epoch_loss},
            training_settings["report_to"],
        )

        val_metrics = validation(model, validation_loader, device, loss_fn)

        early_stopping(val_metrics['validation_loss'], model)
        if early_stopping.early_stop:
            break

    early_stopping.load_best_model(model)

    model.save_pretrained(model_path)


@click.command()
@click.argument('config-path')
@click.argument('train-path')
@click.argument('validation-path')
@click.argument('model-dir')
def run_training(config_path, train_path, validation_path, model_dir):
    config = utils.load_yaml_config(config_path)
    timestamp = pd.Timestamp.now().strftime("%Y%m%d%H%M%S")

    model_name = config["training_settings"]["model"]
    model_path = f"{model_dir}/{model_name}_{timestamp}"
    os.makedirs(model_path)

    tokenizer = AutoTokenizer.from_pretrained(config["training_settings"]["model"])

    train_dataset = HRCSDataset(train_path, tokenizer)
    validation_dataset = HRCSDataset(validation_path, tokenizer)

    wandb.init(
        project=config["wandb_settings"]["project_name"],
        config=config["training_settings"]
    )

    wandb.log({"model_path": model_path})

    train(
        train_dataset,
        validation_dataset,
        model_path=model_path,
        config=config
    )


if __name__ == "__main__":
    run_training()
