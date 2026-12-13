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

from dataset import HRCSDataset
import loss_functions
from model import get_model
import tracking
import utils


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


def get_output_layer(model, n_labels):
    """Return the final nn.Linear producing the classification logits.

    Works across HF heads (BERT/DistilBERT/ModernBERT `classifier`,
    RoBERTa `classifier.out_proj`) by taking the last Linear layer whose
    output size matches the number of labels.
    """
    output_layers = [
        module for module in model.modules()
        if isinstance(module, nn.Linear) and module.out_features == n_labels
    ]

    if not output_layers:
        raise ValueError(f"No nn.Linear with out_features={n_labels} found.")

    return output_layers[-1]


def init_output_bias(layer, pos, neg, pos_weight=None, weight_scale=0.01):
    """Initialise an output layer's bias to the class prior log-odds.

    The constant logit minimising BCEWithLogitsLoss(pos_weight=w) is
    log(w * pos / neg), so initial predictions match the (weighted) label
    base rates rather than all starting at 0.5.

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


def validation(model, eval_data, device, loss_fn):
    model.eval()
    test_loss = 0.0
    all_labels = []
    all_predictions = []

    with torch.inference_mode():
        for inputs, labels in tqdm(eval_data, desc="Eval:"):
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels = labels.to(device)
            logits = model(**inputs).logits

            test_loss += loss_fn(logits, labels).item() * labels.size(0)
            all_labels.append(labels.cpu())
            all_predictions.append((logits >= 0).cpu())

    labels = torch.cat(all_labels).numpy()
    predictions = torch.cat(all_predictions).numpy()

    collapse = predictions.sum(axis=1) > 5
    predictions[collapse] = 0
    predictions[collapse, 7] = 1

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

    model = get_model(
        training_settings["model"],
        len(train_dataset.label),
        training_settings["hidden_dropout_prob"],
        training_settings["attention_probs_dropout_prob"],
        training_settings["classifier_dropout_prob"]
    )

    model.to(device)

    train_loader = DataLoader(
        train_dataset,
        shuffle=True,
        batch_size=training_settings["per_device_train_batch_size"],
        collate_fn=train_dataset.collate_fn
    )

    if not training_settings.get('final_run'):
        validation_loader = DataLoader(
            validation_dataset,
            shuffle=False,
            batch_size=training_settings["per_device_train_batch_size"],
            collate_fn=train_dataset.collate_fn
        )

    pos = train_dataset.y.sum(0)
    neg = len(train_dataset) - pos

    if training_settings.get('pos_weighting'):
        pos_weight = (neg / pos.clamp(min=1)).sqrt().clamp(max=50).to(device)
    else:
        pos_weight = None

    if training_settings.get('loss_function') == "bce_logits_loss":
        loss_fn = nn.BCEWithLogitsLoss(pos_weight=pos_weight)
    elif training_settings.get('loss_function') == "sigmoid_focal_loss":
        loss_fn = loss_functions.SigmoidFocalLoss()
    else:
        raise ValueError(
            f"Unsupported loss function: {training_settings.get('loss_function')}"
        )

    if training_settings.get('prior_bias_init'):
        output_layer = get_output_layer(model, len(train_dataset.label))
        init_output_bias(output_layer, pos, neg, pos_weight)

    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1]

    optimizer = torch.optim.AdamW(
        [
            {"params": decay, "weight_decay": training_settings["weight_decay"]},
            {"params": no_decay, "weight_decay": 0.0},
        ],
        lr=training_settings["learning_rate"],
    )

    early_stopping = EarlyStopping(patience=5, delta=0)

    for epoch in range(training_settings["num_train_epochs"]):
        model.train()
        total_loss = 0.0

        for inputs, labels in tqdm(train_loader, desc=f'Epoch: {epoch}'):
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels = labels.to(device)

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

        if training_settings.get('final_run') is False:
            val_metrics = validation(model, validation_loader, device, loss_fn)

            early_stopping(val_metrics['validation_loss'], model)
            if early_stopping.early_stop:
                break

    if training_settings.get('final_run') is False:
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

    max_length = config["training_settings"]["max_length"]

    if config["training_settings"].get('final_run') is True:
        train_dataset = HRCSDataset(
            [train_path, validation_path],
            tokenizer,
            max_length
        )
        validation_dataset = None
    else:
        train_dataset = HRCSDataset(train_path, tokenizer, max_length)
        validation_dataset = HRCSDataset(validation_path, tokenizer, max_length)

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
