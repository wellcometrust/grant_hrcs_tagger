import json
from pathlib import Path

import click
import pandas as pd
from sklearn.metrics import f1_score, classification_report
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm
import wandb

from dataset import HRCSDataset
import utils


@click.command()
@click.argument('model-path')
@click.argument('test-path')
@click.argument('config-path')
@click.argument('wandb-run-id')
def model_evaluation(model_path, test_path, config_path, wandb_run_id):
    # run = wandb.init(project='grant_hrcs_tagger', id=wandb_run_id, resume='must')
    config = utils.load_yaml_config(config_path)
    tokenizer = AutoTokenizer.from_pretrained(config["training_settings"]["model"])
    test_dataset = HRCSDataset(
        test_path, tokenizer, config["training_settings"]["max_length"]
    )

    test_loader = DataLoader(
        test_dataset,
        shuffle=False,
        batch_size=config['training_settings']["per_device_eval_batch_size"],
        collate_fn=test_dataset.collate_fn,
    )

    device = utils.init_device()

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        use_safetensors=True,
        num_labels=len(test_dataset.label),
        problem_type="multi_label_classification",
        attn_implementation="sdpa"
    )

    model.eval()
    model.to(device)

    threshold_path = Path(model_path, "best_thresholds.json")
    threshold_json = json.loads(threshold_path.read_text())
    thresholds = [float(t) for t in threshold_json["best_thresholds"]]
    thresholds = torch.tensor(thresholds, dtype=torch.float32, device=device)

    test_loss = 0.0
    all_labels = []
    all_predictions = []
    loss_fn = torch.nn.BCEWithLogitsLoss()

    with torch.inference_mode():
        for inputs, labels in tqdm(test_loader, desc="Eval:"):
            inputs = {key: value.to(device) for key, value in inputs.items()}
            labels = labels.to(device)
            with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                logits = model(**inputs).logits
            test_loss += loss_fn(logits, labels).item() * labels.size(0)
            all_labels.append(labels.cpu())
            all_predictions.append((torch.sigmoid(logits) >= thresholds).cpu())

    labels = torch.cat(all_labels).numpy()
    predictions = torch.cat(all_predictions).numpy()

    collapse = predictions.sum(axis=1) > 5
    predictions[collapse] = 0
    predictions[collapse, 7] = 1

    f1_micro = f1_score(labels, predictions, average="micro", zero_division=0)
    f1_macro = f1_score(labels, predictions, average="macro", zero_division=0)

    test_metrics = {
        "test_loss": test_loss / len(test_dataset),
        "test_f1_micro": f1_micro,
        "test_f1_macro": f1_macro,
    }

    # run.log(test_metrics)

    class_report = classification_report(
        labels,
        predictions,
        target_names=test_dataset.label,
        output_dict=True
    )

    class_report = pd.DataFrame(class_report).transpose().reset_index()
    class_report.rename(columns={"index": "class"}, inplace=True)

    # run.log({"Evaluation Report": wandb.Table(dataframe=class_report)})

    print(class_report)


if __name__ == '__main__':
    model_evaluation()
