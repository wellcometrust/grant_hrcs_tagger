from pathlib import Path

import click
import polars as pl
import torch
from torch.utils.data import DataLoader
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from tqdm import tqdm

from dataset import HRCSDataset
from pooling import pool_embeddings
import utils


def extract_layer_embeddings(model, data_loader, device, layers):
    """Mean-pool the hidden states of each probe layer for every example.

    Args:
        model(transformers.PreTrainedModel): Sequence classification model.
            Only its encoder is run; the classification head is skipped.
        data_loader(DataLoader): Batches of ``(inputs, labels)``.
        device(torch.device | str): Device to run inference on.
        layers(list[int]): Indices into ``hidden_states`` to pool. Index 0 is
            the embedding layer, so -4..-1 are the last four encoder layers.

    Returns:
        tuple[np.ndarray, np.ndarray]: Embeddings of shape
            ``(n_examples, n_layers, hidden_size)`` and labels of shape
            ``(n_examples, n_labels)``.

    """
    encoder = model.base_model  # .bert for SciBERT; skips the classifier head
    device_type = torch.device(device).type

    all_embeddings = []

    with torch.inference_mode():
        for inputs, labels in tqdm(data_loader, desc="Embedding:"):
            inputs = {key: value.to(device) for key, value in inputs.items()}

            with torch.amp.autocast(device_type=device_type, dtype=torch.bfloat16):
                outputs = encoder(
                    **inputs, output_hidden_states=True, return_dict=True
                )

            embeddings = {'labels': labels.cpu().numpy()}
            for layer in layers:
                pooled = pool_embeddings(
                    outputs,
                    inputs["attention_mask"],
                    pooling="mean",
                    normalise=False,
                    layer=layer
                )
                embeddings[f"layer_{layer}"] = pooled.float().cpu().numpy()

            all_embeddings.append(pl.DataFrame(embeddings))

    df = pl.concat(all_embeddings)

    return df


@click.command()
@click.argument('model-path')
@click.argument('data-path')
@click.argument('config-path')
@click.argument('output-dir')
@click.option('--layers', default=12, show_default=True)
def embed_features(model_path, data_path, config_path, output_dir, layers):
    """Save per-layer mean-pooled embeddings for the train and validation sets."""
    config = utils.load_yaml_config(config_path)
    tokenizer = AutoTokenizer.from_pretrained(config["training_settings"]["model"])
    max_length = config["training_settings"]["max_length"]
    batch_size = config["training_settings"]["per_device_eval_batch_size"]
    layers = [i * -1 for i in range(0, int(layers) + 1)]

    device = utils.init_device()

    model = AutoModelForSequenceClassification.from_pretrained(
        model_path,
        use_safetensors=True,
        problem_type="multi_label_classification",
        attn_implementation="sdpa"
    )
    model.eval()
    model.to(device)

    dataset = HRCSDataset(data_path, tokenizer, max_length)

    data_loader = DataLoader(
        dataset,
        shuffle=False,
        batch_size=batch_size,
        collate_fn=dataset.collate_fn,
    )

    df = extract_layer_embeddings(model, data_loader, device, layers)
    output_path = Path(output_dir)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    df.write_parquet(output_path)


if __name__ == '__main__':
    embed_features()
