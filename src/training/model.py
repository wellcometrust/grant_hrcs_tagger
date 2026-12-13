import torch
from torch import nn

from transformers import (
    AutoModelForSequenceClassification,
    DistilBertForSequenceClassification,
    ModernBertForSequenceClassification,
)


def get_dropout_kwargs(model_name, hidden, attention, classifier):
    name = model_name.lower()
    if "modernbert" in name:
        return {
            "mlp_dropout": hidden,
            "embedding_dropout": hidden,
            "attention_dropout": attention,
            "classifier_dropout": classifier
        }
    if "distilbert" in name:
        return {
            "dropout": hidden,
            "attention_dropout": attention,
            "seq_classif_dropout": classifier
        }
    # BERT-family (BERT, SciBERT, BioBERT, PubMedBERT, RoBERTa, ...)
    return {
            "hidden_dropout_prob": hidden,
            "attention_probs_dropout_prob": attention,
            "classifier_dropout": classifier
        }


def get_model(
        model_name,
        n_labels,
        hidden_dropout,
        attention_probs_dropout,
        classifier_dropout
):
    """
    Loads a pre-trained model for sequence classification.

    Args:
        model_name (str): The name of the model to load.
        labels (dict): A dictionary mapping label IDs to label names.
        hidden_dropout (float): The hidden dropout probability.
        attention_probs_dropout (float): The attention probabilities dropout
            probability.
        classifier_dropout (float): The classifier dropout probability.

    Returns:
        transformers.PreTrainedModel: The loaded model.
    """
    model_class = AutoModelForSequenceClassification

    if "modernbert" in model_name.lower():
        model_class = ModernBertForSequenceClassification
    elif "distilbert" in model_name.lower():
        model_class = DistilBertForSequenceClassification

    dropout_kwargs = get_dropout_kwargs(
        model_name,
        hidden_dropout,
        attention_probs_dropout,
        classifier_dropout
    )

    model = model_class.from_pretrained(
        model_name,
        num_labels=n_labels,
        problem_type="multi_label_classification",
        attn_implementation="sdpa",
        **dropout_kwargs
    )

    if "modernbert" in model_name.lower():
        model.config.reference_compile = False

    print(f"Model initialized using {model_class.__name__}")

    return model


class ClassifierHead(nn.Module):
    def __init__(self, n_layers, hidden_size, output_size, bottleneck=256, p=0.1):
        super().__init__()
        self.n_layers, self.hidden_size = n_layers, hidden_size
        self.norm = nn.LayerNorm(hidden_size)
        self.layer_weights = nn.Parameter(torch.zeros(n_layers))

        self.mlp = nn.Sequential(
            nn.Dropout(p), nn.Linear(hidden_size, bottleneck), nn.GELU(),
            nn.Dropout(p), nn.Linear(bottleneck, 128), nn.GELU(),
            nn.Dropout(p), nn.Linear(128, 64), nn.GELU(),
            nn.Dropout(p), nn.Linear(64, output_size),
        )

    def forward(self, X):
        X = self.norm(X.view(-1, self.n_layers, self.hidden_size))
        w = self.layer_weights.softmax(0)
        return self.mlp((w[None, :, None] * X).sum(1))
