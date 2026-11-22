from transformers import (
    AutoModelForSequenceClassification,
    DistilBertForSequenceClassification,
    ModernBertForSequenceClassification,
)


def get_model(model_name, n_labels):
    """
    Loads a pre-trained model for sequence classification.

    Args:
        model_name (str): The name of the model to load.
        labels (dict): A dictionary mapping label IDs to label names.

    Returns:
        transformers.PreTrainedModel: The loaded model.
    """
    model_class = AutoModelForSequenceClassification

    if "modernbert" in model_name.lower():
        model_class = ModernBertForSequenceClassification
    elif "distilbert" in model_name.lower():
        model_class = DistilBertForSequenceClassification

    model = model_class.from_pretrained(
        model_name,
        num_labels=n_labels,
        problem_type="multi_label_classification",
        attn_implementation="sdpa"
    )

    if "modernbert" in model_name.lower():
        model.config.reference_compile = False

    print(f"Model initialized using {model_class.__name__}")

    return model
