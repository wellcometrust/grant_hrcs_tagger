from functools import wraps

import torch
import torch.nn.functional as F


HIGH_PRECISION_FLOAT_TYPES = (
    torch.float32,
    torch.float64,
    torch.complex64,
    torch.complex128
)


def precision_autoscaler(func):
    """Decorator automatically upcasts low-precision tensors for numerical stability.

    Upcasts the first argument to float32 if it's in a low-precision PyTorch dtype.
    Executes the decorated function, and casts the result back to original precision.

    Args:
        func: The function to decorate. First argument should be a torch.Tensor.

    Returns:
        Wrapped function that automatically handles precision upcasting.

    """
    @wraps(func)
    def autoscale(*args, **kwargs):
        original_precision = args[0].dtype

        if original_precision not in HIGH_PRECISION_FLOAT_TYPES:
            args = (args[0].float(),) + args[1:]

        return func(*args, **kwargs).to(original_precision)

    return autoscale


@precision_autoscaler
def _mean_pooling(token_embeddings, attention_mask):
    """Perform mean pooling on token embedding sequences to create sentence embeddings.

    Computes the average of all token embeddings in a sequence, weighted by the
    attention mask to exclude padding tokens.

    Args:
        token_embeddings(torch.Tensor): Token-level embeddings from a transformer model.
        attention_mask(torch.Tensor): Binary mask indicating valid (non-padding) tokens.

    Returns:
        torch.Tensor: Mean-pooled sentence embeddings.

    """
    input_mask_expanded = (
        attention_mask.unsqueeze(-1)
        .expand(token_embeddings.size())
        .to(token_embeddings.dtype)  # Preserve quantized precision.
    )

    pooled_embeddings = torch.sum(
        token_embeddings * input_mask_expanded, 1
    ) / torch.clamp(input_mask_expanded.sum(1), min=1e-9)

    return pooled_embeddings


@precision_autoscaler
def l2_normalise(embeddings):
    """Normalize embeddings using L2 normalization.

    Applies L2 (Euclidean) normalization to embeddings along the feature dimension.

    Args:
        embeddings(torch.Tensor): Embedding vectors of shape
            (batch_size, embedding_dim).

    Returns:
        torch.Tensor: L2-normalized embeddings in the original precision.

    """
    embeddings = F.normalize(embeddings, p=2, dim=1)

    return embeddings


@precision_autoscaler
def _max_pooling(token_embeddings, attention_mask):
    """Perform max pooling on token embedding sequences to create sentence embeddings.

    Takes the element-wise maximum over all token embeddings in a sequence,
    excluding padding tokens via the attention mask.

    Args:
        token_embeddings(torch.Tensor): Token-level embeddings from a transformer model.
        attention_mask(torch.Tensor): Binary mask indicating valid (non-padding) tokens.

    Returns:
        torch.Tensor: Max-pooled sentence embeddings.

    """
    padding_mask = (attention_mask == 0).unsqueeze(-1).expand(token_embeddings.size())

    masked_embeddings = token_embeddings.masked_fill(
        padding_mask, torch.finfo(token_embeddings.dtype).min
    )

    return torch.max(masked_embeddings, dim=1).values


def pool_embeddings(x, attention_mask, pooling='mean', normalise=True, layer=None):
    """Pool token embeddings into sentence embeddings using the specified strategy.

    Converts token-level representations from transformer models into single
    sentence-level embeddings. Supports cls, mean and max pooling strategies.

    Pooling Strategies:
    - 'mean': Average all token embeddings, weighted by attention mask. Produces robust
            representations by considering all tokens.

    - 'cls': Use only the [CLS] token embedding (first token). Common in BERT-style
            models where [CLS] is trained to represent the entire sequence.

    - 'max': Element-wise maximum over non-padding token embeddings. Captures the
            most salient features across the sequence.

    Args:
        x(transformers.modeling_outputs.BaseModelOutput): Model output.
        attention_mask(torch.Tensor): Binary attention mask.
        pooling(str): Pooling strategy. Either 'mean', 'cls' or 'max'. Defaults to 'mean'.
        normalise(bool): Whether to L2 Normalise pooled embeddings.
        layer(int, optional): Specific layer to pool from. Defaults to None.

    Returns:
        torch.Tensor: Sentence-level embeddings.

    """
    if layer is None:
        token_embeddings = x.last_hidden_state
    else:
        token_embeddings = x.hidden_states[layer]

    if pooling == 'mean':
        embeddings = _mean_pooling(token_embeddings, attention_mask)
    elif pooling == 'cls':
        embeddings = token_embeddings[:, 0, :]  # Get hidden CLS token
    elif pooling == 'max':
        embeddings = _max_pooling(token_embeddings, attention_mask)
    else:
        raise ValueError(f'Pooling must be either "mean", "cls" or "max" not {pooling}')

    if normalise:
        embeddings = l2_normalise(embeddings)

    return embeddings
