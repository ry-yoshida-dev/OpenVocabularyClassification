from dataclasses import dataclass

from array_type import Float64Array

from ..prompt import EmbeddingLayout
from .logit_aggregator import LogitAggregator


@dataclass(frozen=True, eq=False)
class PreparedPrompt:
    """
    Embeddings and logit aggregator of a prompt, prepared once and reused for every image a classifier scores.

    Attributes
    ----------
    layout : EmbeddingLayout
        Embeddings of the prompt.
    aggregator : LogitAggregator
        Combines the logits of the layout per class.
    embeddings : Float64Array
        Read-only L2-normalized embeddings in embedding-id order, shape (E, D).
    """

    layout: EmbeddingLayout
    aggregator: LogitAggregator
    embeddings: Float64Array
