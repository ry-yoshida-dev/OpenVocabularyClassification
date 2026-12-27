from dataclasses import dataclass

from array_type import Float64Array

from ..prompt import EmbeddingLayout
from .logit_aggregation import LogitAggregation


@dataclass(frozen=True, eq=False)
class PreparedPrompt:
    """
    Embeddings and logit aggregation of a prompt, prepared once and reused for every image a classifier scores.

    Attributes
    ----------
    layout : EmbeddingLayout
        Embeddings of the prompt.
    aggregation : LogitAggregation
        How the logits of the layout are combined per class.
    embeddings : Float64Array
        Read-only L2-normalized embeddings in embedding-id order, shape (E, D).
    """

    layout: EmbeddingLayout
    aggregation: LogitAggregation
    embeddings: Float64Array
