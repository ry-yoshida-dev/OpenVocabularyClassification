from dataclasses import dataclass

from .method import AggregationMethod
from .timing import AggregationTiming
from .unit import AggregationUnit


@dataclass(frozen=True)
class AggregationStep:
    """
    One aggregation of the embeddings of every class: which embeddings are merged, where and how.

    Attributes
    ----------
    unit : AggregationUnit
        Which embeddings of a class are merged.
    timing : AggregationTiming
        Whether the embeddings or their logits are merged.
    method : AggregationMethod
        How the merged values become one; ``MEAN`` for ``EMBEDDING``.

    Raises
    ------
    ValueError
        If embeddings are to be aggregated by another method than ``MEAN``.
    """

    unit: AggregationUnit
    timing: AggregationTiming
    method: AggregationMethod

    def __post_init__(self) -> None:
        if self.timing is AggregationTiming.EMBEDDING and self.method is not AggregationMethod.MEAN:
            raise ValueError(f"embeddings are aggregated by {AggregationMethod.MEAN} only. got {self.method}")
