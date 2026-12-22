from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array, Int64Array

from ..options import AggregationMethod
from .logit_segments import LogitSegments


@dataclass(frozen=True, eq=False)
class LogitReduction:
    """
    One aggregation step on logits: the logits of every group become one, prepared once per prompt.

    The logits are sorted by group, so every group is a consecutive segment reduced by a vectorized NumPy call.

    Attributes
    ----------
    group_ids : Int64Array
        Group of every input logit, numbered from 0 without gaps, shape (K,).
    method : AggregationMethod
        How the logits of a group become one.
    order : Int64Array
        Input indices sorted by group, stable, shape (K,).
    segments : LogitSegments
        Groups as segments of the sorted logits.

    Raises
    ------
    ValueError
        If ``group_ids`` is empty or skips a group number.
    """

    group_ids: Int64Array
    method: AggregationMethod
    order: Int64Array = field(init=False)
    segments: LogitSegments = field(init=False)

    def __post_init__(self) -> None:
        if self.group_ids.size == 0 or np.unique(self.group_ids).tolist() != list(range(int(self.group_ids.max()) + 1)):
            raise ValueError(f"group_ids must number groups from 0 without gaps. got {self.group_ids.tolist()}")
        order: Int64Array = np.argsort(self.group_ids, kind="stable").astype(np.int64)
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "segments", LogitSegments.of(self.group_ids[order]))

    def apply(self, logits: Float64Array, best_entry_ids: Int64Array) -> tuple[Float64Array, Int64Array]:
        """
        Reduce the logits of every group and keep the entry of its highest logit.

        Parameters
        ----------
        logits : Float64Array
            Input logits, shape (K,).
        best_entry_ids : Int64Array
            Highest embedding behind every input logit, shape (K,).

        Returns
        -------
        tuple[Float64Array, Int64Array]
            Logit of every group and the highest embedding behind it, shape (G,) each.
        """
        sorted_logits: Float64Array = logits[self.order]
        reduced_logits: Float64Array = self.segments.combine(sorted_logits, self.method)
        return reduced_logits, best_entry_ids[self.order][self.segments.argmax(sorted_logits)]
