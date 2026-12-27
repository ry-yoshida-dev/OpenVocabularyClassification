from dataclasses import dataclass, field

import numpy as np
from array_type import BoolArray, Float64Array, Int64Array

from ..aggregation import AggregationMethod


@dataclass(frozen=True, eq=False)
class LogitGroups:
    """
    Groups of a logit vector, prepared once and then combined into one logit each by a few vectorized NumPy calls.

    Attributes
    ----------
    group_ids : Int64Array
        Group of every logit, numbered from 0 without gaps, shape (K,) with K > 0.
    order : Int64Array
        Indices sorting the logits by group, keeping their order within a group, shape (K,).
    starts : Int64Array
        First index of every group in the sorted logits, shape (G,).
    lengths : Int64Array
        Number of logits of every group, shape (G,).
    """

    group_ids: Int64Array
    order: Int64Array = field(init=False)
    starts: Int64Array = field(init=False)
    lengths: Int64Array = field(init=False)

    def __post_init__(self) -> None:
        order: Int64Array = np.argsort(self.group_ids, kind="stable").astype(np.int64)
        sorted_ids: Int64Array = self.group_ids[order]
        is_start: BoolArray = np.concatenate(([True], sorted_ids[1:] != sorted_ids[:-1]))
        starts: Int64Array = np.flatnonzero(is_start).astype(np.int64)
        object.__setattr__(self, "order", order)
        object.__setattr__(self, "starts", starts)
        object.__setattr__(self, "lengths", np.diff(starts, append=self.group_ids.size))

    def combine(self, logits: Float64Array, method: AggregationMethod) -> Float64Array:
        """
        Combine the logits of every group into one.

        Parameters
        ----------
        logits : Float64Array
            Logits, shape (K,).
        method : AggregationMethod
            How the logits of a group become one.

        Returns
        -------
        Float64Array
            Combined logit of every group, shape (G,).
        """
        sorted_logits: Float64Array = logits[self.order]
        match method:
            case AggregationMethod.MAX:
                return np.maximum.reduceat(sorted_logits, self.starts)
            case AggregationMethod.MEAN:
                return np.add.reduceat(sorted_logits, self.starts) / self.lengths
            case AggregationMethod.MEDIAN:
                return self._medians(sorted_logits)
            case AggregationMethod.MIN:
                return np.minimum.reduceat(sorted_logits, self.starts)
            case AggregationMethod.LOGSUMEXP:
                return np.logaddexp.reduceat(sorted_logits, self.starts)

    def argmax(self, logits: Float64Array) -> Int64Array:
        """
        Index of the highest logit of every group.

        Parameters
        ----------
        logits : Float64Array
            Logits, shape (K,).

        Returns
        -------
        Int64Array
            Index into ``logits`` of the highest logit of every group, the first one on ties, shape (G,).
        """
        sorted_logits: Float64Array = logits[self.order]
        maxima: Float64Array = np.repeat(np.maximum.reduceat(sorted_logits, self.starts), self.lengths)
        positions: Int64Array = np.where(
            sorted_logits == maxima, np.arange(sorted_logits.size, dtype=np.int64), sorted_logits.size
        )
        return self.order[np.minimum.reduceat(positions, self.starts)]

    def _medians(self, sorted_logits: Float64Array) -> Float64Array:
        medians: Float64Array = np.empty(self.lengths.size, dtype=np.float64)
        for length in np.unique(self.lengths):
            groups: Int64Array = np.flatnonzero(self.lengths == length)
            member_indices: Int64Array = self.starts[groups, np.newaxis] + np.arange(length, dtype=np.int64)
            medians[groups] = np.median(sorted_logits[member_indices], axis=1)
        return medians
