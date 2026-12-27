from dataclasses import dataclass

from array_type import Float64Array, Int64Array


@dataclass(frozen=True, eq=False)
class ClassScores:
    """
    Score, logit and matched embedding of every class of one image, as ``LogitAggregation.score`` computes them.

    The arrays are made read-only.

    Attributes
    ----------
    scores : Float64Array
        Score of every class in ``[0, 1]``, shape (C,).
    class_logits : Float64Array
        Logit of the best candidate of every class, shape (C,).
    matched_entry_ids : Int64Array
        Embedding of the highest logit the best candidate of every class was reduced from, shape (C,).
    """

    scores: Float64Array
    class_logits: Float64Array
    matched_entry_ids: Int64Array

    def __post_init__(self) -> None:
        for array in (self.scores, self.class_logits, self.matched_entry_ids):
            array.setflags(write=False)
