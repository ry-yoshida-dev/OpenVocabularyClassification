from dataclasses import dataclass

from array_type import Float64Array, Int64Array


@dataclass(frozen=True, eq=False)
class CandidateLogits:
    """
    Logits of the candidates left by the aggregation steps for one image, ordered by class.

    Attributes
    ----------
    logits : Float64Array
        Logit of every candidate, shape (K,).
    best_entry_ids : Int64Array
        Embedding of the highest logit every candidate was reduced from, indexing the entries of the layout, shape (K,).
    """

    logits: Float64Array
    best_entry_ids: Int64Array
