from dataclasses import dataclass, field

import numpy as np
from array_type import Float64Array, Int64Array

from ..aggregation import AggregationMethod, AggregationTiming, PromptAggregation
from ..prompt import EntryLabel
from .activation import ScoreActivation
from .class_scores import ClassScores
from .logit_groups import LogitGroups


@dataclass(frozen=True, eq=False)
class LogitAggregation:
    """
    How the embedding logits of a prompt become class scores, prepared once per prompt.

    The ``SIMILARITY`` steps of the aggregation run in order, each reducing its groups of logits. What remains are
    the candidates of every class, one per class when both axes are merged. Only the labels of the embeddings are read,
    so logits stored with their labels can be scored again with other ``SIMILARITY`` steps; the ``EMBEDDING`` steps of
    ``aggregation`` are not read.

    Attributes
    ----------
    entry_labels : tuple[EntryLabel, ...]
        Label of every embedding, ordered by class.
    aggregation : PromptAggregation
        Aggregation whose ``SIMILARITY`` steps reduce the logits.
    reductions : tuple[tuple[LogitGroups, AggregationMethod], ...]
        Groups every ``SIMILARITY`` step reduces and how, in order.
    class_candidates : LogitGroups
        Candidates of every class.

    Raises
    ------
    ValueError
        If there is no embedding or the embeddings are not ordered by class.
    """

    entry_labels: tuple[EntryLabel, ...]
    aggregation: PromptAggregation
    reductions: tuple[tuple[LogitGroups, AggregationMethod], ...] = field(init=False)
    class_candidates: LogitGroups = field(init=False)

    def __post_init__(self) -> None:
        class_ids: list[int] = [label.class_id for label in self.entry_labels]
        if not class_ids or class_ids != sorted(class_ids):
            raise ValueError("entry_labels must hold at least one embedding, ordered by class.")
        labels: tuple[EntryLabel, ...] = self.entry_labels
        reductions: list[tuple[LogitGroups, AggregationMethod]] = []
        for step in self.aggregation.steps_at(AggregationTiming.SIMILARITY):
            group_ids, labels = EntryLabel.grouped(labels, step.unit)
            reductions.append((LogitGroups(np.array(group_ids, dtype=np.int64)), step.method))
        object.__setattr__(self, "reductions", tuple(reductions))
        candidate_class_ids: Int64Array = np.array([label.class_id for label in labels], dtype=np.int64)
        object.__setattr__(self, "class_candidates", LogitGroups(candidate_class_ids))

    def score(self, embedding_logits: Float64Array, score_activation: ScoreActivation) -> ClassScores:
        """
        Score the classes of one image.

        The activation turns the logits of every candidate into scores (a softmax shares the score among the candidates
        of every class), and each class takes its best candidate.

        Parameters
        ----------
        embedding_logits : Float64Array
            Logit of every embedding, shape (E,).
        score_activation : ScoreActivation
            Activation turning candidate logits into scores.

        Returns
        -------
        ClassScores
            Scores in class-id order.

        Raises
        ------
        ValueError
            If ``embedding_logits`` does not hold one finite logit per embedding.
        """
        expected_shape: tuple[int] = (len(self.entry_labels),)
        if embedding_logits.shape != expected_shape:
            raise ValueError(f"embedding_logits must have shape {expected_shape}. got {embedding_logits.shape}")
        if not bool(np.isfinite(embedding_logits).all()):
            raise ValueError("embedding_logits must be finite.")
        logits: Float64Array = embedding_logits
        # The embedding of the highest logit every candidate was reduced from, reported as the match of its class.
        entry_ids: Int64Array = np.arange(embedding_logits.size, dtype=np.int64)
        for groups, method in self.reductions:
            entry_ids = entry_ids[groups.argmax(logits)]
            logits = groups.combine(logits, method)
        best_candidates: Int64Array = self.class_candidates.argmax(logits)
        return ClassScores(
            scores=self.class_candidates.combine(score_activation.apply(logits), AggregationMethod.MAX),
            class_logits=logits[best_candidates],
            matched_entry_ids=entry_ids[best_candidates],
        )
