from dataclasses import dataclass

from ..prompt import PromptQuery, TextQuery, VisualQuery
from .record import ClassificationRecord


@dataclass(frozen=True)
class Classification:
    """
    Score of one prompt class for one image.

    Attributes
    ----------
    class_id : int
        Index into the classes of the originating prompt.
    class_name : str
        Class name corresponding to ``class_id``.
    score : float
        Score in ``[0, 1]``: a share of the prompt classes for CLIP, an independent probability for SigLIP.
    logit : float
        Logit aggregated from the embeddings of the class, comparable across prompts of the same classifier.
    matched_query : PromptQuery | None
        Query of the matched embedding, e.g. ``TextQuery("puppy")`` for class ``"dog"``; ``None`` when the prompts
        were aggregated into one embedding before it was compared with the image.
    matched_template : str | None
        Template of the matched embedding, e.g. ``"a photo of a {}."``; ``None`` when the templates were aggregated into
        one embedding before it was compared with the image, or the matched query is visual.
    """

    class_id: int
    class_name: str
    score: float
    logit: float
    matched_query: PromptQuery | None
    matched_template: str | None

    def to_record(self) -> ClassificationRecord:
        """
        Convert to plain values, e.g. to write JSON lines.

        Returns
        -------
        ClassificationRecord
            Flat, JSON-serializable copy; reference images are summarized by their count.
        """
        query: PromptQuery | None = self.matched_query
        return ClassificationRecord(
            class_id=self.class_id,
            class_name=self.class_name,
            score=self.score,
            logit=self.logit,
            matched_query_text=query.text if isinstance(query, TextQuery) else None,
            matched_query_reference_count=len(query.references) if isinstance(query, VisualQuery) else None,
            matched_template=self.matched_template,
        )
