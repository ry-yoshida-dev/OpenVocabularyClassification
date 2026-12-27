from .candidate_logits import CandidateLogits
from .class_scores import ClassScores
from .classification import Classification
from .logit_aggregation import LogitAggregation
from .logit_reduction import LogitReduction
from .logit_segments import LogitSegments
from .per_image import ClassificationResult
from .record import ClassificationRecord

__all__ = [
    "CandidateLogits",
    "ClassScores",
    "Classification",
    "ClassificationRecord",
    "ClassificationResult",
    "LogitAggregation",
    "LogitReduction",
    "LogitSegments",
]
