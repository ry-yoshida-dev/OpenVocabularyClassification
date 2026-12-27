"""
Open-vocabulary image classification with CLIP and SigLIP models behind one interface.
"""

from .aggregation import (
    AggregationMethod,
    AggregationStep,
    AggregationTiming,
    AggregationUnit,
    PromptAggregation,
)
from .classifier import OpenVocabularyClassifier
from .classifier_loader import ClassifierLoader
from .image_tiling import ImageTiling
from .letterbox import Letterbox
from .presets import CLASSIFIER_PRESETS
from .prompt import (
    EmbeddingLayout,
    EntryLabel,
    Prompt,
    PromptQuery,
    TextQuery,
    TextTemplates,
    VisualQuery,
    VisualReference,
)
from .results import Classification, ClassificationRecord, ClassificationResult
from .scoring import ClassScores, LogitAggregation, ScoreActivation
from .settings import ClassifierSettings

__all__ = [
    "CLASSIFIER_PRESETS",
    "AggregationMethod",
    "AggregationStep",
    "AggregationTiming",
    "AggregationUnit",
    "ClassScores",
    "Classification",
    "ClassificationRecord",
    "ClassificationResult",
    "ClassifierLoader",
    "ClassifierSettings",
    "EmbeddingLayout",
    "EntryLabel",
    "ImageTiling",
    "Letterbox",
    "LogitAggregation",
    "OpenVocabularyClassifier",
    "Prompt",
    "PromptAggregation",
    "PromptQuery",
    "ScoreActivation",
    "TextQuery",
    "TextTemplates",
    "VisualQuery",
    "VisualReference",
]
