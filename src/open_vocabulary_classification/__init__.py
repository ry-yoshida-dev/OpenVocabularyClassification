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
from .classifier_loader import load_classifier
from .image_tiler import ImageTiler
from .preset_loader import CLASSIFIER_PRESETS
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
from .scoring import ClassScores, LogitAggregator, ScoreActivation
from .settings import ClassifierSettings
from .square_padder import SquarePadder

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
    "ClassifierSettings",
    "EmbeddingLayout",
    "EntryLabel",
    "ImageTiler",
    "LogitAggregator",
    "OpenVocabularyClassifier",
    "Prompt",
    "PromptAggregation",
    "PromptQuery",
    "ScoreActivation",
    "SquarePadder",
    "TextQuery",
    "TextTemplates",
    "VisualQuery",
    "VisualReference",
    "load_classifier",
]
