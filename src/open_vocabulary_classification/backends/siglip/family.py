from typing import ClassVar

from ...options import ClassifierBackend
from ..dual_encoder import DualEncoderClassifier


class SiglipFamilyClassifier(DualEncoderClassifier):
    """
    Base of SigLIP and SigLIP 2 classifiers.

    Logits are scaled cosine similarities plus a learned bias, and are turned into scores by a sigmoid per class. SigLIP
    was trained on captions, so short phrases often get low absolute probabilities even when they rank first; compare
    logits or ranks, or choose thresholds on real data.
    """

    BACKEND: ClassVar[ClassifierBackend] = ClassifierBackend.SIGLIP
