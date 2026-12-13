from typing import ClassVar

from ...options import ClassifierBackend
from ..dual_encoder import DualEncoderClassifier


class ClipClassifier(DualEncoderClassifier):
    """
    Classifier of CLIP-architecture models: OpenAI CLIP, OpenCLIP, MetaCLIP, DFN CLIP and MetaCLIP 2.

    Logits are cosine similarities scaled by the learned temperature, without bias, and are turned into scores by a
    softmax over the classes. Sentences are tokenized as written, with an attention mask over the padding.
    """

    BACKEND: ClassVar[ClassifierBackend] = ClassifierBackend.CLIP
