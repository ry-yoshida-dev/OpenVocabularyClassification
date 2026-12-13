from typing import ClassVar

from ...options import ClassifierBackend
from ..dual_encoder import DualEncoderClassifier


class SiglipFamilyClassifier(DualEncoderClassifier):
    """
    Base of SigLIP and SigLIP 2 classifiers.

    The vision tower has no class token; an attention pooling head (MAP) reduces the normalized patch tokens to the
    image embedding. ``ATTENTION`` uses that head as SigLIP was trained; ``PATCH_MEAN`` averages the patch tokens and
    sends the mean through the head with uniform attention weights (``UniformAttentionPooling``). Text is lowercased,
    as SigLIP 2 was trained and the SigLIP tokenizer does, padded to the full text length and encoded without an
    attention mask, as the text towers were trained. Logits are scaled cosine similarities plus a learned bias, and
    are turned into scores by a sigmoid per class. SigLIP was trained on captions, so short phrases often get low
    absolute probabilities even when they rank first; compare logits or ranks, or choose thresholds on real data.
    """

    BACKEND: ClassVar[ClassifierBackend] = ClassifierBackend.SIGLIP

    def _prepare_sentence(self, sentence: str) -> str:
        return sentence.lower()
