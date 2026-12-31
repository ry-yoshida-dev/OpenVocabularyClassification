from enum import StrEnum

import numpy as np
from array_type import Float64Array
from image_encoding import EncoderBackend


class ScoreActivation(StrEnum):
    """
    How the logits of a classifier turn into class scores in ``[0, 1]``, fixed by the loss its model was trained with.

    Attributes
    ----------
    SOFTMAX : str
        Softmax over the classes of the prompt (CLIP contrastive loss): scores sum to 1, so a score is relative to the
        other classes and the image is assumed to show exactly one of them.
    SIGMOID : str
        Sigmoid of every class on its own (SigLIP pairwise loss): scores are independent probabilities, so any number
        of classes, or none, may score high. SigLIP was trained on captions, so short phrases often get low scores even
        when they rank first; compare logits or ranks, or choose thresholds on real data.
    """

    SOFTMAX = "softmax"
    SIGMOID = "sigmoid"

    @classmethod
    def from_backend(cls, backend: EncoderBackend) -> "ScoreActivation":
        """
        Find the activation matching the training loss of a model series.

        Parameters
        ----------
        backend : EncoderBackend
            Model series embedding images and texts into one space.

        Returns
        -------
        ScoreActivation
            ``SOFTMAX`` for CLIP, ``SIGMOID`` for SigLIP.

        Raises
        ------
        ValueError
            If the model series does not embed texts.
        """
        match backend:
            case EncoderBackend.CLIP:
                return cls.SOFTMAX
            case EncoderBackend.SIGLIP:
                return cls.SIGMOID
            case _:
                raise ValueError(f"classifying needs a model that embeds texts too, clip or siglip. got {backend}")

    def apply(self, logits: Float64Array) -> Float64Array:
        """
        Turn class logits into scores.

        Parameters
        ----------
        logits : Float64Array
            Logit of every class, classes on the last axis.

        Returns
        -------
        Float64Array
            Scores in ``[0, 1]``, same shape as ``logits``.
        """
        match self:
            case ScoreActivation.SOFTMAX:
                shifted: Float64Array = np.exp(logits - logits.max(axis=-1, keepdims=True))
                return shifted / shifted.sum(axis=-1, keepdims=True)
            case ScoreActivation.SIGMOID:
                return np.exp(-np.logaddexp(0.0, -logits))
