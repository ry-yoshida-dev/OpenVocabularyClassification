from dataclasses import dataclass
from typing import ClassVar

from inference_engine import GraphRuntime
from transformers import ProcessorMixin


@dataclass(frozen=True, eq=False)
class DualEncoderTowers:
    """
    Image and text towers of a dual encoder, ready to run, with the values the classifier reads from the model.

    Each tower is a ``GraphRuntime`` returning ``EMBEDDING_OUTPUT``, the unnormalized embedding in the joint space,
    shape (B, D), so the classifier is the same whether PyTorch or ONNX Runtime runs the towers.

    Attributes
    ----------
    processor : ProcessorMixin
        Processor of the checkpoint, with an ``image_processor`` and a ``tokenizer``.
    image_encoder : GraphRuntime
        Image tower and pooling, taking the arrays of the image processor named as its inputs.
    text_encoder : GraphRuntime
        Text tower, taking the arrays of the tokenizer named as its inputs.
    logit_scale : float
        Factor turning cosine similarities into logits.
    logit_bias : float
        Offset added to the scaled similarities, ``0.0`` for a model without one.
    text_token_limit : int
        Number of tokens the text tower reads, padding included.

    Raises
    ------
    ValueError
        If a tower does not return ``EMBEDDING_OUTPUT``, ``logit_scale`` is not positive or ``text_token_limit`` is not
        positive.
    """

    EMBEDDING_OUTPUT: ClassVar[str] = "embeddings"

    processor: ProcessorMixin
    image_encoder: GraphRuntime
    text_encoder: GraphRuntime
    logit_scale: float
    logit_bias: float
    text_token_limit: int

    def __post_init__(self) -> None:
        for name, encoder in (("image_encoder", self.image_encoder), ("text_encoder", self.text_encoder)):
            if self.EMBEDDING_OUTPUT not in encoder.output_names:
                raise ValueError(f"{name} must return {self.EMBEDDING_OUTPUT!r}. got {list(encoder.output_names)}")
        if self.logit_scale <= 0.0:
            raise ValueError(f"logit_scale must be positive. got {self.logit_scale}")
        if self.text_token_limit <= 0:
            raise ValueError(f"text_token_limit must be positive. got {self.text_token_limit}")
