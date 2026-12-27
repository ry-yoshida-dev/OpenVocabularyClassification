from collections.abc import Mapping
from dataclasses import dataclass
from typing import ClassVar

from inference_engine import ExportManifest, RuntimeKind

from ..options import ClassifierBackend, ImagePooling


@dataclass(frozen=True, kw_only=True)
class OnnxExportManifest(ExportManifest):
    """
    What an export directory holds besides its graphs and processor, saved as ``MANIFEST_FILE``.

    The graphs bake in the pooling and return unnormalized embeddings; the logit scale and bias and the text length
    are not part of a graph, so they are recorded here with the architecture that creates the classifier, and with
    where the graphs are: files of the directory for ONNX Runtime, or models of a Triton server whose repository was
    written to ``TRITON_REPOSITORY_DIRECTORY``. Manifests written before ``runtime``, ``image_encoder`` and
    ``text_encoder`` were recorded describe ONNX Runtime exports with the default file names.

    Attributes
    ----------
    backend : ClassifierBackend
        Family of the exported checkpoint.
    model_type : str
        Checkpoint ``model_type``, the architecture within the family.
    image_pooling : ImagePooling
        Pooling baked into the image graph.
    logit_scale : float
        Factor turning cosine similarities into logits.
    logit_bias : float
        Offset added to the scaled similarities.
    text_token_limit : int
        Number of tokens the text graph reads, padding included.
    source_weights_path : str
        Checkpoint the graphs were exported from, for reference.
    runtime : RuntimeKind
        ``ONNX`` when the graphs are files of the directory, ``TRITON`` when they are served by Triton.
    image_encoder : str
        Image graph: its file name in the directory, or its Triton model name.
    text_encoder : str
        Text graph: its file name in the directory, or its Triton model name.

    Raises
    ------
    ValueError
        If ``logit_scale`` or ``text_token_limit`` is not positive, ``runtime`` is ``PYTORCH``, or a graph name is
        blank.
    """

    MANIFEST_FILE: ClassVar[str] = "classifier_onnx.json"
    EXPORT_KIND: ClassVar[str] = "classifier"
    IMAGE_ENCODER_FILE: ClassVar[str] = "image_encoder.onnx"
    TEXT_ENCODER_FILE: ClassVar[str] = "text_encoder.onnx"

    backend: ClassifierBackend
    model_type: str
    image_pooling: ImagePooling
    logit_scale: float
    logit_bias: float
    text_token_limit: int
    source_weights_path: str
    runtime: RuntimeKind = RuntimeKind.ONNX
    image_encoder: str = IMAGE_ENCODER_FILE
    text_encoder: str = TEXT_ENCODER_FILE

    def __post_init__(self) -> None:
        if self.logit_scale <= 0.0:
            raise ValueError(f"logit_scale must be positive. got {self.logit_scale}")
        if self.text_token_limit <= 0:
            raise ValueError(f"text_token_limit must be positive. got {self.text_token_limit}")
        super().__post_init__()

    def recorded_graphs(self) -> Mapping[str, str]:
        """
        Name of every graph of the export.

        Returns
        -------
        Mapping[str, str]
            File names or Triton model names, by the role of the graph.
        """
        return {"image_encoder": self.image_encoder, "text_encoder": self.text_encoder}
