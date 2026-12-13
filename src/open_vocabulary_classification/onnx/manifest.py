from dataclasses import dataclass
from pathlib import Path
from typing import ClassVar

from inference_engine import ExportManifestFile, RuntimeKind

from ..options import ClassifierBackend, ImagePooling


@dataclass(frozen=True, kw_only=True)
class OnnxExportManifest:
    """
    What an export directory holds besides its graphs and processor, saved as ``MANIFEST_FILE``.

    The graphs bake in the pooling and return unnormalized embeddings; the logit scale and bias and the text length
    are not part of a graph, so they are recorded here with the architecture that creates the classifier, and with
    where the graphs are: files of the directory for ONNX Runtime, or models of a Triton server whose repository was
    written to ``TRITON_REPOSITORY_DIRECTORY``.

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
    IMAGE_ENCODER_FILE: ClassVar[str] = "image_encoder.onnx"
    TEXT_ENCODER_FILE: ClassVar[str] = "text_encoder.onnx"
    TRITON_REPOSITORY_DIRECTORY: ClassVar[str] = ExportManifestFile.TRITON_REPOSITORY_DIRECTORY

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
        ExportManifestFile.require_graphs(
            self.runtime, {"image_encoder": self.image_encoder, "text_encoder": self.text_encoder}
        )

    @classmethod
    def read(cls, directory: Path) -> "OnnxExportManifest":
        """
        Read the manifest of an export directory.

        Manifests written before ``runtime``, ``image_encoder`` and ``text_encoder`` were recorded describe ONNX
        Runtime exports with the default file names.

        Parameters
        ----------
        directory : Path
            Export directory.

        Returns
        -------
        OnnxExportManifest
            Recorded manifest.

        Raises
        ------
        FileNotFoundError
            If the directory has no manifest.
        KeyError
            If a value is missing.
        TypeError
            If a value has the wrong type.
        ValueError
            If an enum value is unknown or a value is invalid.
        """
        document: ExportManifestFile = ExportManifestFile.read(directory, cls.MANIFEST_FILE, "classifier")
        return cls(
            backend=document.enum("backend", ClassifierBackend),
            model_type=document.string("model_type"),
            image_pooling=document.enum("image_pooling", ImagePooling),
            logit_scale=document.number("logit_scale"),
            logit_bias=document.number("logit_bias"),
            text_token_limit=document.integer("text_token_limit"),
            source_weights_path=document.string("source_weights_path"),
            runtime=document.enum("runtime", RuntimeKind) if document.has("runtime") else RuntimeKind.ONNX,
            image_encoder=document.string("image_encoder") if document.has("image_encoder") else cls.IMAGE_ENCODER_FILE,
            text_encoder=document.string("text_encoder") if document.has("text_encoder") else cls.TEXT_ENCODER_FILE,
        )

    def write(self, directory: Path) -> None:
        """
        Save the manifest into an export directory.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        """
        ExportManifestFile.write(directory, self.MANIFEST_FILE, self)
