import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar, cast

from inference_engine import RuntimeKind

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
    TRITON_REPOSITORY_DIRECTORY: ClassVar[str] = "model_repository"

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
        if self.runtime is RuntimeKind.PYTORCH:
            raise ValueError(f"an export holds graphs for ONNX Runtime or Triton. got {self.runtime}")
        if not self.image_encoder.strip() or not self.text_encoder.strip():
            raise ValueError("image_encoder and text_encoder must not be blank.")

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
        TypeError
            If a value has the wrong type.
        ValueError
            If an enum value is unknown or a value is invalid.
        """
        path: Path = directory / cls.MANIFEST_FILE
        if not path.is_file():
            raise FileNotFoundError(f"{directory} is not an ONNX export: {cls.MANIFEST_FILE} is missing.")
        document: object = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(document, dict):
            raise TypeError(f"{path} must hold a JSON object.")
        values: dict[str, object] = cast(dict[str, object], document)
        return cls(
            backend=ClassifierBackend(cls._typed(values, "backend", str)),
            model_type=cls._typed(values, "model_type", str),
            image_pooling=ImagePooling(cls._typed(values, "image_pooling", str)),
            logit_scale=cls._number(values, "logit_scale"),
            logit_bias=cls._number(values, "logit_bias"),
            text_token_limit=cls._typed(values, "text_token_limit", int),
            source_weights_path=cls._typed(values, "source_weights_path", str),
            runtime=RuntimeKind(cls._typed(values, "runtime", str)) if "runtime" in values else RuntimeKind.ONNX,
            image_encoder=cls._typed(values, "image_encoder", str)
            if "image_encoder" in values
            else cls.IMAGE_ENCODER_FILE,
            text_encoder=cls._typed(values, "text_encoder", str) if "text_encoder" in values else cls.TEXT_ENCODER_FILE,
        )

    def write(self, directory: Path) -> None:
        """
        Save the manifest into an export directory.

        Parameters
        ----------
        directory : Path
            Existing export directory.
        """
        (directory / self.MANIFEST_FILE).write_text(json.dumps(asdict(self), indent=2) + "\n", encoding="utf-8")

    @classmethod
    def _number(cls, values: dict[str, object], key: str) -> float:
        if isinstance(values.get(key), int):
            return float(cls._typed(values, key, int))
        return cls._typed(values, key, float)

    @staticmethod
    def _typed[ValueT](values: dict[str, object], key: str, value_type: type[ValueT]) -> ValueT:
        if key not in values:
            raise KeyError(f"the ONNX export manifest lacks {key!r}.")
        value: object = values[key]
        if not isinstance(value, value_type) or isinstance(value, bool):
            raise TypeError(f"{key} must be {value_type}. got {value!r}")
        return value
