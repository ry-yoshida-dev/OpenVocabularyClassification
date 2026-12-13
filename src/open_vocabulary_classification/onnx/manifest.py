import json
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import ClassVar, cast

from ..options import ClassifierBackend, ImagePooling


@dataclass(frozen=True, kw_only=True)
class OnnxExportManifest:
    """
    What an ONNX export directory holds besides its graphs and processor, saved as ``MANIFEST_FILE``.

    The graphs bake in the pooling and return unnormalized embeddings; the logit scale and bias and the text length
    are not part of a graph, so they are recorded here with the architecture that creates the classifier.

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

    Raises
    ------
    ValueError
        If ``logit_scale`` or ``text_token_limit`` is not positive.
    """

    MANIFEST_FILE: ClassVar[str] = "classifier_onnx.json"
    IMAGE_ENCODER_FILE: ClassVar[str] = "image_encoder.onnx"
    TEXT_ENCODER_FILE: ClassVar[str] = "text_encoder.onnx"

    backend: ClassifierBackend
    model_type: str
    image_pooling: ImagePooling
    logit_scale: float
    logit_bias: float
    text_token_limit: int
    source_weights_path: str

    def __post_init__(self) -> None:
        if self.logit_scale <= 0.0:
            raise ValueError(f"logit_scale must be positive. got {self.logit_scale}")
        if self.text_token_limit <= 0:
            raise ValueError(f"text_token_limit must be positive. got {self.text_token_limit}")

    @classmethod
    def read(cls, directory: Path) -> "OnnxExportManifest":
        """
        Read the manifest of an export directory.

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
