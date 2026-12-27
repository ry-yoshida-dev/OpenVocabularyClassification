from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING

from dataclass_initializer import DataclassInitializer
from inference_engine import (
    Device,
    GraphExportSettings,
    OnnxRuntimeOptions,
    Precision,
    RuntimeKind,
    RuntimeSettings,
    TritonModelConfig,
    TritonProtocol,
)

from ..options import AggregationStep, ClassifierBackend, ImageFit, ImagePooling, PromptAggregation
from ..prompt import TextTemplates
from .config_values import ConfigValues

if TYPE_CHECKING:
    from ..classifier import OpenVocabularyClassifier


@dataclass(frozen=True, kw_only=True)
class ClassifierSettings(RuntimeSettings):
    """
    Everything needed to load and run a classifier, identical for every backend.

    The fields map one-to-one onto the ``classifier`` section of the YAML presets in this package (enums written by
    value), read by ``from_mapping`` or ``PresetCatalog``. ``device``, ``precision``, ``runtime``,
    ``onnx_runtime``, ``triton_url`` and ``triton_protocol`` are the fields of ``RuntimeSettings``, ``runtime``
    running the towers; embeddings and logits are always returned in float64, whatever the precision of the model.

    Attributes
    ----------
    backend : ClassifierBackend
        Classifier family able to load ``weights_path``.
    weights_path : str
        Hugging Face Hub model id or local checkpoint directory; with ``runtime`` ``ONNX``, a directory written by
        ``export_onnx``, and with ``TRITON``, one written by ``export_triton``.
    image_pooling : ImagePooling
        How the vision tokens are pooled into the image embedding; one of ``backend.supported_image_poolings``.
    image_fit : ImageFit
        How images of any aspect ratio are fitted into the model input; ``LETTERBOX`` keeps the whole image.
    text_templates : tuple[str, ...]
        Templates with one ``{}`` each, filled with every text query; ``("{}",)`` uses the bare query.
    aggregation : PromptAggregation
        Steps turning the embeddings of every class, one per prompt and template, into its candidates, of which a
        class scores its best; by default the templates of each prompt are ensembled into one embedding and each class
        takes its best prompt.
    batch_size : int
        Number of images per forward pass.

    Raises
    ------
    ValueError
        If ``weights_path`` is blank, ``batch_size`` is not positive, the backend does not offer ``image_pooling``,
        a text template is invalid, or a field of ``RuntimeSettings`` is invalid.
    """

    backend: ClassifierBackend
    weights_path: str
    image_pooling: ImagePooling
    image_fit: ImageFit = ImageFit.LETTERBOX
    text_templates: tuple[str, ...] = ("{}",)
    aggregation: PromptAggregation = field(default_factory=PromptAggregation)
    batch_size: int = 8

    def __post_init__(self) -> None:
        if not self.weights_path.strip():
            raise ValueError("weights_path must not be blank.")
        if self.batch_size <= 0:
            raise ValueError(f"batch_size must be positive. got {self.batch_size}")
        if self.image_pooling not in self.backend.supported_image_poolings:
            raise ValueError(
                f"{self.backend} does not offer {self.image_pooling} pooling. "
                + f"supported: {sorted(pooling.value for pooling in self.backend.supported_image_poolings)}"
            )
        TextTemplates(self.text_templates)
        super().__post_init__()

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "ClassifierSettings":
        """
        Build settings from plain values, e.g. the ``classifier`` section of a parsed YAML or JSON document.

        Enums are given by value (``backend: siglip``), ``text_templates`` as a list, ``aggregation`` as a list of
        steps with ``unit``, ``timing`` and ``method``, and ``onnx_runtime`` as a mapping of the fields of
        ``OnnxRuntimeOptions``, built by ``DataclassInitializer``; omitted optional fields take their defaults.

        Parameters
        ----------
        values : Mapping[str, object]
            Field values keyed by field name.

        Returns
        -------
        ClassifierSettings
            Validated settings.

        Raises
        ------
        KeyError
            If a required field is missing or an unknown field is given.
        TypeError
            If a value has the wrong type.
        ValueError
            If an enum value is unknown, ``onnx_runtime`` has an unknown key, or the settings are invalid.
        """
        config_values: ConfigValues = ConfigValues(values)
        config_values.validate_keys(frozenset(field.name for field in fields(cls)))
        required: ClassifierSettings = cls(
            backend=config_values.member("backend", ClassifierBackend),
            weights_path=config_values.text("weights_path"),
            image_pooling=config_values.member("image_pooling", ImagePooling),
        )
        return cls(
            backend=required.backend,
            weights_path=required.weights_path,
            image_pooling=required.image_pooling,
            runtime=config_values.member("runtime", RuntimeKind, required.runtime),
            image_fit=config_values.member("image_fit", ImageFit, required.image_fit),
            text_templates=config_values.texts("text_templates", required.text_templates),
            aggregation=PromptAggregation.of(
                [AggregationStep.from_mapping(step) for step in config_values.mappings("aggregation")]
            )
            if "aggregation" in values
            else required.aggregation,
            batch_size=config_values.integer("batch_size", required.batch_size),
            device=config_values.member("device", Device, required.device),
            precision=config_values.member("precision", Precision, required.precision),
            onnx_runtime=DataclassInitializer.build(OnnxRuntimeOptions, config_values.mapping("onnx_runtime"))
            if "onnx_runtime" in values
            else required.onnx_runtime,
            triton_url=config_values.text("triton_url") if "triton_url" in values else required.triton_url,
            triton_protocol=config_values.member("triton_protocol", TritonProtocol, required.triton_protocol),
        )

    def build(self) -> "OpenVocabularyClassifier":
        """
        Load the classifier of ``backend`` with these settings.

        With ``runtime`` ``PYTORCH``, only the sub-package of ``backend`` is imported, and the ``model_type`` of the
        checkpoint configuration selects the architecture within the family (CLIP or MetaCLIP 2, fixed-resolution
        SigLIP or SigLIP 2 NaFlex). With ``ONNX`` and ``TRITON``, the export directory records the architecture.

        Returns
        -------
        OpenVocabularyClassifier
            Loaded classifier.

        Raises
        ------
        ValueError
            If the checkpoint has an architecture of another backend, or an export was made for another backend,
            pooling or runtime.
        """
        match self.runtime:
            case RuntimeKind.PYTORCH:
                from ..backends.architectures import DualEncoderArchitectures

                return DualEncoderArchitectures.of_checkpoint(self.backend, self.weights_path).build(self)
            case RuntimeKind.ONNX | RuntimeKind.TRITON:
                from ..onnx import OnnxClassifierLoader

                return OnnxClassifierLoader.load(self)

    def export_onnx(self, directory: Path) -> None:
        """
        Export the towers of the checkpoint to ONNX graphs that settings with ``runtime`` ``ONNX`` load.

        The towers are exported in float32 from the CPU, whatever ``device`` and ``precision`` say, with the pooling of
        these settings baked in; the processor and the logit scale and bias are saved next to the graphs. Exporting
        needs the ``onnx`` extra.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``, or the architecture cannot be exported (SigLIP 2 NaFlex).
        """
        from ..onnx import ClassifierOnnxExporter

        ClassifierOnnxExporter().export(self, directory, GraphExportSettings())

    def export_triton(
        self, directory: Path, model_name_prefix: str | None = None, config: TritonModelConfig | None = None
    ) -> None:
        """
        Export the towers of the checkpoint as two models of a Triton model repository.

        The graphs are exported as by ``export_onnx`` into ``directory/model_repository``, which a Triton server
        serves (``tritonserver --model-repository=...``). ``directory`` keeps the processor and manifest that
        settings with ``runtime`` ``TRITON`` load, the server being reached at ``triton_url``.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        model_name_prefix : str | None
            Prefix of the two model names (``<prefix>_image_encoder`` and ``<prefix>_text_encoder``); None takes the
            last component of ``weights_path``, without the suffix of a local file.
        config : TritonModelConfig | None
            Server-side batching, instances and TensorRT of both models; None runs every request as sent with ONNX
            Runtime.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``, the architecture cannot be exported (SigLIP 2 NaFlex), or the model
            names are not valid directory names.
        """
        from ..onnx import ClassifierOnnxExporter

        export_settings: GraphExportSettings = GraphExportSettings(
            runtime=RuntimeKind.TRITON,
            triton_model_name_prefix=model_name_prefix,
            triton_model=TritonModelConfig() if config is None else config,
        )
        ClassifierOnnxExporter().export(self, directory, export_settings)
