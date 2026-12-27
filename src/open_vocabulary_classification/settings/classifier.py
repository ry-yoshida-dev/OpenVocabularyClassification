from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import TYPE_CHECKING

from dataclass_initializer import DataclassInitializer
from inference_engine import Device, OnnxRuntimeOptions, Precision, RuntimeKind, RuntimeSettings, TritonProtocol

from ..options import AggregationStep, ClassifierBackend, ImageFit, ImagePooling, PromptAggregation
from ..prompt import TextTemplates
from .config_values import ConfigValues

if TYPE_CHECKING:
    from image_encoding import EncoderSettings, ImageEncoder
    from inference_engine import OnnxExportSettings

    from ..classifier import OpenVocabularyClassifier


@dataclass(frozen=True, kw_only=True)
class ClassifierSettings(RuntimeSettings):
    """
    Everything needed to load and run a classifier, identical for every backend.

    The fields map one-to-one onto the ``classifier`` section of the YAML presets in this package (enums written by
    value), read by ``from_mapping`` or ``PresetCatalog``. ``device``, ``precision``, ``runtime``,
    ``onnx_runtime``, ``triton_url`` and ``triton_protocol`` are the fields of ``RuntimeSettings``, ``runtime``
    running the encoders; embeddings and logits are always returned in float64, whatever the precision of the model.

    Attributes
    ----------
    backend : ClassifierBackend
        Classifier family able to load ``weights_path``.
    weights_path : str
        Hugging Face Hub model id or local checkpoint directory; with ``runtime`` ``ONNX`` or ``TRITON``, a directory
        written by ``export`` for that runtime.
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

    def encoder_settings(self) -> "EncoderSettings":
        """
        Build the settings of the ``image_encoding`` encoder that embeds the images and texts of this classifier.

        Returns
        -------
        EncoderSettings
            The same weights, pooling, batch size and runtime, returning no local features. As ``transformers`` does,
            weights published without safetensors are read from their pickle, unpickling tensors only.
        """
        # Imported here because it loads PyTorch and transformers, which settings do not need.
        from image_encoding import EncoderBackend, EncoderSettings, FeatureSettings, WeightsSettings

        return EncoderSettings(
            backend=EncoderBackend(self.backend.value),
            weights=WeightsSettings(name=self.weights_path, is_pickle_allowed=True),
            features=FeatureSettings(
                is_local_included=False, is_patch_mean_embedded=self.image_pooling is ImagePooling.PATCH_MEAN
            ),
            execution=RuntimeSettings(
                device=self.device,
                precision=self.precision,
                batch_size=self.batch_size,
                runtime=self.runtime,
                onnx_runtime=self.onnx_runtime,
                triton_url=self.triton_url,
                triton_protocol=self.triton_protocol,
            ),
        )

    def build(self) -> "OpenVocabularyClassifier":
        """
        Load the classifier of ``backend`` with these settings.

        Returns
        -------
        OpenVocabularyClassifier
            ``ClipClassifier``, ``SiglipClassifier``, or ``Siglip2NaFlexClassifier`` for a SigLIP 2 NaFlex checkpoint.

        Raises
        ------
        FileNotFoundError
            If ``runtime`` is ``ONNX`` or ``TRITON`` and ``weights_path`` is not an export directory.
        ValueError
            If the checkpoint has an architecture of another backend, or an export was made for another backend,
            pooling or runtime.
        """
        from image_encoding import EncoderLoader

        from ..backends import ClipClassifier, Siglip2NaFlexClassifier, SiglipClassifier

        encoder: ImageEncoder = EncoderLoader.load(self.encoder_settings())
        match self.backend:
            case ClassifierBackend.CLIP:
                return ClipClassifier(self, encoder)
            case ClassifierBackend.SIGLIP if encoder.is_grid_shared:
                return SiglipClassifier(self, encoder)
            case ClassifierBackend.SIGLIP:
                return Siglip2NaFlexClassifier(self, encoder)

    def export(self, directory: Path, export_settings: "OnnxExportSettings | None" = None) -> None:
        """
        Export the image and text encoders of the checkpoint for ONNX Runtime or a Triton server.

        The graphs are exported in float32 from the CPU, whatever ``device`` and ``precision`` say, with the pooling of
        these settings baked in; the processor and the logit scale and bias are saved next to them. Settings naming
        ``directory`` as ``weights_path``, with the ``runtime`` it was exported for, load it. Exporting needs the
        ``onnx`` extra.

        Parameters
        ----------
        directory : Path
            Directory to write; created when missing, and files of an earlier export are overwritten.
        export_settings : OnnxExportSettings | None
            Runtime, names and serving options of the Triton models, and operator set; None writes files for ONNX
            Runtime. With ``TRITON``, serve ``directory/model_repository``; a positive ``max_batch_size`` must be at
            least ``batch_size`` and the number of texts embedded at once.

        Raises
        ------
        ValueError
            If ``runtime`` is not ``PYTORCH``, the architecture cannot be exported (SigLIP 2 NaFlex), or the Triton
            model names are not valid directory names.
        """
        from image_encoding import EncoderExporter

        EncoderExporter().export(self.encoder_settings(), directory, export_settings)
