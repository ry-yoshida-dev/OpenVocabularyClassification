from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from typing import TYPE_CHECKING

from inference_engine import Device, Precision

from ..options import AggregationStep, ClassifierBackend, ImageFit, ImagePooling, PromptAggregation
from ..prompt import TextTemplates
from .config_values import ConfigValues

if TYPE_CHECKING:
    from ..classifier import OpenVocabularyClassifier


@dataclass(frozen=True, kw_only=True)
class ClassifierSettings:
    """
    Everything needed to load and run a classifier, identical for every backend.

    The fields map one-to-one onto the ``classifier`` section of the YAML presets in this package (enums written by
    value), read by ``from_mapping`` or ``PresetCatalog``.

    Attributes
    ----------
    backend : ClassifierBackend
        Classifier family able to load ``weights_path``.
    weights_path : str
        Hugging Face Hub model id or local checkpoint directory.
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
    device : Device
        Device to run on.
    precision : Precision
        Floating-point type of the model weights; ``float16`` needs a GPU. Embeddings and logits are always returned
        in float64, whatever the precision of the model.

    Raises
    ------
    ValueError
        If ``weights_path`` is blank, ``batch_size`` is not positive, the backend does not offer ``image_pooling``,
        or a text template is invalid.
    """

    backend: ClassifierBackend
    weights_path: str
    image_pooling: ImagePooling
    image_fit: ImageFit = ImageFit.LETTERBOX
    text_templates: tuple[str, ...] = ("{}",)
    aggregation: PromptAggregation = field(default_factory=PromptAggregation)
    batch_size: int = 8
    device: Device = Device.AUTO
    precision: Precision = Precision.FLOAT32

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

    @classmethod
    def from_mapping(cls, values: Mapping[str, object]) -> "ClassifierSettings":
        """
        Build settings from plain values, e.g. the ``classifier`` section of a parsed YAML or JSON document.

        Enums are given by value (``backend: siglip``), ``text_templates`` as a list and ``aggregation`` as a list of
        steps with ``unit``, ``timing`` and ``method``; omitted optional fields take their defaults.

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
            If an enum value is unknown or the settings are invalid.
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
        )

    def build(self) -> "OpenVocabularyClassifier":
        """
        Load the classifier of ``backend`` with these settings.

        Only the sub-package of ``backend`` is imported. The ``model_type`` of the checkpoint configuration selects
        the architecture within the family (CLIP or MetaCLIP 2, fixed-resolution SigLIP or SigLIP 2 NaFlex).

        Returns
        -------
        OpenVocabularyClassifier
            Loaded classifier.

        Raises
        ------
        ValueError
            If the checkpoint has an architecture of another backend.
        """
        match self.backend:
            case ClassifierBackend.CLIP:
                from ..backends.clip import ClipArchitecture

                return ClipArchitecture.of_checkpoint(self.weights_path).build(self)
            case ClassifierBackend.SIGLIP:
                from ..backends.siglip import SiglipArchitecture

                return SiglipArchitecture.of_checkpoint(self.weights_path).build(self)
