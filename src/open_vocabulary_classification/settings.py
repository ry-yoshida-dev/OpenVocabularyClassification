from dataclasses import dataclass, field

from image_encoding import EncoderSettings

from .aggregation import PromptAggregation
from .prompt import TextTemplates
from .scoring import ScoreActivation


@dataclass(frozen=True, kw_only=True)
class ClassifierSettings:
    """
    Everything ``load_classifier`` needs to load and run a classifier: the ``classifier`` section of a configuration.

    Attributes
    ----------
    encoder : EncoderSettings
        Model that embeds images and texts, a CLIP or SigLIP backend of ``image_encoding``, and how it runs. Leave
        ``features.is_local_included`` False, since only global features are compared with texts.
        ``is_box_shown_whole`` has no effect: whole images are classified, which ``is_letterboxed`` is for.
    is_letterboxed : bool
        Whether images are padded to a square with the mean color of the model, so that the whole image is seen without
        distortion; SigLIP 2 NaFlex does so without padding, by keeping the aspect ratio. Otherwise the preprocessing of
        the checkpoint is left alone: CLIP crops the center of non-square images, and SigLIP stretches them.
    text_templates : tuple[str, ...]
        Templates with one ``{}`` each, filled with every text query; ``("{}",)`` uses the bare query.
    aggregation : PromptAggregation
        Steps turning the embeddings of every class, one per prompt and template, into its candidates, of which a
        class scores its best; by default the templates of each prompt are ensembled into one embedding and each class
        takes its best prompt.

    Raises
    ------
    ValueError
        If the encoder does not embed texts or a text template is invalid.
    """

    encoder: EncoderSettings
    is_letterboxed: bool = True
    text_templates: tuple[str, ...] = ("{}",)
    aggregation: PromptAggregation = field(default_factory=PromptAggregation)

    def __post_init__(self) -> None:
        ScoreActivation.from_backend(self.encoder.backend)
        TextTemplates(self.text_templates)
