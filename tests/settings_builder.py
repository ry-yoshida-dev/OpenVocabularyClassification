from dataclasses import replace

from image_encoding import EncoderBackend, EncoderSettings, FeatureSettings
from inference_engine import Device, RuntimeSettings
from model_downloader import WeightsSettings

from open_vocabulary_classification import ClassifierSettings, PromptAggregation

CPU: RuntimeSettings = RuntimeSettings(device=Device.CPU)


def classifier_settings(
    backend: EncoderBackend,
    weights: object,
    *,
    is_patch_mean_embedded: bool = False,
    is_letterboxed: bool = True,
    text_templates: tuple[str, ...] = ("{}",),
    aggregation: PromptAggregation | None = None,
    execution: RuntimeSettings = CPU,
) -> ClassifierSettings:
    return ClassifierSettings(
        encoder=EncoderSettings(
            backend=backend,
            weights=WeightsSettings(name=str(weights), is_pickle_allowed=True),
            features=FeatureSettings(is_local_included=False, is_patch_mean_embedded=is_patch_mean_embedded),
            execution=execution,
        ),
        is_letterboxed=is_letterboxed,
        text_templates=text_templates,
        aggregation=PromptAggregation() if aggregation is None else aggregation,
    )


def running(
    settings: ClassifierSettings, execution: RuntimeSettings, weights: object | None = None
) -> ClassifierSettings:
    encoder: EncoderSettings = replace(settings.encoder, execution=execution)
    if weights is not None:
        encoder = replace(encoder, weights=WeightsSettings(name=str(weights)))
    return replace(settings, encoder=encoder)
