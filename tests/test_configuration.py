from dataclasses import asdict, fields
from pathlib import Path

import pytest
import yaml
from dataclass_initializer import DataclassInitializer
from image_encoding import EncoderBackend, EncoderSettings, FeatureSettings
from inference_engine import Device, OnnxRuntimeOptions, Precision, RuntimeSettings
from model_downloader import WeightsSettings
from settings_builder import classifier_settings

import open_vocabulary_classification
from open_vocabulary_classification import (
    CLASSIFIER_PRESETS,
    AggregationMethod,
    AggregationStep,
    AggregationTiming,
    AggregationUnit,
    ClassifierSettings,
    PromptAggregation,
    ScoreActivation,
    TextTemplates,
)

PRESET_DIRECTORY: Path = Path(open_vocabulary_classification.__file__).parent / "config"
ENCODER: dict[str, object] = {"backend": "clip", "weights": {"name": "clip"}}
PRESET_PATHS: list[Path] = sorted(PRESET_DIRECTORY.glob("*/*.yaml"))


def test_every_backend_has_presets() -> None:
    assert set(CLASSIFIER_PRESETS.names()) == {f"{path.parent.name}/{path.stem}" for path in PRESET_PATHS}
    assert {path.parent.name for path in PRESET_PATHS} == {EncoderBackend.CLIP, EncoderBackend.SIGLIP}


@pytest.mark.parametrize("path", PRESET_PATHS, ids=lambda path: path.stem)
def test_preset_loads_every_field(path: Path) -> None:
    section: dict[str, dict[str, dict[str, object]]] = yaml.safe_load(path.read_text(encoding="utf-8"))["classifier"]
    settings: ClassifierSettings = CLASSIFIER_PRESETS.load(f"{path.parent.name}/{path.stem}")
    assert settings == CLASSIFIER_PRESETS.load_file(path)
    assert settings.encoder.backend == path.parent.name
    assert settings.encoder.weights.name in settings.encoder.backend.checkpoint_loader.WEIGHTS
    # Every field is written out, so overriding any of them needs no new key.
    assert set(section) == {field.name for field in fields(ClassifierSettings)}
    assert set(section["encoder"]) == {field.name for field in fields(EncoderSettings)}
    for key, section_type in (
        ("weights", WeightsSettings),
        ("features", FeatureSettings),
        ("execution", RuntimeSettings),
    ):
        assert set(section["encoder"][key]) == {field.name for field in fields(section_type)}
    assert section["encoder"]["execution"]["onnx_runtime"] == asdict(OnnxRuntimeOptions())


def test_unknown_preset_raises() -> None:
    with pytest.raises(KeyError, match="has no preset"):
        CLASSIFIER_PRESETS.load("clip/v2_base_patch16_224")


def test_sections_fill_defaults() -> None:
    encoder: dict[str, object] = {
        "backend": "siglip",
        "weights": {"name": "siglip", "is_pickle_allowed": True},
        "features": {"is_local_included": False, "is_patch_mean_embedded": True},
        "execution": {"precision": "bfloat16"},
    }
    settings: ClassifierSettings = DataclassInitializer.build(ClassifierSettings, {"encoder": encoder})
    assert settings == classifier_settings(
        EncoderBackend.SIGLIP,
        "siglip",
        is_patch_mean_embedded=True,
        execution=RuntimeSettings(precision=Precision.BFLOAT16),
    )
    assert settings.encoder.execution.device is Device.AUTO
    assert settings.is_letterboxed


@pytest.mark.parametrize(
    ("values", "error", "message"),
    [
        ({"encoder": {"backend": "clip"}}, ValueError, "Missing value for field weights"),
        ({"encoder": ENCODER, "pooling": "x"}, ValueError, "pooling"),
        ({"encoder": {**ENCODER, "backend": "vit"}}, ValueError, "clip or siglip"),
        ({"encoder": ENCODER, "is_letterboxed": "yes"}, TypeError, "is_letterboxed"),
        ({"encoder": ENCODER, "text_templates": "{}"}, ValueError, "text templates"),
        ({"encoder": ENCODER, "text_templates": ["a photo"]}, ValueError, "exactly one bare"),
        ({"encoder": ENCODER, "aggregation": "max"}, TypeError, "aggregation"),
    ],
)
def test_invalid_sections_raise(values: dict[str, object], error: type[Exception], message: str) -> None:
    with pytest.raises(error, match=message):
        DataclassInitializer.build(ClassifierSettings, values)


def test_backends_score_by_their_training_loss() -> None:
    assert ScoreActivation.from_backend(EncoderBackend.CLIP) is ScoreActivation.SOFTMAX
    assert ScoreActivation.from_backend(EncoderBackend.SIGLIP) is ScoreActivation.SIGMOID


def test_default_template_uses_the_bare_query() -> None:
    settings: ClassifierSettings = classifier_settings(EncoderBackend.SIGLIP, "siglip")
    assert TextTemplates(settings.text_templates).fill("dog") == ("dog",)


def test_aggregation_is_read_as_steps() -> None:
    values: dict[str, object] = {"encoder": ENCODER}
    steps: list[dict[str, str]] = [
        {"unit": "prompt", "timing": "embedding", "method": "mean"},
        {"unit": "template", "timing": "similarity", "method": "median"},
    ]
    settings: ClassifierSettings = DataclassInitializer.build(
        ClassifierSettings, {**values, "aggregation": {"steps": steps}}
    )
    assert settings.aggregation == PromptAggregation(
        (
            AggregationStep(AggregationUnit.PROMPT, AggregationTiming.EMBEDDING, AggregationMethod.MEAN),
            AggregationStep(AggregationUnit.TEMPLATE, AggregationTiming.SIMILARITY, AggregationMethod.MEDIAN),
        )
    )
    assert DataclassInitializer.build(ClassifierSettings, values).aggregation == PromptAggregation()
    with pytest.raises(ValueError, match="'sum' is not a valid AggregationMethod"):
        DataclassInitializer.build(
            ClassifierSettings, {**values, "aggregation": {"steps": [{**steps[1], "method": "sum"}]}}
        )
    with pytest.raises(ValueError, match="must not follow similarity"):
        DataclassInitializer.build(ClassifierSettings, {**values, "aggregation": {"steps": steps[::-1]}})
