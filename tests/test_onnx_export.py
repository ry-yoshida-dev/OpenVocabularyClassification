from pathlib import Path

import numpy as np
import pytest
from image_encoding import EncoderBackend, EncoderExporter
from inference_engine import (
    Device,
    OnnxAccelerator,
    OnnxRuntimeOptions,
    RuntimeKind,
    RuntimeSettings,
)
from PIL import Image
from settings_builder import classifier_settings, running

from open_vocabulary_classification import (
    ClassificationResult,
    ClassifierLoader,
    ClassifierSettings,
    OpenVocabularyClassifier,
    Prompt,
    TextQuery,
    VisualQuery,
    VisualReference,
)

RANDOM: np.random.Generator = np.random.default_rng(1)
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (30, 40, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (48, 16, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (24, 24, 3), dtype=np.uint8)),
]
CLASS_NAMES: tuple[str, ...] = ("cat", "dog", "a cat")
BACKENDS: dict[str, EncoderBackend] = {
    "clip": EncoderBackend.CLIP,
    "metaclip_2": EncoderBackend.CLIP,
    "clip_without_image_processor": EncoderBackend.CLIP,
    "siglip": EncoderBackend.SIGLIP,
}
CASES: list[tuple[str, bool]] = [
    ("clip", False),
    ("clip", True),
    ("metaclip_2", False),
    ("clip_without_image_processor", False),
    ("siglip", False),
    ("siglip", True),
]


def torch_settings(checkpoint_directory: Path, name: str, is_patch_mean_embedded: bool) -> ClassifierSettings:
    return classifier_settings(
        BACKENDS[name],
        checkpoint_directory / name,
        is_patch_mean_embedded=is_patch_mean_embedded,
        is_letterboxed=False,
    )


def onnx_settings(settings: ClassifierSettings, export_directory: Path) -> ClassifierSettings:
    return running(settings, RuntimeSettings(device=Device.CPU, runtime=RuntimeKind.ONNX), export_directory)


@pytest.fixture(scope="module")
def exports(checkpoint_directory: Path, tmp_path_factory: pytest.TempPathFactory) -> dict[tuple[str, bool], Path]:
    root: Path = tmp_path_factory.mktemp("onnx_exports")
    directories: dict[tuple[str, bool], Path] = {}
    for name, is_patch_mean_embedded in CASES:
        directory: Path = root / f"{name}_{is_patch_mean_embedded}"
        EncoderExporter().export(
            torch_settings(checkpoint_directory, name, is_patch_mean_embedded).encoder,
            directory,
        )
        directories[name, is_patch_mean_embedded] = directory
    return directories


@pytest.mark.parametrize(("name", "is_patch_mean_embedded"), CASES)
def test_onnx_classifier_matches_the_pytorch_classifier(
    checkpoint_directory: Path,
    exports: dict[tuple[str, bool], Path],
    name: str,
    is_patch_mean_embedded: bool,
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, name, is_patch_mean_embedded)
    expected: OpenVocabularyClassifier = ClassifierLoader.load(settings)
    classifier: OpenVocabularyClassifier = ClassifierLoader.load(
        onnx_settings(settings, exports[name, is_patch_mean_embedded])
    )
    assert type(classifier) is type(expected)
    np.testing.assert_allclose(classifier.embed_images(IMAGES), expected.embed_images(IMAGES), atol=1e-5)
    np.testing.assert_allclose(classifier.embed_texts(CLASS_NAMES), expected.embed_texts(CLASS_NAMES), atol=1e-5)
    prompt: Prompt = Prompt.from_class_names(CLASS_NAMES)
    results: list[ClassificationResult] = classifier.classify_images(IMAGES, prompt)
    expected_results: list[ClassificationResult] = expected.classify_images(IMAGES, prompt)
    for result, expected_result in zip(results, expected_results, strict=True):
        np.testing.assert_allclose(result.embedding_logits, expected_result.embedding_logits, atol=1e-4)


def test_onnx_classifier_embeds_visual_queries(
    checkpoint_directory: Path, exports: dict[tuple[str, bool], Path]
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "siglip", False)
    classifier: OpenVocabularyClassifier = ClassifierLoader.load(onnx_settings(settings, exports["siglip", False]))
    prompt: Prompt = Prompt({"first": (VisualQuery((VisualReference(IMAGES[0]),)),), "text": (TextQuery("dog"),)})
    np.testing.assert_allclose(
        classifier.embed_prompt(prompt), ClassifierLoader.load(settings).embed_prompt(prompt), atol=1e-5
    )


def test_naflex_cannot_be_exported(checkpoint_directory: Path, tmp_path: Path) -> None:
    settings: ClassifierSettings = classifier_settings(EncoderBackend.SIGLIP, checkpoint_directory / "siglip2")
    with pytest.raises(ValueError, match="cannot be exported"):
        EncoderExporter().export(settings.encoder, tmp_path)


def test_export_from_onnx_settings_raises(
    checkpoint_directory: Path, exports: dict[tuple[str, bool], Path], tmp_path: Path
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "clip", False)
    with pytest.raises(ValueError, match="export from a checkpoint"):
        EncoderExporter().export(onnx_settings(settings, exports["clip", False]).encoder, tmp_path)


def test_another_pooling_than_the_export_raises(
    checkpoint_directory: Path, exports: dict[tuple[str, bool], Path]
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "clip", True)
    with pytest.raises(ValueError, match="export the weights again"):
        ClassifierLoader.load(onnx_settings(settings, exports["clip", False]))


def test_another_backend_than_the_export_raises(
    checkpoint_directory: Path, exports: dict[tuple[str, bool], Path]
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "siglip", False)
    with pytest.raises(ValueError, match="exported with backend clip"):
        ClassifierLoader.load(onnx_settings(settings, exports["clip", False]))


def test_directory_without_export_raises(checkpoint_directory: Path, tmp_path: Path) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "clip", False)
    with pytest.raises(FileNotFoundError, match="no image encoder export"):
        ClassifierLoader.load(onnx_settings(settings, tmp_path))


def test_onnx_accelerator_runs_the_graphs(checkpoint_directory: Path, exports: dict[tuple[str, bool], Path]) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "clip", False)
    classifier: OpenVocabularyClassifier = ClassifierLoader.load(
        running(
            settings,
            RuntimeSettings(
                device=Device.CPU,
                runtime=RuntimeKind.ONNX,
                onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU),
            ),
            exports["clip", False],
        )
    )
    np.testing.assert_allclose(
        classifier.embed_texts(CLASS_NAMES), ClassifierLoader.load(settings).embed_texts(CLASS_NAMES), atol=1e-5
    )
