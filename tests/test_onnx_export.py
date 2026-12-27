import dataclasses
from pathlib import Path

import numpy as np
import pytest
from PIL import Image

from open_vocabulary_classification import (
    ClassificationResult,
    ClassifierBackend,
    ClassifierSettings,
    CudaOptions,
    Device,
    ImageFit,
    ImagePooling,
    OnnxAccelerator,
    OnnxRuntimeOptions,
    OpenVocabularyClassifier,
    Precision,
    Prompt,
    RuntimeKind,
    RuntimeSettings,
    TensorRTOptions,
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
BACKENDS: dict[str, ClassifierBackend] = {
    "clip": ClassifierBackend.CLIP,
    "metaclip_2": ClassifierBackend.CLIP,
    "clip_without_image_processor": ClassifierBackend.CLIP,
    "siglip": ClassifierBackend.SIGLIP,
}
CASES: list[tuple[str, ImagePooling]] = [
    ("clip", ImagePooling.CLASS_TOKEN),
    ("clip", ImagePooling.PATCH_MEAN),
    ("metaclip_2", ImagePooling.CLASS_TOKEN),
    ("clip_without_image_processor", ImagePooling.CLASS_TOKEN),
    ("siglip", ImagePooling.ATTENTION),
    ("siglip", ImagePooling.PATCH_MEAN),
]


def torch_settings(checkpoint_directory: Path, name: str, image_pooling: ImagePooling) -> ClassifierSettings:
    return ClassifierSettings(
        backend=BACKENDS[name],
        weights_path=str(checkpoint_directory / name),
        image_pooling=image_pooling,
        image_fit=ImageFit.NATIVE,
        execution=RuntimeSettings(device=Device.CPU),
    )


def onnx_settings(settings: ClassifierSettings, export_directory: Path) -> ClassifierSettings:
    return dataclasses.replace(
        settings,
        weights_path=str(export_directory),
        execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX),
    )


@pytest.fixture(scope="module")
def exports(
    checkpoint_directory: Path, tmp_path_factory: pytest.TempPathFactory
) -> dict[tuple[str, ImagePooling], Path]:
    root: Path = tmp_path_factory.mktemp("onnx_exports")
    directories: dict[tuple[str, ImagePooling], Path] = {}
    for name, image_pooling in CASES:
        directory: Path = root / f"{name}_{image_pooling}"
        torch_settings(checkpoint_directory, name, image_pooling).export(directory)
        directories[name, image_pooling] = directory
    return directories


@pytest.mark.parametrize(("name", "image_pooling"), CASES)
def test_onnx_classifier_matches_the_pytorch_classifier(
    checkpoint_directory: Path,
    exports: dict[tuple[str, ImagePooling], Path],
    name: str,
    image_pooling: ImagePooling,
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, name, image_pooling)
    expected: OpenVocabularyClassifier = settings.build()
    classifier: OpenVocabularyClassifier = onnx_settings(settings, exports[name, image_pooling]).build()
    assert type(classifier) is type(expected)
    np.testing.assert_allclose(classifier.embed_images(IMAGES), expected.embed_images(IMAGES), atol=1e-5)
    np.testing.assert_allclose(classifier.embed_texts(CLASS_NAMES), expected.embed_texts(CLASS_NAMES), atol=1e-5)
    prompt: Prompt = Prompt.from_class_names(CLASS_NAMES)
    results: list[ClassificationResult] = classifier.classify_images(IMAGES, prompt)
    expected_results: list[ClassificationResult] = expected.classify_images(IMAGES, prompt)
    for result, expected_result in zip(results, expected_results, strict=True):
        np.testing.assert_allclose(result.embedding_logits, expected_result.embedding_logits, atol=1e-4)


def test_onnx_classifier_embeds_visual_queries(
    checkpoint_directory: Path, exports: dict[tuple[str, ImagePooling], Path]
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "siglip", ImagePooling.ATTENTION)
    classifier: OpenVocabularyClassifier = onnx_settings(settings, exports["siglip", ImagePooling.ATTENTION]).build()
    prompt: Prompt = Prompt({"first": (VisualQuery((VisualReference(IMAGES[0]),)),), "text": (TextQuery("dog"),)})
    np.testing.assert_allclose(classifier.embed_prompt(prompt), settings.build().embed_prompt(prompt), atol=1e-5)


def test_naflex_cannot_be_exported(checkpoint_directory: Path, tmp_path: Path) -> None:
    settings: ClassifierSettings = dataclasses.replace(
        torch_settings(checkpoint_directory, "siglip", ImagePooling.ATTENTION),
        weights_path=str(checkpoint_directory / "siglip2"),
    )
    with pytest.raises(ValueError, match="cannot be exported"):
        settings.export(tmp_path)


def test_export_from_onnx_settings_raises(
    checkpoint_directory: Path, exports: dict[tuple[str, ImagePooling], Path], tmp_path: Path
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "clip", ImagePooling.CLASS_TOKEN)
    with pytest.raises(ValueError, match="export from a checkpoint"):
        onnx_settings(settings, exports["clip", ImagePooling.CLASS_TOKEN]).export(tmp_path)


def test_another_pooling_than_the_export_raises(
    checkpoint_directory: Path, exports: dict[tuple[str, ImagePooling], Path]
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "clip", ImagePooling.PATCH_MEAN)
    with pytest.raises(ValueError, match="export the weights again"):
        onnx_settings(settings, exports["clip", ImagePooling.CLASS_TOKEN]).build()


def test_another_backend_than_the_export_raises(
    checkpoint_directory: Path, exports: dict[tuple[str, ImagePooling], Path]
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "siglip", ImagePooling.ATTENTION)
    with pytest.raises(ValueError, match="exported with backend clip"):
        onnx_settings(settings, exports["clip", ImagePooling.CLASS_TOKEN]).build()


def test_onnx_runtime_runs_in_float32_only(checkpoint_directory: Path, tmp_path: Path) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "clip", ImagePooling.CLASS_TOKEN)
    exported: ClassifierSettings = onnx_settings(settings, tmp_path)
    with pytest.raises(ValueError, match="needs precision float32"):
        dataclasses.replace(exported, execution=dataclasses.replace(exported.execution, precision=Precision.BFLOAT16))


def test_directory_without_export_raises(checkpoint_directory: Path, tmp_path: Path) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "clip", ImagePooling.CLASS_TOKEN)
    with pytest.raises(FileNotFoundError, match="no image encoder export"):
        onnx_settings(settings, tmp_path).build()


def test_onnx_accelerator_runs_the_graphs(
    checkpoint_directory: Path, exports: dict[tuple[str, ImagePooling], Path]
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory, "clip", ImagePooling.CLASS_TOKEN)
    exported: ClassifierSettings = onnx_settings(settings, exports["clip", ImagePooling.CLASS_TOKEN])
    classifier: OpenVocabularyClassifier = dataclasses.replace(
        exported,
        execution=dataclasses.replace(
            exported.execution, onnx_runtime=OnnxRuntimeOptions(accelerator=OnnxAccelerator.CPU)
        ),
    ).build()
    np.testing.assert_allclose(
        classifier.embed_texts(CLASS_NAMES), settings.build().embed_texts(CLASS_NAMES), atol=1e-5
    )


def test_settings_read_and_check_the_onnx_runtime(checkpoint_directory: Path) -> None:
    execution: dict[str, object] = {
        "device": "cuda",
        "runtime": "onnx",
        "onnx_runtime": {
            "accelerator": "tensorrt",
            "tensorrt": {"is_fp16_enabled": True, "engine_cache_directory": "trt_engines"},
            "cuda": {"memory_limit_bytes": 2**31},
        },
    }
    values: dict[str, object] = {
        "backend": "clip",
        "weights_path": str(checkpoint_directory / "clip"),
        "image_pooling": "class_token",
        "execution": execution,
    }
    settings: ClassifierSettings = ClassifierSettings.from_mapping(values)
    assert settings.execution.onnx_runtime == OnnxRuntimeOptions(
        accelerator=OnnxAccelerator.TENSORRT,
        tensorrt=TensorRTOptions(is_fp16_enabled=True, engine_cache_directory="trt_engines"),
        cuda=CudaOptions(memory_limit_bytes=2**31),
    )
    defaults: ClassifierSettings = ClassifierSettings.from_mapping({**values, "execution": {"onnx_runtime": {}}})
    assert defaults.execution.onnx_runtime == OnnxRuntimeOptions()
    with pytest.raises(ValueError, match="accelerator tensorrt cannot run on device cpu"):
        ClassifierSettings.from_mapping({**values, "execution": {**execution, "device": "cpu"}})
    with pytest.raises(ValueError, match="npu"):
        ClassifierSettings.from_mapping({**values, "execution": {"onnx_runtime": {"accelerator": "npu"}}})
    with pytest.raises(ValueError, match="Unexpected keys"):
        ClassifierSettings.from_mapping({**values, "execution": {"onnx_runtime": {"providers": ["CPU"]}}})
    with pytest.raises(TypeError):
        ClassifierSettings.from_mapping({**values, "execution": {"onnx_runtime": ["CPUExecutionProvider"]}})
    with pytest.raises(TypeError, match="execution must be a mapping"):
        ClassifierSettings.from_mapping({**values, "execution": "onnx"})
