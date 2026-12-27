import dataclasses
import io
import json
import sys
from pathlib import Path

import numpy as np
import pytest
from inference_engine import ExportManifest, OnnxExportSettings
from inference_engine.testing import InProcessTritonServer
from PIL import Image

from open_vocabulary_classification import (
    ClassifierBackend,
    ClassifierSettings,
    Device,
    ImageFit,
    ImagePooling,
    OpenVocabularyClassifier,
    Precision,
    Prompt,
    RuntimeKind,
    RuntimeSettings,
    TritonModelConfig,
    TritonProtocol,
)
from open_vocabulary_classification.cli import ClassifyCommand

RANDOM: np.random.Generator = np.random.default_rng(2)
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (30, 40, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (24, 24, 3), dtype=np.uint8)),
]
CLASS_NAMES: tuple[str, ...] = ("cat", "dog", "a cat")
URL: str = "triton.test:8001"


def serve(monkeypatch: pytest.MonkeyPatch, export_directory: Path, protocol: TritonProtocol) -> InProcessTritonServer:
    server: InProcessTritonServer = InProcessTritonServer(
        export_directory / ExportManifest.TRITON_REPOSITORY_DIRECTORY, protocol, URL
    )
    monkeypatch.setitem(sys.modules, protocol.client_module, server.client_module())
    return server


def torch_settings(checkpoint_directory: Path) -> ClassifierSettings:
    return ClassifierSettings(
        backend=ClassifierBackend.SIGLIP,
        weights_path=str(checkpoint_directory / "siglip"),
        image_pooling=ImagePooling.ATTENTION,
        image_fit=ImageFit.NATIVE,
        execution=RuntimeSettings(device=Device.CPU),
    )


def triton_settings(
    settings: ClassifierSettings, export_directory: Path, protocol: TritonProtocol
) -> ClassifierSettings:
    return dataclasses.replace(
        settings,
        weights_path=str(export_directory),
        execution=dataclasses.replace(
            settings.execution, runtime=RuntimeKind.TRITON, triton_url=URL, triton_protocol=protocol
        ),
    )


@pytest.fixture(scope="module")
def triton_export(checkpoint_directory: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory: Path = tmp_path_factory.mktemp("triton_export")
    torch_settings(checkpoint_directory).export(directory, OnnxExportSettings(runtime=RuntimeKind.TRITON))
    return directory


def test_export_writes_a_model_repository_and_the_client_files(triton_export: Path) -> None:
    repository: Path = triton_export / ExportManifest.TRITON_REPOSITORY_DIRECTORY
    assert sorted(path.name for path in repository.iterdir()) == ["siglip_image_encoder", "siglip_text_encoder"]
    for model_name in ("siglip_image_encoder", "siglip_text_encoder"):
        assert sorted(path.name for path in (repository / model_name / "1").iterdir()) == [
            "model.onnx",
            "model.onnx.data",
        ]
        config: str = (repository / model_name / "config.pbtxt").read_text(encoding="utf-8")
        assert f'name: "{model_name}"' in config
        assert 'backend: "onnxruntime"' in config
    assert not list(triton_export.glob("*.onnx"))


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_triton_classifier_matches_the_pytorch_classifier(
    monkeypatch: pytest.MonkeyPatch, checkpoint_directory: Path, triton_export: Path, protocol: TritonProtocol
) -> None:
    server: InProcessTritonServer = serve(monkeypatch, triton_export, protocol)
    settings: ClassifierSettings = torch_settings(checkpoint_directory)
    expected: OpenVocabularyClassifier = settings.build()
    classifier: OpenVocabularyClassifier = triton_settings(settings, triton_export, protocol).build()
    np.testing.assert_allclose(classifier.embed_images(IMAGES), expected.embed_images(IMAGES), atol=1e-5)
    np.testing.assert_allclose(classifier.embed_texts(CLASS_NAMES), expected.embed_texts(CLASS_NAMES), atol=1e-5)
    prompt: Prompt = Prompt.from_class_names(CLASS_NAMES)
    for result, expected_result in zip(
        classifier.classify_images(IMAGES, prompt), expected.classify_images(IMAGES, prompt), strict=True
    ):
        np.testing.assert_allclose(result.embedding_logits, expected_result.embedding_logits, atol=1e-4)
    assert set(server.requests) == {"siglip_image_encoder", "siglip_text_encoder"}


def test_export_takes_a_prefix_and_serving_options(checkpoint_directory: Path, tmp_path: Path) -> None:
    torch_settings(checkpoint_directory).export(
        tmp_path,
        OnnxExportSettings(
            runtime=RuntimeKind.TRITON,
            triton_model_name_prefix="classifier",
            triton_model=TritonModelConfig(max_batch_size=8, tensorrt_precision=Precision.FLOAT16),
        ),
    )
    config: str = (
        tmp_path / ExportManifest.TRITON_REPOSITORY_DIRECTORY / "classifier_image_encoder" / "config.pbtxt"
    ).read_text(encoding="utf-8")
    assert "max_batch_size: 8" in config
    assert 'value: "FP16"' in config


def test_naflex_export_raises_before_writing(checkpoint_directory: Path, tmp_path: Path) -> None:
    settings: ClassifierSettings = dataclasses.replace(
        torch_settings(checkpoint_directory), weights_path=str(checkpoint_directory / "siglip2")
    )
    with pytest.raises(ValueError, match="cannot be exported"):
        settings.export(tmp_path / "export", OnnxExportSettings(runtime=RuntimeKind.TRITON))
    assert not (tmp_path / "export").exists()


def test_exports_load_with_their_own_runtime_only(
    monkeypatch: pytest.MonkeyPatch, checkpoint_directory: Path, triton_export: Path, tmp_path: Path
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory)
    with pytest.raises(ValueError, match="exported for runtime triton, not onnx"):
        dataclasses.replace(
            settings,
            weights_path=str(triton_export),
            execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.ONNX),
        ).build()
    settings.export(tmp_path)
    serve(monkeypatch, tmp_path, TritonProtocol.HTTP)
    with pytest.raises(ValueError, match="exported for runtime onnx, not triton"):
        triton_settings(settings, tmp_path, TritonProtocol.HTTP).build()


def test_settings_read_and_check_the_triton_options(checkpoint_directory: Path) -> None:
    values: dict[str, object] = {
        "backend": "siglip",
        "weights_path": str(checkpoint_directory / "siglip"),
        "image_pooling": "attention",
        "execution": {"triton_url": "localhost:8001", "triton_protocol": "grpc"},
    }
    settings: ClassifierSettings = ClassifierSettings.from_mapping(values)
    assert (settings.execution.triton_url, settings.execution.triton_protocol) == (
        "localhost:8001",
        TritonProtocol.GRPC,
    )
    with pytest.raises(ValueError, match="triton_url"):
        dataclasses.replace(settings, execution=dataclasses.replace(settings.execution, triton_url=" "))
    with pytest.raises(ValueError, match="needs precision float32"):
        dataclasses.replace(
            settings,
            execution=dataclasses.replace(settings.execution, runtime=RuntimeKind.TRITON, precision=Precision.BFLOAT16),
        )


def classify(arguments: list[str]) -> list[tuple[str, float]]:
    output: io.StringIO = io.StringIO()
    ClassifyCommand.run(arguments, output, io.StringIO())
    record: dict[str, list[dict[str, object]]] = json.loads(output.getvalue().splitlines()[0])
    return [(str(entry["class_name"]), float(str(entry["score"]))) for entry in record["classifications"]]


def test_command_line_runs_on_triton(
    monkeypatch: pytest.MonkeyPatch, checkpoint_directory: Path, triton_export: Path, tmp_path: Path
) -> None:
    IMAGES[0].save(tmp_path / "image.png")
    serve(monkeypatch, triton_export, TritonProtocol.GRPC)
    common: list[str] = [str(tmp_path / "image.png"), "--classes", "cat", "dog", "--backend", "siglip"]
    common += ["--templates", "{}", "--device", "cpu", "--image-fit", "native", "--format", "jsonl"]
    triton: list[tuple[str, float]] = classify(
        [
            *common,
            "--weights",
            str(triton_export),
            "--runtime",
            "triton",
            "--triton-url",
            URL,
            "--triton-protocol",
            "grpc",
        ]
    )
    expected: list[tuple[str, float]] = classify([*common, "--weights", str(checkpoint_directory / "siglip")])
    assert [name for name, _ in triton] == [name for name, _ in expected]
    np.testing.assert_allclose([score for _, score in triton], [score for _, score in expected], atol=1e-5)
