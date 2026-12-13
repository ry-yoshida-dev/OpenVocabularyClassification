import dataclasses
import io
import json
import sys
from collections.abc import Sequence
from pathlib import Path
from types import SimpleNamespace
from typing import ClassVar

import numpy as np
import onnx
import pytest
from PIL import Image

from open_vocabulary_classification import (
    ClassifierBackend,
    ClassifierSettings,
    Device,
    ImageFit,
    ImagePooling,
    OnnxExecutionProvider,
    OpenVocabularyClassifier,
    Precision,
    Prompt,
    RuntimeKind,
    TritonModelConfig,
    TritonProtocol,
)
from open_vocabulary_classification.cli import ClassifyCommand
from open_vocabulary_classification.onnx import OnnxExportManifest
from open_vocabulary_classification.onnx.exporter import ClassifierOnnxExporter

RANDOM: np.random.Generator = np.random.default_rng(2)
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (30, 40, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (24, 24, 3), dtype=np.uint8)),
]
CLASS_NAMES: tuple[str, ...] = ("cat", "dog", "a cat")
URL: str = "triton.test:8001"


class FakeInferInput:
    def __init__(self, name: str, shape: list[int], datatype: str) -> None:
        self.name: str = name
        self.shape: list[int] = shape
        self.datatype: str = datatype
        self.data: np.ndarray | None = None

    def set_data_from_numpy(self, input_tensor: np.ndarray) -> "FakeInferInput":
        self.data = input_tensor
        return self


class FakeInferResult:
    def __init__(self, outputs: dict[str, np.ndarray]) -> None:
        self.outputs: dict[str, np.ndarray] = outputs

    def as_numpy(self, name: str) -> np.ndarray | None:
        return self.outputs.get(name)


class FakeTritonServer:
    """Serves the models of a repository in-process with ONNX Runtime, the way Triton answers ``tritonclient``."""

    DATATYPES: ClassVar[dict[int, str]] = {onnx.TensorProto.FLOAT: "FP32", onnx.TensorProto.INT64: "INT64"}

    def __init__(self, repository: Path, protocol: TritonProtocol) -> None:
        self.repository: Path = repository
        self.protocol: TritonProtocol = protocol
        self.requests: list[str] = []

    def graph_path(self, model_name: str) -> Path:
        return self.repository / model_name / "1" / "model.onnx"

    def is_model_ready(self, model_name: str, model_version: str) -> bool:
        return model_version == "" and self.graph_path(model_name).is_file()

    def get_model_metadata(self, model_name: str, model_version: str, **options: bool) -> object:
        assert options == ({"as_json": True} if self.protocol is TritonProtocol.GRPC else {})
        graph: onnx.ModelProto = onnx.load(str(self.graph_path(model_name)), load_external_data=False)
        return {
            "name": model_name,
            "inputs": [
                {"name": tensor.name, "datatype": self.DATATYPES[tensor.type.tensor_type.elem_type]}
                for tensor in graph.graph.input
            ],
            "outputs": [
                {"name": tensor.name, "datatype": self.DATATYPES[tensor.type.tensor_type.elem_type]}
                for tensor in graph.graph.output
            ],
        }

    def infer(
        self, model_name: str, inputs: Sequence[FakeInferInput], model_version: str, outputs: Sequence[object]
    ) -> FakeInferResult:
        from inference_engine import OnnxGraphRuntime

        self.requests.append(model_name)
        feed: dict[str, np.ndarray] = {}
        for request in inputs:
            assert request.data is not None
            assert list(request.data.shape) == request.shape
            feed[request.name] = request.data
        graph: OnnxGraphRuntime = OnnxGraphRuntime(self.graph_path(model_name), (OnnxExecutionProvider.CPU,))
        computed: dict[str, np.ndarray] = graph.run(feed)
        return FakeInferResult({str(name): computed[str(name)] for name in outputs})


def serve(monkeypatch: pytest.MonkeyPatch, export_directory: Path, protocol: TritonProtocol) -> FakeTritonServer:
    server: FakeTritonServer = FakeTritonServer(
        export_directory / OnnxExportManifest.TRITON_REPOSITORY_DIRECTORY, protocol
    )

    def connect(url: str) -> FakeTritonServer:
        assert url == URL
        return server

    def request_output(name: str) -> str:
        return name

    module: SimpleNamespace = SimpleNamespace(
        InferenceServerClient=connect, InferInput=FakeInferInput, InferRequestedOutput=request_output
    )
    monkeypatch.setitem(sys.modules, protocol.client_module, module)
    return server


def torch_settings(checkpoint_directory: Path) -> ClassifierSettings:
    return ClassifierSettings(
        backend=ClassifierBackend.SIGLIP,
        weights_path=str(checkpoint_directory / "siglip"),
        image_pooling=ImagePooling.ATTENTION,
        image_fit=ImageFit.NATIVE,
        device=Device.CPU,
    )


def triton_settings(
    settings: ClassifierSettings, export_directory: Path, protocol: TritonProtocol
) -> ClassifierSettings:
    return dataclasses.replace(
        settings,
        weights_path=str(export_directory),
        runtime=RuntimeKind.TRITON,
        triton_url=URL,
        triton_protocol=protocol,
    )


@pytest.fixture(scope="module")
def triton_export(checkpoint_directory: Path, tmp_path_factory: pytest.TempPathFactory) -> Path:
    directory: Path = tmp_path_factory.mktemp("triton_export")
    torch_settings(checkpoint_directory).export_triton(directory)
    return directory


def test_export_writes_a_model_repository_and_the_client_files(triton_export: Path) -> None:
    repository: Path = triton_export / OnnxExportManifest.TRITON_REPOSITORY_DIRECTORY
    assert sorted(path.name for path in repository.iterdir()) == ["siglip_image_encoder", "siglip_text_encoder"]
    for model_name in ("siglip_image_encoder", "siglip_text_encoder"):
        assert sorted(path.name for path in (repository / model_name / "1").iterdir()) == [
            "model.onnx",
            "model.onnx.data",
        ]
        config: str = (repository / model_name / "config.pbtxt").read_text(encoding="utf-8")
        assert f'name: "{model_name}"' in config
        assert 'backend: "onnxruntime"' in config
    manifest: OnnxExportManifest = OnnxExportManifest.read(triton_export)
    assert manifest.runtime is RuntimeKind.TRITON
    assert (manifest.image_encoder, manifest.text_encoder) == ("siglip_image_encoder", "siglip_text_encoder")
    assert not (triton_export / OnnxExportManifest.IMAGE_ENCODER_FILE).exists()


@pytest.mark.parametrize("protocol", list(TritonProtocol))
def test_triton_classifier_matches_the_pytorch_classifier(
    monkeypatch: pytest.MonkeyPatch, checkpoint_directory: Path, triton_export: Path, protocol: TritonProtocol
) -> None:
    server: FakeTritonServer = serve(monkeypatch, triton_export, protocol)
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
    torch_settings(checkpoint_directory).export_triton(
        tmp_path, "classifier", TritonModelConfig(max_batch_size=8, tensorrt_precision=Precision.FLOAT16)
    )
    manifest: OnnxExportManifest = OnnxExportManifest.read(tmp_path)
    assert manifest.image_encoder == "classifier_" + ClassifierOnnxExporter.IMAGE_ENCODER_ROLE
    config: str = (
        tmp_path / OnnxExportManifest.TRITON_REPOSITORY_DIRECTORY / manifest.image_encoder / "config.pbtxt"
    ).read_text(encoding="utf-8")
    assert "max_batch_size: 8" in config
    assert 'value: "FP16"' in config


def test_naflex_export_raises_before_writing(checkpoint_directory: Path, tmp_path: Path) -> None:
    settings: ClassifierSettings = dataclasses.replace(
        torch_settings(checkpoint_directory), weights_path=str(checkpoint_directory / "siglip2")
    )
    with pytest.raises(ValueError, match="cannot be exported"):
        settings.export_triton(tmp_path / "export")
    assert not (tmp_path / "export").exists()


def test_exports_load_with_their_own_runtime_only(
    monkeypatch: pytest.MonkeyPatch, checkpoint_directory: Path, triton_export: Path, tmp_path: Path
) -> None:
    settings: ClassifierSettings = torch_settings(checkpoint_directory)
    with pytest.raises(ValueError, match="exported for runtime triton, not onnx"):
        dataclasses.replace(settings, weights_path=str(triton_export), runtime=RuntimeKind.ONNX).build()
    settings.export_onnx(tmp_path)
    serve(monkeypatch, tmp_path, TritonProtocol.HTTP)
    with pytest.raises(ValueError, match="exported for runtime onnx, not triton"):
        triton_settings(settings, tmp_path, TritonProtocol.HTTP).build()


def test_settings_read_and_check_the_triton_options(checkpoint_directory: Path) -> None:
    values: dict[str, object] = {
        "backend": "siglip",
        "weights_path": str(checkpoint_directory / "siglip"),
        "image_pooling": "attention",
        "triton_url": "localhost:8001",
        "triton_protocol": "grpc",
    }
    settings: ClassifierSettings = ClassifierSettings.from_mapping(values)
    assert (settings.triton_url, settings.triton_protocol) == ("localhost:8001", TritonProtocol.GRPC)
    with pytest.raises(ValueError, match="triton_url"):
        dataclasses.replace(settings, triton_url=" ")
    with pytest.raises(ValueError, match="float32 only"):
        dataclasses.replace(settings, runtime=RuntimeKind.TRITON, precision=Precision.BFLOAT16)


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
