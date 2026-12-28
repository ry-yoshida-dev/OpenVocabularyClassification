import io
import json
import sys
from collections.abc import Iterable, Iterator
from pathlib import Path
from typing import cast

import numpy as np
import pytest
from image_encoding import EncoderBackend, EncoderExporter
from inference_engine import Device, Precision, RuntimeKind, RuntimeSettings, TritonProtocol
from PIL import Image
from settings_builder import classifier_settings

from open_vocabulary_classification import (
    CLASSIFIER_PRESETS,
    ClassificationResult,
    ClassifierSettings,
    ImageTiler,
    OpenVocabularyClassifier,
    Prompt,
    TextQuery,
    VisualQuery,
    load_classifier,
)
from open_vocabulary_classification.cli import ClassifyCommand


def run_with_warnings(arguments: list[str]) -> tuple[str, str]:
    output: io.StringIO = io.StringIO()
    warnings: io.StringIO = io.StringIO()
    ClassifyCommand.run(arguments, output, warnings)
    return output.getvalue(), warnings.getvalue()


def run(arguments: list[str]) -> str:
    output, _ = run_with_warnings(arguments)
    return output


def siglip_arguments(checkpoint_directory: Path) -> list[str]:
    return [
        "--weights",
        str(checkpoint_directory / "siglip"),
        "--backend",
        "siglip",
        "--device",
        "cpu",
        "--templates",
        "{}",
        "--format",
        "jsonl",
    ]


@pytest.fixture
def image_directory(tmp_path: Path) -> Path:
    directory: Path = tmp_path / "images"
    (directory / "nested").mkdir(parents=True)
    Image.new("RGB", (40, 30), (255, 0, 0)).save(directory / "b.png")
    Image.new("RGB", (30, 40), (0, 255, 0)).save(directory / "a.jpg")
    Image.new("RGB", (20, 20), (0, 0, 255)).save(directory / "nested" / "c.png")
    (directory / "notes.txt").write_text("not an image", encoding="utf-8")
    return directory


def test_parse_prompt_collects_queries_per_class() -> None:
    prompt: Prompt = ClassifyCommand.parse_prompt(["cat", "dog:dog,puppy", "dog:hound"])
    assert prompt.class_names == ("cat", "dog")
    assert prompt.queries == (TextQuery("cat"), TextQuery("dog"), TextQuery("puppy"), TextQuery("hound"))


def test_parse_prompt_reads_visual_queries(image_directory: Path) -> None:
    prompt: Prompt = ClassifyCommand.parse_prompt(
        [f"red:red,@{image_directory / 'b.png'}", f"mixed:@{image_directory}"]
    )
    assert prompt.class_names == ("red", "mixed")
    assert prompt.queries[0] == TextQuery("red")
    red_query, mixed_query = prompt.queries[1], prompt.queries[2]
    assert isinstance(red_query, VisualQuery)
    assert isinstance(mixed_query, VisualQuery)
    assert [reference.image.size for reference in red_query.references] == [(40, 30)]
    assert [reference.image.size for reference in mixed_query.references] == [(30, 40), (40, 30)]
    with pytest.raises(FileNotFoundError, match="no image file or directory"):
        ClassifyCommand.parse_prompt([f"missing:@{image_directory / 'missing.png'}"])


@pytest.mark.parametrize("argument", ["mug:@", "mug:mug,@ "])
def test_blank_reference_paths_do_not_read_the_working_directory(
    image_directory: Path, monkeypatch: pytest.MonkeyPatch, argument: str
) -> None:
    monkeypatch.chdir(image_directory)
    with pytest.raises(ValueError, match="path of a reference image"):
        ClassifyCommand.parse_prompt([argument])


def test_file_names_the_output_cannot_encode_are_escaped(
    checkpoint_directory: Path, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    for name in ("猫.png", "z.png"):
        Image.new("RGB", (8, 8)).save(tmp_path / name)
    output: io.BytesIO = io.BytesIO()
    monkeypatch.setattr(sys, "stdout", io.TextIOWrapper(output, encoding="ascii"))
    arguments: list[str] = siglip_arguments(checkpoint_directory)
    ClassifyCommand.main([str(tmp_path), *arguments, "--format", "text", "--classes", "cat"])
    lines: list[bytes] = output.getvalue().splitlines()
    assert [line.rsplit(b"/", 1)[1] for line in lines if line.endswith(b":")] == [b"z.png:", b"\\u732b.png:"]


def test_directories_are_searched_for_images(checkpoint_directory: Path, image_directory: Path) -> None:
    Image.new("RGB", (8, 8)).save(image_directory / "nested" / "d.tif")
    arguments: list[str] = [str(image_directory), *siglip_arguments(checkpoint_directory), "--classes", "cat"]
    for options, names in (([], ["a.jpg", "b.png"]), (["--recursive"], ["a.jpg", "b.png", "c.png"])):
        output: str = run([*arguments, *options])
        assert [Path(str(json.loads(line)["image"])).name for line in output.splitlines()] == names


def test_directories_without_images_are_reported(
    checkpoint_directory: Path, tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    with pytest.raises(SystemExit):
        run([str(tmp_path / "."), *siglip_arguments(checkpoint_directory), "--classes", "cat"])
    assert "no images found" in capsys.readouterr().err


def test_files_are_classified_like_their_images(checkpoint_directory: Path, image_directory: Path) -> None:
    depth: Image.Image = Image.fromarray(np.arange(1000, 41000, 100, dtype=np.uint16).reshape(20, 20))
    transparent: Image.Image = Image.new("RGBA", (20, 20), (200, 30, 40, 90))
    arguments: list[str] = [*siglip_arguments(checkpoint_directory), "--classes", "cat", "dog", "--top-k", "2"]
    settings: ClassifierSettings = classifier_settings(EncoderBackend.SIGLIP, checkpoint_directory / "siglip")
    classifier: OpenVocabularyClassifier = load_classifier(settings)
    for name, image in (("depth.png", depth), ("transparent.png", transparent)):
        path: Path = image_directory / name
        image.save(path)
        records: list[dict[str, object]] = json.loads(run([str(path), *arguments]))["classifications"]
        expected: ClassificationResult = classifier.classify(image, ClassifyCommand.parse_prompt(["cat", "dog"]))
        assert [record["score"] for record in records] == [entry.score for entry in expected.top_k(2)]


def test_json_lines_output(checkpoint_directory: Path, image_directory: Path) -> None:
    output: str = run(
        [
            str(image_directory),
            "--weights",
            str(checkpoint_directory / "siglip"),
            "--backend",
            "siglip",
            "--device",
            "cpu",
            "--templates",
            "{}",
            "--classes",
            "cat",
            "dog:dog,a cat",
            "--top-k",
            "1",
            "--format",
            "jsonl",
            "--tile-grid",
            "2",
        ]
    )
    lines: list[dict[str, object]] = [json.loads(line) for line in output.splitlines()]
    assert [Path(str(line["image"])).name for line in lines] == ["a.jpg", "b.png"]
    classifications: object = lines[0]["classifications"]
    assert isinstance(classifications, list)
    assert len(cast(list[object], classifications)) == 1


def test_aggregation_steps(checkpoint_directory: Path, image_directory: Path) -> None:
    output: str = run(
        [
            str(image_directory / "b.png"),
            "--weights",
            str(checkpoint_directory / "siglip"),
            "--backend",
            "siglip",
            "--device",
            "cpu",
            "--templates",
            "{}",
            "a {}",
            "--aggregation",
            "none",
            "--classes",
            "dog:dog,puppy",
            "--format",
            "jsonl",
        ]
    )
    records: list[dict[str, object]] = json.loads(output)["classifications"]
    assert records[0]["matched_template"] in ("{}", "a {}")


def test_text_output_with_overrides(checkpoint_directory: Path, image_directory: Path) -> None:
    output: str = run(
        [
            str(image_directory / "b.png"),
            "--weights",
            str(checkpoint_directory / "clip"),
            "--backend",
            "clip",
            "--patch-mean",
            "--no-letterbox",
            "--templates",
            "{}",
            "--device",
            "cpu",
            "--classes",
            "cat",
            "dog",
            "--threshold",
            "0.0",
        ]
    )
    lines: list[str] = output.splitlines()
    assert lines[0].endswith("b.png:")
    assert len(lines) == 3


def test_merged_prompts_print_no_matched_query(checkpoint_directory: Path, image_directory: Path) -> None:
    arguments: list[str] = [str(image_directory / "b.png"), *siglip_arguments(checkpoint_directory), "--classes", "cat"]
    output: str = run([*arguments, "--format", "text", "--aggregation", "template_and_prompt:embedding:mean"])
    assert "cat" in output
    assert "None" not in output


def test_list_presets() -> None:
    assert run(["--list-presets"]).splitlines() == list(CLASSIFIER_PRESETS.names())


@pytest.mark.parametrize(
    "arguments",
    [
        ["image.png", "--classes", "cat"],
        ["image.png", "--classes", "cat", "--weights", "clip"],
        ["image.png", "--classes", "cat", "--preset", "clip/openai_vit_b16", "--weights", "clip", "--backend", "clip"],
        ["--preset", "clip/openai_vit_b16"],
    ],
)
def test_invalid_arguments_exit(image_directory: Path, arguments: list[str]) -> None:
    resolved: list[str] = [
        str(image_directory / "b.png") if argument == "image.png" else argument for argument in arguments
    ]
    with pytest.raises(SystemExit):
        run(resolved)


def test_unreadable_images_are_skipped(checkpoint_directory: Path, image_directory: Path) -> None:
    (image_directory / "broken.png").write_text("not an image", encoding="utf-8")
    output, warnings = run_with_warnings(
        [str(image_directory), *siglip_arguments(checkpoint_directory), "--classes", "cat", "dog"]
    )
    assert [Path(str(json.loads(line)["image"])).name for line in output.splitlines()] == ["a.jpg", "b.png"]
    assert "skipping" in warnings
    assert "broken.png" in warnings
    assert "skipped 1 of 3 image files." in warnings


def test_visual_queries_from_the_command_line(checkpoint_directory: Path, image_directory: Path) -> None:
    output: str = run(
        [
            str(image_directory / "b.png"),
            *siglip_arguments(checkpoint_directory),
            "--classes",
            "cat",
            f"red:@{image_directory / 'b.png'}",
            "--top-k",
            "2",
        ]
    )
    records: list[dict[str, object]] = json.loads(output)["classifications"]
    assert {(record["matched_query_text"], record["matched_query_reference_count"]) for record in records} == {
        ("cat", None),
        (None, 1),
    }


@pytest.mark.parametrize(
    ("arguments", "message"),
    [
        (["image.png", "--classes", "cat", "--preset", "clip/openai_vit_b16", "--top-k", "0"], "--top-k"),
        (["image.png", "--classes", "cat", "--preset", "clip/openai_vit_b16", "--threshold", "2"], "--threshold"),
        (["image.png", "--classes", "cat", "--preset", "clip/openai_vit_b16", "--backend", "siglip"], "--backend"),
        (["image.png", "--classes", "cat", "--preset", "foo/bar"], "no preset"),
        (["image.png", "--classes", "cat", "--preset", "clip/missing"], "no preset"),
        (["missing.png", "--classes", "cat", "--preset", "clip/openai_vit_b16"], "no image file"),
        (["image.png", "--classes", "cat", "--config", "missing.yaml"], "missing.yaml"),
        (["image.png", "--classes", "cat", "--preset", "clip/openai_vit_b16", "--batch-size", "0"], "batch_size"),
        (["image.png", "--classes", "cat", "--preset", "clip/openai_vit_b16", "--tile-grid", "1"], "grid_size"),
        (["image.png", "--classes", "cat", "--preset", "clip/openai_vit_b16", "--tile-overlap", "0.5"], "--tile-grid"),
        (["image.png", "--classes", "cat", "cat", "--preset", "clip/openai_vit_b16"], "more than once"),
        (
            [
                "image.png",
                "--classes",
                "cat",
                "--preset",
                "clip/openai_vit_b16",
                "--runtime",
                "onnx",
                "--device",
                "cpu",
                "--onnx-accelerator",
                "tensorrt",
            ],
            "accelerator tensorrt cannot run on device cpu",
        ),
        (
            ["image.png", "--classes", "cat", "--preset", "clip/openai_vit_b16", "--tensorrt-engine-cache", " "],
            "engine_cache_directory",
        ),
        (
            ["image.png", "--classes", "cat", "--preset", "clip/openai_vit_b16", "--aggregation", "template"],
            "unit:timing",
        ),
        (
            [
                "image.png",
                "--classes",
                "cat",
                "--preset",
                "clip/openai_vit_b16",
                "--aggregation",
                "template:embedding:max",
            ],
            "by mean only",
        ),
        (
            [
                "image.png",
                "--classes",
                "cat",
                "--preset",
                "clip/openai_vit_b16",
                "--aggregation",
                "prompt:similarity:max",
                "template:embedding:mean",
            ],
            "must not follow similarity",
        ),
    ],
)
def test_invalid_arguments_are_reported_before_loading(
    image_directory: Path, capsys: pytest.CaptureFixture[str], arguments: list[str], message: str
) -> None:
    resolved: list[str] = [
        str(image_directory / "b.png") if argument == "image.png" else argument for argument in arguments
    ]
    with pytest.raises(SystemExit):
        run(resolved)
    assert message in capsys.readouterr().err


def classifications_of(output: str) -> list[list[tuple[str, float]]]:
    lines: list[dict[str, list[dict[str, object]]]] = [json.loads(line) for line in output.splitlines()]
    images: list[list[tuple[str, float]]] = []
    for line in lines:
        images.append([(str(entry["class_name"]), float(str(entry["score"]))) for entry in line["classifications"]])
    return images


def test_onnx_runtime_classifies_like_pytorch(
    checkpoint_directory: Path, image_directory: Path, tmp_path: Path
) -> None:
    export_directory: Path = tmp_path / "siglip_onnx"
    EncoderExporter().export(
        classifier_settings(EncoderBackend.SIGLIP, checkpoint_directory / "siglip").encoder, export_directory
    )
    arguments: list[str] = [str(image_directory), "--classes", "cat", "dog", "--top-k", "2"]
    expected: list[list[tuple[str, float]]] = classifications_of(
        run([*arguments, *siglip_arguments(checkpoint_directory)])
    )
    onnx_arguments: list[str] = [
        *("--weights", str(export_directory), "--backend", "siglip", "--runtime", "onnx"),
        *("--onnx-accelerator", "cpu", "--tensorrt-fp16", "--tensorrt-engine-cache", str(tmp_path / "engines")),
    ]
    common_arguments: list[str] = ["--device", "cpu", "--templates", "{}", "--format", "jsonl"]
    images: list[list[tuple[str, float]]] = classifications_of(run([*arguments, *onnx_arguments, *common_arguments]))
    assert [[name for name, _ in entries] for entries in images] == [
        [name for name, _ in entries] for entries in expected
    ]
    np.testing.assert_allclose(
        [[score for _, score in entries] for entries in images],
        [[score for _, score in entries] for entries in expected],
        atol=1e-5,
    )


def test_threshold_and_top_k_apply_together(checkpoint_directory: Path, image_directory: Path) -> None:
    arguments: list[str] = [str(image_directory), *siglip_arguments(checkpoint_directory), "--classes", "cat", "dog"]
    images: list[list[tuple[str, float]]] = classifications_of(run([*arguments, "--threshold", "0", "--top-k", "1"]))
    assert [len(entries) for entries in images] == [1, 1]


def test_options_reach_the_settings_and_the_tiler(image_directory: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    loaded: list[ClassifierSettings] = []
    tilers: list[ImageTiler | None] = []

    class RecordingClassifier:
        def iter_classify_images(
            self, images: Iterable[Image.Image], prompt: Prompt, tiler: ImageTiler | None
        ) -> Iterator[ClassificationResult]:
            tilers.append(tiler)
            return iter(())

    def load(settings: ClassifierSettings) -> RecordingClassifier:
        loaded.append(settings)
        return RecordingClassifier()

    monkeypatch.setattr("open_vocabulary_classification.cli.command.load_classifier", load)
    arguments: list[str] = [str(image_directory), "--classes", "cat", "--preset", "clip/openai_vit_b16"]
    options: list[str] = [
        *("--runtime", "triton", "--triton-url", "server:8001", "--triton-protocol", "grpc"),
        *("--device", "cuda", "--batch-size", "3", "--patch-mean", "--no-letterbox"),
        *("--tile-grid", "3", "--tile-overlap", "0.5"),
    ]
    run([*arguments, *options])
    execution: RuntimeSettings = loaded[0].encoder.execution
    assert (execution.runtime, execution.triton_url) == (RuntimeKind.TRITON, "server:8001")
    assert execution.triton_protocol is TritonProtocol.GRPC
    assert (execution.device, execution.batch_size) == (Device.CUDA, 3)
    assert loaded[0].encoder.features.is_patch_mean_embedded
    assert not loaded[0].is_letterboxed
    assert tilers == [ImageTiler(grid_size=3, overlap_ratio=0.5)]
    run([*arguments, "--precision", "bfloat16"])
    assert loaded[1].encoder.execution.precision is Precision.BFLOAT16


def test_reference_images_too_large_to_read_are_reported(
    image_directory: Path, capsys: pytest.CaptureFixture[str], monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(Image, "MAX_IMAGE_PIXELS", 100)
    reference: str = f"red:@{image_directory / 'b.png'}"
    with pytest.raises(SystemExit):
        run([str(image_directory / "b.png"), "--preset", "clip/openai_vit_b16", "--classes", reference])
    assert "exceeds limit" in capsys.readouterr().err
