import math
import weakref
from collections.abc import Callable, Iterator, Sequence
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import cast, overload

import numpy as np
import pytest
import torch
from array_type import Float64Array
from image_encoding import EncoderBackend, EncoderSettings, ImageEncoder
from inference_engine import Device, RuntimeSettings
from PIL import Image
from settings_builder import classifier_settings
from transformers import CLIPImageProcessor

from open_vocabulary_classification import (
    AggregationMethod,
    AggregationStep,
    AggregationTiming,
    AggregationUnit,
    ClassificationResult,
    ClassifierSettings,
    ImageTiler,
    OpenVocabularyClassifier,
    Prompt,
    PromptAggregation,
    TextQuery,
    VisualQuery,
    VisualReference,
)
from open_vocabulary_classification.image_embedder import ImageEmbedder


def assert_close(actual: Float64Array, expected: Float64Array | list[float]) -> None:
    # The encoders return float32.
    np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)


def unit_vector(angle: float) -> list[float]:
    return [math.cos(angle), math.sin(angle)]


class StubTextEncoder:
    """Embeds a text at the angle len(text) / 10."""

    logit_scale: float = 10.0
    logit_bias: float = -1.0

    def __init__(self) -> None:
        self.embedded_texts: list[list[str]] = []

    def encode_tensors(self, texts: Sequence[str], *, is_truncated: bool) -> torch.Tensor:
        assert not is_truncated
        self.embedded_texts.append(list(texts))
        return torch.tensor([unit_vector(len(text) / 10) for text in texts])


class StubEncoder:
    """Embeds an image at the angle width / 10."""

    image_processor: CLIPImageProcessor = CLIPImageProcessor(image_mean=[1 / 255, 2 / 255, 3 / 255])

    def __init__(self, settings: EncoderSettings, is_grid_shared: bool) -> None:
        self.settings: EncoderSettings = settings
        self.is_grid_shared: bool = is_grid_shared
        self.text_encoder: StubTextEncoder = StubTextEncoder()
        self.mini_batch_sizes: list[int] = []
        self.images: list[Image.Image] = []

    def encode_tensors(self, images: Sequence[Image.Image]) -> SimpleNamespace:
        self.mini_batch_sizes.append(len(images))
        self.images.extend(images)
        return SimpleNamespace(global_feature=torch.tensor([unit_vector(image.width / 10) for image in images]))


class LazyImages(Sequence[Image.Image]):
    """Makes an image each time it is asked for one, as a dataset reads files."""

    def __init__(self, widths: Sequence[int]) -> None:
        self.widths: Sequence[int] = widths
        self.read_widths: list[int] = []

    @overload
    def __getitem__(self, index: int) -> Image.Image: ...
    @overload
    def __getitem__(self, index: slice) -> "LazyImages": ...
    def __getitem__(self, index: int | slice) -> "Image.Image | LazyImages":
        if isinstance(index, slice):
            return LazyImages(self.widths[index])
        width: int = self.widths[index]
        self.read_widths.append(width)
        return Image.new("RGB", (width, 8))

    def __len__(self) -> int:
        return len(self.widths)


class StubClassifier(OpenVocabularyClassifier):
    def __init__(self, settings: ClassifierSettings, *, is_grid_shared: bool = True) -> None:
        self.encoder: StubEncoder = StubEncoder(settings.encoder, is_grid_shared)
        super().__init__(settings, cast(ImageEncoder, self.encoder))


def build_settings(
    backend: EncoderBackend = EncoderBackend.CLIP,
    batch_size: int = 2,
    is_letterboxed: bool = True,
) -> ClassifierSettings:
    return classifier_settings(
        backend,
        "stub",
        is_letterboxed=is_letterboxed,
        execution=RuntimeSettings(batch_size=batch_size, device=Device.CPU),
    )


def build_sentence_settings(*specifications: str) -> ClassifierSettings:
    steps: list[AggregationStep] = []
    for specification in specifications:
        unit, timing, method = specification.split(":")
        steps.append(AggregationStep(AggregationUnit(unit), AggregationTiming(timing), AggregationMethod(method)))
    return replace(build_settings(), text_templates=("{}", "a {}"), aggregation=PromptAggregation(tuple(steps)))


def expected_logit(image_width: int, text: str) -> float:
    return 10.0 * math.cos(image_width / 10 - len(text) / 10) - 1.0


IMAGES: list[Image.Image] = [Image.new("L", (width, 8)) for width in (10, 11, 12, 13, 14)]
PROMPT: Prompt = Prompt.from_texts({"dog": ("dog", "puppy"), "cat": ("cat",)})


def test_classify_images_batches_converts_and_scores() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    results: list[ClassificationResult] = classifier.classify_images(IMAGES, PROMPT)
    assert classifier.encoder.mini_batch_sizes == [2, 2, 1]
    assert {image.mode for image in classifier.encoder.images} == {"RGB"}
    assert len(results) == 5
    assert_close(results[3].embedding_logits, [expected_logit(13, text) for text in ("dog", "puppy", "cat")])
    assert results[3].top.matched_query == TextQuery("puppy")
    assert_close(classifier.classify(IMAGES[0], PROMPT).embedding_logits, results[0].embedding_logits)


def test_classify_embeddings_equals_classify_images() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    embeddings: Float64Array = classifier.embed_images(IMAGES)
    image_encoder_calls: int = len(classifier.encoder.mini_batch_sizes)
    from_embeddings: list[ClassificationResult] = classifier.classify_embeddings(embeddings, PROMPT)
    assert len(classifier.encoder.mini_batch_sizes) == image_encoder_calls
    from_images: list[ClassificationResult] = classifier.classify_images(IMAGES, PROMPT)
    for embedded, direct in zip(from_embeddings, from_images, strict=True):
        assert_close(embedded.embedding_logits, direct.embedding_logits)


@pytest.mark.parametrize(
    ("embeddings", "message"),
    [
        (np.zeros((0, 2)), "shape"),
        (np.zeros((1, 0, 2)), "shape"),
        (np.ones(2), "shape"),
        (np.ones((1, 1, 1, 2)), "shape"),
        (np.array([[np.nan, 1.0]]), "finite"),
        (np.array([[2.0, 0.0]]), "L2-normalized"),
        (np.array([[1.0, 0.0, 0.0]]), "dimension 2"),
    ],
)
def test_classify_embeddings_validates_embeddings(embeddings: Float64Array, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        StubClassifier(build_settings()).classify_embeddings(embeddings, PROMPT)


def test_iter_classify_images_reads_one_mini_batch_at_a_time() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    loaded_count: list[int] = [0]

    def load_images() -> Iterator[Image.Image]:
        for image in IMAGES:
            loaded_count[0] += 1
            yield image

    results: Iterator[ClassificationResult] = classifier.iter_classify_images(load_images(), PROMPT)
    next(results)
    assert loaded_count[0] == 2
    assert len(list(results)) == 4
    assert list(classifier.iter_classify_images(iter([]), PROMPT)) == []


@pytest.mark.parametrize(("tiler", "images_per_batch"), [(None, 10), (ImageTiler(), 2)])
def test_streams_hold_one_mini_batch_of_images(tiler: ImageTiler | None, images_per_batch: int) -> None:
    classifier: StubClassifier = StubClassifier(build_settings(batch_size=10))
    references: list[weakref.ref[Image.Image]] = []
    alive_counts: list[int] = []

    def load_images() -> Iterator[Image.Image]:
        for _ in range(12):
            image: Image.Image = Image.new("RGB", (10, 10))
            references.append(weakref.ref(image))
            alive_counts.append(sum(reference() is not None for reference in references))
            yield image
            del image

    for _ in classifier.iter_embed_images(load_images(), tiler):
        classifier.encoder.images.clear()
    assert len(alive_counts) == 12
    assert max(alive_counts) == images_per_batch


def test_converted_references_are_freed_before_the_next_mini_batch(monkeypatch: pytest.MonkeyPatch) -> None:
    classifier: StubClassifier = StubClassifier(build_settings(batch_size=2))
    converted: list[weakref.ref[Image.Image]] = []
    alive_counts: list[int] = []

    to_rgb: Callable[[ImageEmbedder, Image.Image], Image.Image] = ImageEmbedder.to_rgb

    def counting_to_rgb(embedder: ImageEmbedder, image: Image.Image) -> Image.Image:
        alive_counts.append(sum(reference() is not None for reference in converted))
        return to_rgb(embedder, image)

    def encode_tensors(images: Sequence[Image.Image]) -> SimpleNamespace:
        converted.extend(weakref.ref(image) for image in images)
        return SimpleNamespace(global_feature=torch.ones((len(images), 2)))

    monkeypatch.setattr(ImageEmbedder, "to_rgb", counting_to_rgb)
    monkeypatch.setattr(classifier.encoder, "encode_tensors", encode_tensors)
    classifier.embed_prompt(Prompt({"mug": (VisualQuery(tuple(VisualReference(image) for image in IMAGES)),)}))
    assert alive_counts == [0] * len(IMAGES)


def test_tiling_keeps_the_best_logit_of_every_view() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    tiler: ImageTiler = ImageTiler(grid_size=2, overlap_ratio=0.0)
    result: ClassificationResult = classifier.classify(Image.new("RGB", (40, 8)), PROMPT, tiler)
    assert classifier.encoder.mini_batch_sizes == [2, 2, 1]
    assert sorted(image.width for image in classifier.encoder.images) == [20, 20, 20, 20, 40]
    assert_close(
        result.embedding_logits,
        [max(expected_logit(width, text) for width in (20, 40)) for text in ("dog", "puppy", "cat")],
    )


def test_tiling_fills_mini_batches_with_the_views_of_several_images() -> None:
    classifier: StubClassifier = StubClassifier(build_settings(batch_size=10))
    tiler: ImageTiler = ImageTiler(grid_size=2)
    results: list[ClassificationResult] = classifier.classify_images(IMAGES, PROMPT, tiler)
    assert classifier.encoder.mini_batch_sizes == [10, 10, 5]
    for image, result in zip(IMAGES, results, strict=True):
        assert_close(result.embedding_logits, classifier.classify(image, PROMPT, tiler).embedding_logits)


@pytest.mark.parametrize("batch_size", [1, 4, 8, 100])
def test_tiling_fills_mini_batches_no_whole_number_of_images_fits(batch_size: int) -> None:
    classifier: StubClassifier = StubClassifier(build_settings(batch_size=batch_size))
    tiler: ImageTiler = ImageTiler(grid_size=2)
    embeddings: Float64Array = classifier.embed_images(IMAGES, tiler)
    full_count, rest = divmod(len(IMAGES) * tiler.view_count, batch_size)
    assert classifier.encoder.mini_batch_sizes == [batch_size] * full_count + [rest] * (rest > 0)
    for image, view_embeddings in zip(IMAGES, embeddings, strict=True):
        expected: list[list[float]] = [unit_vector(max(view.size) / 10) for view in tiler.views(image)]
        assert_close(view_embeddings, np.array(expected))


def test_classify_embeddings_equals_classify_images_with_tiling() -> None:
    classifier: StubClassifier = StubClassifier(build_settings(batch_size=10))
    tiler: ImageTiler = ImageTiler(grid_size=2)
    view_embeddings: Float64Array = classifier.embed_images(IMAGES, tiler)
    assert view_embeddings.shape == (5, tiler.view_count, 2)
    assert_close(classifier.embed_image(IMAGES[2], tiler), view_embeddings[2])
    assert_close(np.stack(list(classifier.iter_embed_images(iter(IMAGES), tiler))), view_embeddings)
    from_embeddings: list[ClassificationResult] = classifier.classify_embeddings(view_embeddings, PROMPT)
    from_images: list[ClassificationResult] = classifier.classify_images(IMAGES, PROMPT, tiler)
    for embedded, direct in zip(from_embeddings, from_images, strict=True):
        assert_close(embedded.embedding_logits, direct.embedding_logits)


def test_embed_images_concatenates_mini_batches() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    embeddings: Float64Array = classifier.embed_images(IMAGES)
    assert embeddings.shape == (5, 2)
    assert_close(embeddings[1], unit_vector(1.1))
    assert_close(classifier.embed_image(IMAGES[1]), unit_vector(1.1))
    assert_close(np.stack(list(classifier.iter_embed_images(iter(IMAGES)))), embeddings)
    assert classifier.encoder.mini_batch_sizes == [2, 2, 1, 1, 2, 2, 1]


def test_embed_texts_strips_and_scores_like_prompts() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    text_embeddings: Float64Array = classifier.embed_texts([" dog ", "puppy"])
    assert classifier.encoder.text_encoder.embedded_texts == [["dog", "puppy"]]
    image_embeddings: Float64Array = classifier.embed_images(IMAGES[:1])
    logits: Float64Array = image_embeddings @ text_embeddings.T * classifier.logit_scale + classifier.logit_bias
    assert_close(logits[0], classifier.classify(IMAGES[0], PROMPT).embedding_logits[:2])
    assert_close(classifier.embed_prompt(PROMPT)[:2], text_embeddings)


def test_empty_inputs_raise() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    with pytest.raises(ValueError, match="at least one image"):
        classifier.classify_images([], Prompt.from_class_names(("dog",)))
    with pytest.raises(ValueError, match="at least one image"):
        classifier.embed_images([])
    with pytest.raises(ValueError, match="at least one text"):
        classifier.embed_texts([])
    with pytest.raises(ValueError, match="blank"):
        classifier.embed_texts([" "])


def test_iterators_are_refused_where_they_would_be_used_up() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    with pytest.raises(TypeError, match="iter_"):
        classifier.classify_images(cast(Sequence[Image.Image], iter(IMAGES)), PROMPT)
    with pytest.raises(TypeError, match="iter_"):
        classifier.embed_images(cast(Sequence[Image.Image], iter(IMAGES)))


def test_prompt_is_embedded_once_per_prompt_and_settings() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    for image in IMAGES:
        classifier.classify(image, PROMPT)
    classifier.classify_embeddings(classifier.embed_images(IMAGES), PROMPT)
    assert classifier.encoder.text_encoder.embedded_texts == [["dog", "puppy", "cat"]]
    assert not classifier.embed_prompt(PROMPT).flags.writeable
    classifier.settings = replace(build_settings(), text_templates=("a {}",))
    classifier.classify(IMAGES[0], PROMPT)
    assert classifier.encoder.text_encoder.embedded_texts[-1] == ["a dog", "a puppy", "a cat"]


@pytest.mark.parametrize(
    "image",
    [
        Image.new("RGBA", (10, 8), (0, 0, 0, 0)),
        Image.new("LA", (10, 8), (0, 0)),
    ],
)
def test_transparent_pixels_become_white(image: Image.Image) -> None:
    classifier: StubClassifier = StubClassifier(build_settings(is_letterboxed=False))
    classifier.embed_image(image)
    assert classifier.encoder.images[0].mode == "RGB"
    assert classifier.encoder.images[0].getpixel((0, 0)) == (255, 255, 255)


def test_palette_transparency_becomes_white() -> None:
    image: Image.Image = Image.new("P", (10, 8), 0)
    image.putpalette([0, 0, 0, 255, 0, 0])
    image.info["transparency"] = 0
    classifier: StubClassifier = StubClassifier(build_settings(is_letterboxed=False))
    classifier.embed_image(image)
    assert classifier.encoder.images[0].getpixel((0, 0)) == (255, 255, 255)


def test_opaque_images_keep_their_colors() -> None:
    classifier: StubClassifier = StubClassifier(build_settings(is_letterboxed=False))
    classifier.embed_image(Image.new("RGBA", (10, 8), (10, 20, 30, 255)))
    classifier.embed_image(Image.new("L", (10, 8), 40))
    assert [image.getpixel((0, 0)) for image in classifier.encoder.images] == [(10, 20, 30), (40, 40, 40)]


@pytest.mark.parametrize(
    ("image", "expected_values"),
    [
        (Image.fromarray(np.array([[1000, 2000], [3000, 5000]], dtype=np.uint16)), [0, 64, 128, 255]),
        (Image.fromarray(np.array([[-1.0, 0.0], [np.nan, 1.0]], dtype=np.float32)), [0, 128, 0, 255]),
        (Image.fromarray(np.full((2, 2), 7.0, dtype=np.float32)), [0, 0, 0, 0]),
    ],
)
def test_high_bit_depth_images_are_stretched(image: Image.Image, expected_values: list[int]) -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    classifier.embed_image(image)
    converted: Image.Image = classifier.encoder.images[0]
    assert converted.mode == "RGB"
    assert [converted.getpixel((x, y)) for y in range(2) for x in range(2)] == [
        (value, value, value) for value in expected_values
    ]


def test_tiles_of_high_bit_depth_images_share_the_range_of_the_image() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    depth: Image.Image = Image.fromarray(np.repeat([[0, 1000, 4000, 5000]], 4, axis=0).astype(np.uint16))
    classifier.embed_image(depth, ImageTiler(overlap_ratio=0.0, is_full_image_included=False))
    left, right = classifier.encoder.images[:2]
    assert [left.getpixel((1, 0)), right.getpixel((0, 0))] == [(51, 51, 51), (204, 204, 204)]


def test_letterbox_pads_images_and_tiles_to_squares() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    classifier.classify(Image.new("RGB", (4, 10), (200, 100, 50)), PROMPT, ImageTiler(grid_size=2, overlap_ratio=0.0))
    assert [image.size for image in classifier.encoder.images] == [(10, 10), (5, 5), (5, 5), (5, 5), (5, 5)]
    assert classifier.encoder.images[0].getpixel((0, 0)) == (1, 2, 3)
    assert classifier.encoder.images[0].getpixel((5, 5)) == (200, 100, 50)


@pytest.mark.parametrize(("is_letterboxed", "is_grid_shared"), [(False, True), (True, False)])
def test_images_keep_their_size_without_letterbox(is_letterboxed: bool, is_grid_shared: bool) -> None:
    classifier: StubClassifier = StubClassifier(
        build_settings(is_letterboxed=is_letterboxed), is_grid_shared=is_grid_shared
    )
    classifier.embed_image(Image.new("RGB", (4, 10)))
    assert [image.size for image in classifier.encoder.images] == [(4, 10)]


def test_per_sentence_templates_are_combined_as_the_settings_say() -> None:
    sentences: dict[str, float] = {
        sentence: expected_logit(13, sentence) for sentence in ("dog", "a dog", "puppy", "a puppy")
    }
    classifier: StubClassifier = StubClassifier(
        build_sentence_settings("template:similarity:mean", "prompt:similarity:min")
    )
    result: ClassificationResult = classifier.classify(IMAGES[3], PROMPT)
    assert len(classifier.embedding_layout(PROMPT)) == 6
    dog_mean: float = (sentences["dog"] + sentences["a dog"]) / 2
    puppy_mean: float = (sentences["puppy"] + sentences["a puppy"]) / 2
    assert result.classification(0).logit == pytest.approx(min(dog_mean, puppy_mean), rel=1e-5)
    classifier.settings = build_sentence_settings("template_and_prompt:similarity:mean")
    assert classifier.classify(IMAGES[3], PROMPT).classification(0).logit == pytest.approx(
        sum(sentences.values()) / 4, rel=1e-5
    )
    best_sentence: str = max(sentences, key=lambda sentence: sentences[sentence])
    assert classifier.classify(IMAGES[3], PROMPT).classification(0).matched_template == (
        "{}" if best_sentence in ("dog", "puppy") else "a {}"
    )


def test_ensembled_templates_report_no_template() -> None:
    classifier: StubClassifier = StubClassifier(replace(build_settings(), text_templates=("{}", "a {}")))
    result: ClassificationResult = classifier.classify(IMAGES[0], PROMPT)
    assert len(classifier.embedding_layout(PROMPT)) == 3
    assert result.classification(0).matched_template is None


def test_visual_references_follow_the_letterboxing_of_the_settings() -> None:
    image: Image.Image = Image.new("RGB", (4, 10))
    prompt: Prompt = Prompt({"mug": (VisualQuery((VisualReference(image),)),)})
    classifier: StubClassifier = StubClassifier(build_settings(is_letterboxed=True))
    assert_close(classifier.embed_prompt(prompt)[0], unit_vector(1.0))
    classifier.settings = build_settings(is_letterboxed=False)
    assert_close(classifier.embed_prompt(prompt)[0], unit_vector(0.4))
    assert_close(classifier.embed_prompt(prompt)[0], classifier.embed_image(image))


def test_visual_references_keep_the_picture_they_were_given() -> None:
    image: Image.Image = Image.new("RGB", (4, 4), (10, 20, 30))
    prompt: Prompt = Prompt({"mug": (VisualQuery((VisualReference(image),)),)})
    image.paste((255, 0, 0), (0, 0, 4, 4))
    classifier: StubClassifier = StubClassifier(build_settings())
    classifier.embed_prompt(prompt)
    assert classifier.encoder.images[0].getpixel((0, 0)) == (10, 20, 30)


def test_visual_references_outlive_the_file_they_were_opened_from(tmp_path: Path) -> None:
    Image.new("RGB", (4, 4), (10, 20, 30)).save(tmp_path / "mug.png")
    with Image.open(tmp_path / "mug.png") as image:
        prompt: Prompt = Prompt({"mug": (VisualQuery((VisualReference(image),)),)})
    classifier: StubClassifier = StubClassifier(build_settings())
    classifier.embed_prompt(prompt)
    assert classifier.encoder.images[0].getpixel((0, 0)) == (10, 20, 30)


def test_visual_references_are_embedded_in_mini_batches() -> None:
    classifier: StubClassifier = StubClassifier(build_settings(batch_size=2))
    classifier.embed_prompt(Prompt({"mug": (VisualQuery(tuple(VisualReference(image) for image in IMAGES)),)}))
    assert classifier.encoder.mini_batch_sizes == [2, 2, 1]


def test_visual_references_of_several_classes_share_mini_batches() -> None:
    classifier: StubClassifier = StubClassifier(build_settings(batch_size=2))
    prompt: Prompt = Prompt(
        {f"mug {index}": (VisualQuery((VisualReference(image),)),) for index, image in enumerate(IMAGES)}
    )
    assert_close(classifier.embed_prompt(prompt), classifier.embed_images(IMAGES))
    assert classifier.encoder.mini_batch_sizes == [2, 2, 1, 2, 2, 1]


def test_a_classifier_takes_the_settings_its_encoder_was_loaded_with() -> None:
    encoder: ImageEncoder = cast(ImageEncoder, StubEncoder(build_settings().encoder, is_grid_shared=True))
    assert OpenVocabularyClassifier(build_settings(batch_size=7), encoder).settings == build_settings(batch_size=7)
    with pytest.raises(ValueError, match="load another classifier"):
        OpenVocabularyClassifier(build_settings(EncoderBackend.SIGLIP), encoder)


def test_only_the_batch_size_of_a_loaded_encoder_is_replaced() -> None:
    settings: ClassifierSettings = build_settings()
    classifier: StubClassifier = StubClassifier(settings)
    classifier.settings = build_settings(batch_size=4)
    assert classifier.settings.encoder.execution.batch_size == 4
    for replaced in (
        build_settings(EncoderBackend.SIGLIP),
        replace(
            settings, encoder=replace(settings.encoder, execution=replace(settings.encoder.execution, triton_url="a:1"))
        ),
    ):
        with pytest.raises(ValueError, match="load another classifier"):
            classifier.settings = replaced
    assert classifier.settings.encoder.execution.batch_size == 4


@pytest.mark.parametrize("size", [(0, 5), (5, 0), (0, 0)])
@pytest.mark.parametrize("tiler", [None, ImageTiler()])
def test_images_without_pixels_raise(size: tuple[int, int], tiler: ImageTiler | None) -> None:
    with pytest.raises(ValueError, match="must have pixels"):
        StubClassifier(build_settings()).embed_image(Image.new("RGB", size), tiler)


def test_images_without_pixels_are_refused_before_any_image_is_embedded() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    images: list[Image.Image] = [*IMAGES, Image.new("RGB", (0, 5))]
    message: str = r"\(0, 5\)"
    with pytest.raises(ValueError, match=message):
        classifier.embed_images(images)
    with pytest.raises(ValueError, match=message):
        classifier.classify_images(images, PROMPT)
    with pytest.raises(ValueError, match=message):
        classifier.embed_prompt(Prompt({"mug": (VisualQuery(tuple(VisualReference(image) for image in images)),)}))
    assert classifier.encoder.mini_batch_sizes == []


def test_images_of_a_lazy_sequence_are_read_once() -> None:
    classifier: StubClassifier = StubClassifier(build_settings())
    images: LazyImages = LazyImages((10, 11, 12))
    assert len(classifier.classify_images(images, PROMPT)) == 3
    assert classifier.embed_images(images).shape == (3, 2)
    assert images.read_widths == [10, 11, 12] * 2
    with pytest.raises(ValueError, match="must have pixels"):
        classifier.embed_images(LazyImages((10, 0)))


def test_one_string_is_not_read_as_several_texts() -> None:
    with pytest.raises(TypeError, match="'dog'"):
        StubClassifier(build_settings()).embed_texts("dog")
