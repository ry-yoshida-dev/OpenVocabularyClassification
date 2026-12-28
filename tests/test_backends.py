import gc
import shutil
import weakref
from collections.abc import Callable, Mapping
from dataclasses import replace
from pathlib import Path
from typing import cast

import numpy as np
import pytest
import torch
from array_type import Float64Array
from image_encoding import EncoderBackend, EncoderLoader, EncoderSettings, ImageEncoder
from inference_engine import Device, Precision, RuntimeSettings, TorchModelRuntime
from PIL import Image
from settings_builder import classifier_settings
from transformers import (
    AutoModel,
    AutoProcessor,
    BatchEncoding,
    CLIPImageProcessor,
    CLIPModel,
    CLIPProcessor,
    MetaClip2Model,
    ProcessorMixin,
    Siglip2Model,
    SiglipModel,
)
from transformers.modeling_outputs import BaseModelOutputWithPooling

from open_vocabulary_classification import (
    ClassificationResult,
    ClassifierSettings,
    ImageTiler,
    OpenVocabularyClassifier,
    Prompt,
    SquarePadder,
    VisualQuery,
    VisualReference,
    load_classifier,
)

type DualEncoderModel = CLIPModel | MetaClip2Model | SiglipModel | Siglip2Model

RANDOM: np.random.Generator = np.random.default_rng(0)
IMAGES: list[Image.Image] = [
    Image.fromarray(RANDOM.integers(0, 256, (30, 40, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (48, 16, 3), dtype=np.uint8)),
    Image.fromarray(RANDOM.integers(0, 256, (24, 24, 3), dtype=np.uint8)),
]
CLASS_NAMES: tuple[str, ...] = ("cat", "dog", "a cat")
BACKENDS: dict[str, EncoderBackend] = {
    "clip": EncoderBackend.CLIP,
    "metaclip_2": EncoderBackend.CLIP,
    "siglip": EncoderBackend.SIGLIP,
    "siglip2": EncoderBackend.SIGLIP,
}


def build_classifier(
    checkpoint_directory: Path,
    name: str,
    is_patch_mean_embedded: bool = False,
    batch_size: int = 8,
    is_letterboxed: bool = False,
) -> OpenVocabularyClassifier:
    backend: EncoderBackend = BACKENDS[name]
    return load_classifier(
        classifier_settings(
            backend,
            checkpoint_directory / name,
            is_patch_mean_embedded=is_patch_mean_embedded,
            is_letterboxed=is_letterboxed,
            execution=RuntimeSettings(batch_size=batch_size, device=Device.CPU),
        )
    )


def load_reference_model(checkpoint_directory: Path, name: str) -> tuple[DualEncoderModel, ProcessorMixin]:
    model: object = cast(object, AutoModel.from_pretrained(checkpoint_directory / name))
    processor: object = cast(object, AutoProcessor.from_pretrained(checkpoint_directory / name))
    assert isinstance(model, CLIPModel | MetaClip2Model | SiglipModel | Siglip2Model)
    assert isinstance(processor, ProcessorMixin)
    return model, processor


def preprocess(processor: ProcessorMixin, texts: list[str] | None = None) -> BatchEncoding:
    inputs: BatchEncoding = processor.image_processor(images=IMAGES, return_tensors="pt")
    if texts is not None:
        inputs.update(processor.tokenizer(texts, padding="max_length", max_length=12, return_tensors="pt"))
    return inputs


def normalized(tensor: torch.Tensor) -> Float64Array:
    return torch.nn.functional.normalize(tensor.float(), dim=-1).numpy().astype(np.float64)


def pooled_output(outputs: object) -> torch.Tensor:
    assert isinstance(outputs, BaseModelOutputWithPooling)
    assert outputs.pooler_output is not None
    return outputs.pooler_output


def test_checkpoint_of_another_family_is_rejected(checkpoint_directory: Path) -> None:
    clip: ClassifierSettings = classifier_settings(EncoderBackend.CLIP, checkpoint_directory / "siglip")
    with pytest.raises(ValueError, match="siglip"):
        load_classifier(clip)
    siglip: ClassifierSettings = classifier_settings(EncoderBackend.SIGLIP, checkpoint_directory / "metaclip_2")
    with pytest.raises(ValueError, match="metaclip_2"):
        load_classifier(siglip)


@pytest.mark.parametrize("name", list(BACKENDS))
def test_native_pooling_matches_the_model_image_features(checkpoint_directory: Path, name: str) -> None:
    model, processor = load_reference_model(checkpoint_directory, name)
    with torch.inference_mode():
        expected: Float64Array = normalized(
            pooled_output(cast(object, model.get_image_features(**preprocess(processor))))
        )
    embeddings: Float64Array = build_classifier(checkpoint_directory, name).embed_images(IMAGES)
    np.testing.assert_allclose(embeddings, expected, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(embeddings, axis=1), 1.0, atol=1e-6)


@pytest.mark.parametrize("name", list(BACKENDS))
def test_query_logits_match_the_model_logits(checkpoint_directory: Path, name: str) -> None:
    model, processor = load_reference_model(checkpoint_directory, name)
    with torch.inference_mode():
        inputs: BatchEncoding = preprocess(processor, list(CLASS_NAMES))
        if BACKENDS[name] is EncoderBackend.SIGLIP:
            inputs.pop("attention_mask", None)
        expected: torch.Tensor = cast(torch.Tensor, model(**inputs).logits_per_image)
    results: list[ClassificationResult] = build_classifier(checkpoint_directory, name).classify_images(
        IMAGES, Prompt.from_class_names(CLASS_NAMES)
    )
    np.testing.assert_allclose(np.stack([result.embedding_logits for result in results]), expected.numpy(), atol=1e-4)
    scores: Float64Array = results[0].class_scores.scores
    match BACKENDS[name]:
        case EncoderBackend.CLIP:
            assert scores.sum() == pytest.approx(1.0)
        case _:
            np.testing.assert_allclose(scores, 1.0 / (1.0 + np.exp(-results[0].embedding_logits)))


def test_clip_patch_mean_projects_the_mean_of_normalized_patch_tokens(checkpoint_directory: Path) -> None:
    model, processor = load_reference_model(checkpoint_directory, "clip")
    assert isinstance(model, CLIPModel)
    with torch.inference_mode():
        pixel_values: torch.Tensor = preprocess(processor)["pixel_values"]
        tokens: torch.Tensor | None = model.vision_model(pixel_values=pixel_values).last_hidden_state
        assert tokens is not None
        patch_mean: torch.Tensor = model.vision_model.post_layernorm(tokens[:, 1:]).mean(dim=1)
        expected: Float64Array = normalized(model.visual_projection(patch_mean))
    embeddings: Float64Array = build_classifier(checkpoint_directory, "clip", is_patch_mean_embedded=True).embed_images(
        IMAGES
    )
    np.testing.assert_allclose(embeddings, expected, atol=1e-5)
    class_token_embeddings: Float64Array = build_classifier(checkpoint_directory, "clip").embed_images(IMAGES)
    assert not np.allclose(embeddings, class_token_embeddings, atol=1e-3)


def test_clip_without_image_processor_is_preprocessed_as_openai_clip(checkpoint_directory: Path) -> None:
    weights_path: Path = checkpoint_directory / "clip_without_image_processor"
    assert not (weights_path / "preprocessor_config.json").exists()
    classifier: OpenVocabularyClassifier = load_classifier(
        classifier_settings(EncoderBackend.CLIP, weights_path, is_letterboxed=False)
    )
    reference: OpenVocabularyClassifier = build_classifier(checkpoint_directory, "clip")
    np.testing.assert_allclose(classifier.embed_images(IMAGES), reference.embed_images(IMAGES), atol=1e-6)
    np.testing.assert_allclose(classifier.embed_texts(CLASS_NAMES), reference.embed_texts(CLASS_NAMES), atol=1e-6)


@pytest.mark.parametrize("is_patch_mean_embedded", [False, True])
def test_naflex_padding_does_not_change_embeddings(checkpoint_directory: Path, is_patch_mean_embedded: bool) -> None:
    classifier: OpenVocabularyClassifier = build_classifier(checkpoint_directory, "siglip2", is_patch_mean_embedded)
    batched: Float64Array = classifier.embed_images(IMAGES)
    one_by_one: Float64Array = np.stack([classifier.embed_image(image) for image in IMAGES])
    np.testing.assert_allclose(batched, one_by_one, atol=1e-5)


@pytest.mark.parametrize("name", list(BACKENDS))
def test_patch_mean_is_offered_by_every_backend(checkpoint_directory: Path, name: str) -> None:
    classifier: OpenVocabularyClassifier = build_classifier(checkpoint_directory, name, is_patch_mean_embedded=True)
    native: Float64Array = build_classifier(checkpoint_directory, name).embed_images(IMAGES)
    embeddings: Float64Array = classifier.embed_images(IMAGES)
    assert embeddings.shape == native.shape
    assert not np.allclose(embeddings, native, atol=1e-3)


@pytest.mark.parametrize("name", list(BACKENDS))
def test_visual_query_matches_its_own_reference(checkpoint_directory: Path, name: str) -> None:
    classifier: OpenVocabularyClassifier = build_classifier(checkpoint_directory, name, batch_size=2)
    prompt: Prompt = Prompt(
        {f"image {index}": (VisualQuery((VisualReference(image),)),) for index, image in enumerate(IMAGES)}
    )
    results: list[ClassificationResult] = classifier.classify_images(IMAGES, prompt)
    assert [result.top.class_id for result in results] == [0, 1, 2]
    self_logits: Float64Array = np.diagonal(np.stack([result.embedding_logits for result in results]))
    np.testing.assert_allclose(self_logits, self_logits[0], rtol=1e-5)


@pytest.mark.parametrize("name", list(BACKENDS))
def test_text_queries_longer_than_the_text_positions_raise(checkpoint_directory: Path, name: str) -> None:
    classifier: OpenVocabularyClassifier = build_classifier(checkpoint_directory, name)
    with pytest.raises(ValueError, match="must fit in 12 tokens"):
        classifier.classify(IMAGES[0], Prompt.from_class_names((" ".join(["cat"] * 20),)))
    with pytest.raises(ValueError, match=r"must fit in 12 tokens. got \d+ tokens for '(cat ){19}cat'"):
        classifier.embed_texts([" ".join(["cat"] * 14), " ".join(["cat"] * 20), "dog"])


@pytest.mark.parametrize("name", list(BACKENDS))
def test_classify_embeddings_matches_classify_images(checkpoint_directory: Path, name: str) -> None:
    classifier: OpenVocabularyClassifier = build_classifier(checkpoint_directory, name, batch_size=2)
    prompt: Prompt = Prompt.from_class_names(CLASS_NAMES)
    from_embeddings: list[ClassificationResult] = classifier.classify_embeddings(
        classifier.embed_images(IMAGES), prompt
    )
    from_images: list[ClassificationResult] = classifier.classify_images(IMAGES, prompt)
    np.testing.assert_allclose(
        np.stack([result.embedding_logits for result in from_embeddings]),
        np.stack([result.embedding_logits for result in from_images]),
        atol=1e-5,
    )


@pytest.mark.parametrize("name", list(BACKENDS))
def test_embed_texts_matches_the_model_text_features(checkpoint_directory: Path, name: str) -> None:
    model, processor = load_reference_model(checkpoint_directory, name)
    with torch.inference_mode():
        tokens: BatchEncoding = processor.tokenizer(
            list(CLASS_NAMES), padding="max_length", max_length=12, return_tensors="pt"
        )
        if BACKENDS[name] is EncoderBackend.SIGLIP:
            tokens.pop("attention_mask", None)
        expected: Float64Array = normalized(pooled_output(cast(object, model.get_text_features(**tokens))))
    classifier: OpenVocabularyClassifier = build_classifier(checkpoint_directory, name)
    np.testing.assert_allclose(classifier.embed_texts(CLASS_NAMES), expected, atol=1e-5)
    np.testing.assert_allclose(classifier.embed_prompt(Prompt.from_class_names(CLASS_NAMES)), expected, atol=1e-5)


@pytest.mark.parametrize("name", list(BACKENDS))
def test_tiling_never_lowers_the_whole_image_logits(checkpoint_directory: Path, name: str) -> None:
    classifier: OpenVocabularyClassifier = build_classifier(checkpoint_directory, name)
    prompt: Prompt = Prompt.from_class_names(CLASS_NAMES)
    whole: list[ClassificationResult] = classifier.classify_images(IMAGES, prompt)
    tiled: list[ClassificationResult] = classifier.classify_images(IMAGES, prompt, ImageTiler(grid_size=2))
    for whole_result, tiled_result in zip(whole, tiled, strict=True):
        assert np.all(tiled_result.embedding_logits >= whole_result.embedding_logits - 1e-5)


@pytest.mark.parametrize("name", list(BACKENDS))
def test_bfloat16_embeddings_stay_close_to_float32(checkpoint_directory: Path, name: str) -> None:
    backend: EncoderBackend = BACKENDS[name]
    classifier: OpenVocabularyClassifier = load_classifier(
        classifier_settings(
            backend,
            checkpoint_directory / name,
            is_letterboxed=False,
            execution=RuntimeSettings(device=Device.CPU, precision=Precision.BFLOAT16),
        )
    )
    embeddings: Float64Array = classifier.embed_images(IMAGES)
    assert embeddings.dtype == np.float64
    float32_classifier: OpenVocabularyClassifier = build_classifier(checkpoint_directory, name)
    assert classifier.logit_scale == float32_classifier.logit_scale
    assert classifier.logit_bias == float32_classifier.logit_bias
    np.testing.assert_allclose(embeddings, build_classifier(checkpoint_directory, name).embed_images(IMAGES), atol=0.05)


@pytest.mark.parametrize("name", ["clip", "metaclip_2", "siglip"])
def test_letterbox_embeds_the_image_padded_with_the_mean_color(checkpoint_directory: Path, name: str) -> None:
    _, processor = load_reference_model(checkpoint_directory, name)
    image_mean: object = processor.image_processor.image_mean
    assert isinstance(image_mean, list | tuple)
    red, green, blue = (round(float(mean) * 255.0) for mean in cast(tuple[float, float, float], image_mean))
    padded: list[Image.Image] = [SquarePadder((red, green, blue)).apply(image) for image in IMAGES]
    expected: Float64Array = build_classifier(checkpoint_directory, name).embed_images(padded)
    letterboxed: OpenVocabularyClassifier = build_classifier(checkpoint_directory, name, is_letterboxed=True)
    np.testing.assert_allclose(letterboxed.embed_images(IMAGES), expected, atol=1e-5)
    assert not np.allclose(build_classifier(checkpoint_directory, name).embed_images(IMAGES), expected, atol=1e-3)


def test_letterbox_keeps_naflex_images_as_they_are(checkpoint_directory: Path) -> None:
    letterboxed: OpenVocabularyClassifier = build_classifier(checkpoint_directory, "siglip2", is_letterboxed=True)
    native: Float64Array = build_classifier(checkpoint_directory, "siglip2").embed_images(IMAGES)
    np.testing.assert_allclose(letterboxed.embed_images(IMAGES), native, atol=1e-6)


@pytest.mark.parametrize("name", ["clip", "siglip"])
def test_letterbox_applies_to_visual_references(checkpoint_directory: Path, name: str) -> None:
    classifier: OpenVocabularyClassifier = build_classifier(checkpoint_directory, name, is_letterboxed=True)
    prompt: Prompt = Prompt({"image": (VisualQuery((VisualReference(IMAGES[0]),)),)})
    np.testing.assert_allclose(classifier.embed_prompt(prompt), classifier.embed_images(IMAGES[:1]), atol=1e-6)


def test_classifier_needs_a_text_encoder(checkpoint_directory: Path) -> None:
    settings: ClassifierSettings = classifier_settings(EncoderBackend.CLIP, checkpoint_directory / "clip")
    encoder: ImageEncoder = EncoderLoader.load(settings.encoder)
    assert OpenVocabularyClassifier(settings, encoder).embed_texts(CLASS_NAMES).shape == (3, 16)
    with pytest.raises(ValueError, match="needs a text encoder"):
        OpenVocabularyClassifier(settings, replace(encoder, text_encoder=None))


def test_weights_without_safetensors_are_read(checkpoint_directory: Path, tmp_path: Path) -> None:
    shutil.copytree(checkpoint_directory / "clip", tmp_path / "clip")
    (tmp_path / "clip" / "model.safetensors").unlink()
    model: CLIPModel = CLIPModel.from_pretrained(checkpoint_directory / "clip")
    torch.save(model.state_dict(), tmp_path / "clip" / "pytorch_model.bin")
    np.testing.assert_array_equal(
        build_classifier(tmp_path, "clip").embed_images(IMAGES),
        build_classifier(checkpoint_directory, "clip").embed_images(IMAGES),
    )


@pytest.mark.parametrize(("loaded", "replaced", "expected_batch_sizes"), [(1, 3, [3]), (3, 1, [1, 1, 1])])
def test_a_replaced_batch_size_reaches_the_model(
    checkpoint_directory: Path,
    monkeypatch: pytest.MonkeyPatch,
    loaded: int,
    replaced: int,
    expected_batch_sizes: list[int],
) -> None:
    classifier: OpenVocabularyClassifier = build_classifier(checkpoint_directory, "clip", batch_size=loaded)
    expected: Float64Array = classifier.embed_images(IMAGES)
    batch_sizes: list[int] = []
    run_tensors: Callable[[TorchModelRuntime, Mapping[str, torch.Tensor]], dict[str, torch.Tensor]] = (
        TorchModelRuntime.run_tensors
    )

    def recorded(runtime: TorchModelRuntime, inputs: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        batch_sizes.append(len(inputs["pixel_values"]))
        return run_tensors(runtime, inputs)

    monkeypatch.setattr(TorchModelRuntime, "run_tensors", recorded)
    encoder: EncoderSettings = classifier.settings.encoder
    classifier.settings = replace(
        classifier.settings, encoder=replace(encoder, execution=replace(encoder.execution, batch_size=replaced))
    )
    np.testing.assert_allclose(classifier.embed_images(IMAGES), expected, atol=1e-5)
    assert batch_sizes == expected_batch_sizes
    batch_sizes.clear()
    references: Prompt = Prompt(
        {f"image {index}": (VisualQuery((VisualReference(image),)),) for index, image in enumerate(IMAGES)}
    )
    np.testing.assert_allclose(classifier.embed_prompt(references), expected, atol=1e-5)
    assert batch_sizes == expected_batch_sizes


def test_the_model_is_freed_with_its_classifier(checkpoint_directory: Path) -> None:
    settings: ClassifierSettings = classifier_settings(EncoderBackend.CLIP, checkpoint_directory / "clip")
    encoder: ImageEncoder = EncoderLoader.load(settings.encoder)
    classifier: OpenVocabularyClassifier = OpenVocabularyClassifier(settings, encoder)
    classifier.classify(IMAGES[0], Prompt({"image": (VisualQuery((VisualReference(IMAGES[1]),)),)}))
    alive: weakref.ref[ImageEncoder] = weakref.ref(encoder)
    gc.collect()
    gc.disable()
    try:
        del classifier, encoder
        assert alive() is None
    finally:
        gc.enable()


def test_letterbox_shows_images_whole_through_a_smaller_center_crop(checkpoint_directory: Path, tmp_path: Path) -> None:
    shutil.copytree(checkpoint_directory / "clip", tmp_path / "clip")
    image_processor: CLIPImageProcessor = CLIPImageProcessor(
        size={"shortest_edge": 64}, crop_size={"height": 32, "width": 32}
    )
    tokenizer: object = load_reference_model(checkpoint_directory, "clip")[1].tokenizer
    CLIPProcessor(image_processor=image_processor, tokenizer=tokenizer).save_pretrained(tmp_path / "clip")
    # The loader looks for the file transformers wrote before version 5.
    image_processor.save_pretrained(tmp_path / "clip")
    classifier: OpenVocabularyClassifier = build_classifier(tmp_path, "clip", is_letterboxed=True)
    for size in ((90, 30), (40, 40)):
        image: Image.Image = Image.new("RGB", size, (120, 120, 120))
        marked: Image.Image = image.copy()
        marked.paste((255, 0, 0), (0, 0, 9, size[1]))
        assert not np.allclose(classifier.embed_image(image), classifier.embed_image(marked), atol=1e-3)
