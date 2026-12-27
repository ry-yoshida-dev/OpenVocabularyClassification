from collections.abc import Callable, Iterable, Iterator, Sequence
from functools import lru_cache
from itertools import batched
from typing import ClassVar, cast

import numpy as np
import torch
from array_type import Float64Array
from image_container import HighBitDepth, PILImageContainer
from image_encoding import ImageEncoder, TextEncoder
from PIL import Image

from .cache import QueryEmbeddingStore
from .image_tiling import ImageTiling
from .letterbox import Letterbox
from .prompt import EmbeddingLayout, Prompt, TextQuery, TextTemplates, VisualReference
from .results import ClassificationResult
from .scoring import LogitAggregation, PreparedPrompt, ScoreActivation
from .settings import ClassifierSettings


class OpenVocabularyClassifier:
    """
    Open-vocabulary image classifier on the encoders of ``image_encoding``, whatever the model and runtime.

    Images and queries are embedded into one joint space; the logit of an image and an embedding is the cosine
    similarity of their L2-normalized embeddings times ``logit_scale`` plus ``logit_bias``. A text query has one
    embedding per template, and ``settings.aggregation`` merges the embeddings of every class, before or after they are
    compared with the image, into one class logit; the activation of ``settings.backend`` scores the classes.

    Text queries are cached per sentence and visual queries per reference. The embeddings and logit aggregation of the
    ``PROMPT_CACHE_CAPACITY`` prompts used last are kept per prompt and settings, so classifying image after image with
    one prompt embeds it once and scores each image with a few vectorized operations; replacing ``settings`` prepares
    the prompt again.

    Images of any mode are converted to RGB; transparent pixels are composited over ``TRANSPARENCY_BACKGROUND``
    (white) instead of keeping the color hidden under them, and single-channel images of more than 8 bits (16-bit,
    32-bit integer or float) are stretched linearly from their lowest to their highest finite value instead of being
    clipped to 255. With ``settings.is_letterboxed``, every image, tile and visual reference is then padded to a square
    of the mean color of the model, unless the model keeps the aspect ratio by itself (SigLIP 2 NaFlex).

    ``embed_images`` returns exactly the embeddings ``classify_images`` scores:
    ``classify_embeddings(embed_images(images, tiling), prompt)`` equals ``classify_images(images, prompt, tiling)`` and
    lets many prompts reuse one pass of the image encoder. With a tiling every image has one embedding per view, shape
    (V, D), and each query keeps its highest logit over the views.

    Attributes
    ----------
    settings : ClassifierSettings
        Settings of the classifier. The templates, aggregation, letterboxing and batch size may be replaced after
        loading.
    """

    TRANSPARENCY_BACKGROUND: ClassVar[tuple[int, int, int]] = (255, 255, 255)
    UNIT_NORM_TOLERANCE: ClassVar[float] = 1e-3
    PROMPT_CACHE_CAPACITY: ClassVar[int] = 8
    SENTENCE_CACHE_CAPACITY: ClassVar[int] = 16384

    def __init__(self, settings: ClassifierSettings, encoder: ImageEncoder) -> None:
        """
        Parameters
        ----------
        settings : ClassifierSettings
            Settings of the classifier.
        encoder : ImageEncoder
            Image encoder with its text encoder, loaded from ``settings.encoder``.

        Raises
        ------
        ValueError
            If ``encoder`` embeds no texts.
        TypeError
            If the image processor of ``encoder`` has no RGB mean color.
        """
        if encoder.text_encoder is None:
            raise ValueError(f"{encoder.settings.weights} embeds images only; classifying needs a text encoder too.")
        self.settings: ClassifierSettings = settings
        self._image_encoder: ImageEncoder = encoder
        self._text_encoder: TextEncoder = encoder.text_encoder
        self._letterbox: Letterbox = Letterbox(self._mean_color(encoder))
        self._query_embeddings: QueryEmbeddingStore = QueryEmbeddingStore(
            embed_sentences=self._embed_sentences,
            embed_references=self._embed_references,
            sentence_cache_capacity=self.SENTENCE_CACHE_CAPACITY,
        )
        self._prepared_prompts: Callable[[Prompt, ClassifierSettings], PreparedPrompt] = lru_cache(
            maxsize=self.PROMPT_CACHE_CAPACITY
        )(self._prepare_prompt)

    @property
    def logit_scale(self) -> float:
        """
        Factor turning cosine similarities into logits.

        Returns
        -------
        float
            Exponentiated learned temperature of the model.
        """
        return self._text_encoder.logit_scale

    @property
    def logit_bias(self) -> float:
        """
        Offset added to the scaled cosine similarities.

        Returns
        -------
        float
            Learned bias of the model, ``0.0`` for a model without one.
        """
        return self._text_encoder.logit_bias

    def classify(self, image: Image.Image, prompt: Prompt, tiling: ImageTiling | None = None) -> ClassificationResult:
        """
        Score the prompt classes for a single image.

        Parameters
        ----------
        image : Image.Image
            Input image.
        prompt : Prompt
            Classes to choose between.
        tiling : ImageTiling | None
            Tiles to classify on top of or instead of the whole image; ``None`` classifies the whole image only.

        Returns
        -------
        ClassificationResult
            Class scores of the image.
        """
        return self.classify_images([image], prompt, tiling)[0]

    def classify_images(
        self, images: Sequence[Image.Image], prompt: Prompt, tiling: ImageTiling | None = None
    ) -> list[ClassificationResult]:
        """
        Score the prompt classes for many images, processed in mini-batches.

        Parameters
        ----------
        images : Sequence[Image.Image]
            Input images of arbitrary size and mode.
        prompt : Prompt
            Classes to choose between.
        tiling : ImageTiling | None
            Tiles to classify on top of or instead of each whole image; every query keeps its highest logit over the
            views. ``None`` classifies the whole images only.

        Returns
        -------
        list[ClassificationResult]
            One result per image, in input order.

        Raises
        ------
        ValueError
            If ``images`` is empty.
        """
        self._validate_images(images)
        return list(self.iter_classify_images(images, prompt, tiling))

    def iter_classify_images(
        self, images: Iterable[Image.Image], prompt: Prompt, tiling: ImageTiling | None = None
    ) -> Iterator[ClassificationResult]:
        """
        Score the prompt classes for a stream of images, reading one mini-batch at a time.

        Only one mini-batch of images is held at once, so a generator loading images lazily classifies datasets of
        any size in bounded memory. With a tiling, the views of several images fill one mini-batch together. The
        prompt is embedded when the first result is requested.

        Parameters
        ----------
        images : Iterable[Image.Image]
            Input images of arbitrary size and mode; may be a generator.
        prompt : Prompt
            Classes to choose between.
        tiling : ImageTiling | None
            Tiles to classify on top of or instead of each whole image; ``None`` classifies the whole images only.

        Yields
        ------
        ClassificationResult
            Result of each image, in input order; nothing for an empty stream.
        """
        prepared_prompt: PreparedPrompt = self._prepared_prompts(prompt, self.settings)
        for image_embeddings in self._iter_embedding_batches(images, tiling):
            for embedding_logits in self._logits(image_embeddings, prepared_prompt.embeddings):
                yield self._result(embedding_logits, prepared_prompt)

    def classify_embeddings(self, image_embeddings: Float64Array, prompt: Prompt) -> list[ClassificationResult]:
        """
        Score the prompt classes for images embedded beforehand by ``embed_images``, without running the image encoder.

        Embedding a dataset once and classifying it with many prompts, thresholds or class sets costs one pass of the
        image encoder in total. The embeddings must come from a classifier with the same weights and pooling. View
        embeddings of a tiling, shape (N, V, D), keep the highest logit of each prompt embedding over the views of an
        image.

        Parameters
        ----------
        image_embeddings : Float64Array
            L2-normalized image embeddings, shape (N, D), or view embeddings, shape (N, V, D).
        prompt : Prompt
            Classes to choose between.

        Returns
        -------
        list[ClassificationResult]
            One result per image, in input order.

        Raises
        ------
        ValueError
            If the embeddings are not a non-empty (N, D) or (N, V, D) array of finite unit vectors of the query
            dimension.
        """
        if image_embeddings.ndim not in (2, 3) or 0 in image_embeddings.shape[:-1]:
            raise ValueError(
                f"image_embeddings must have shape (N, D) or (N, V, D) with N, V > 0. got {image_embeddings.shape}"
            )
        if not bool(np.isfinite(image_embeddings).all()):
            raise ValueError("image_embeddings must be finite.")
        if not np.allclose(np.linalg.norm(image_embeddings, axis=-1), 1.0, atol=self.UNIT_NORM_TOLERANCE):
            raise ValueError("image_embeddings must be L2-normalized, as embed_images returns them.")
        prepared_prompt: PreparedPrompt = self._prepared_prompts(prompt, self.settings)
        prompt_embeddings: Float64Array = prepared_prompt.embeddings
        if image_embeddings.shape[-1] != prompt_embeddings.shape[1]:
            raise ValueError(
                f"image_embeddings must have dimension {prompt_embeddings.shape[1]}. got {image_embeddings.shape[-1]}"
            )
        return [
            self._result(embedding_logits, prepared_prompt)
            for embedding_logits in self._logits(image_embeddings, prompt_embeddings)
        ]

    def embed_image(self, image: Image.Image, tiling: ImageTiling | None = None) -> Float64Array:
        """
        Embed a single image into the joint image-text space.

        Parameters
        ----------
        image : Image.Image
            Input image.
        tiling : ImageTiling | None
            Views to embed; ``None`` embeds the whole image only.

        Returns
        -------
        Float64Array
            L2-normalized embedding, shape (D,), or one per view, shape (V, D), with a tiling.
        """
        image_embedding: Float64Array = self.embed_images([image], tiling)[0]
        return image_embedding

    def embed_images(self, images: Sequence[Image.Image], tiling: ImageTiling | None = None) -> Float64Array:
        """
        Embed many images into the joint image-text space, processed in mini-batches.

        The embeddings are those scored against the prompt queries, so dot products
        compare images with each other (``embed_images``) or with text (``embed_texts``) in the space the classifier
        uses, and ``classify_embeddings`` classifies them later.

        Parameters
        ----------
        images : Sequence[Image.Image]
            Input images of arbitrary size and mode.
        tiling : ImageTiling | None
            Views to embed of every image; ``None`` embeds the whole images only.

        Returns
        -------
        Float64Array
            L2-normalized embeddings in input order, shape (N, D), or (N, V, D) with the views of ``tiling`` in the
            order of ``ImageTiling.views``.

        Raises
        ------
        ValueError
            If ``images`` is empty.
        """
        self._validate_images(images)
        image_embeddings: Float64Array = np.concatenate(list(self._iter_embedding_batches(images, tiling)))
        return image_embeddings

    def iter_embed_images(
        self, images: Iterable[Image.Image], tiling: ImageTiling | None = None
    ) -> Iterator[Float64Array]:
        """
        Embed a stream of images, reading one mini-batch at a time.

        Parameters
        ----------
        images : Iterable[Image.Image]
            Input images of arbitrary size and mode; may be a generator.
        tiling : ImageTiling | None
            Views to embed of every image; ``None`` embeds the whole images only.

        Yields
        ------
        Float64Array
            L2-normalized embedding of each image, shape (D,), or (V, D) with a tiling, in input order; nothing for
            an empty stream.
        """
        for image_embeddings in self._iter_embedding_batches(images, tiling):
            yield from image_embeddings

    def embed_texts(self, texts: Sequence[str]) -> Float64Array:
        """
        Embed text queries into the joint image-text space, e.g. to search images by text.

        Every text is filled into the text templates and the sentences are ensembled, as a ``TextQuery`` of a prompt is
        by the default aggregation, so ``embed_images(images) @ embed_texts(texts).T`` are the cosine
        similarities a classifier scores then. Embeddings are cached per sentence.

        Parameters
        ----------
        texts : Sequence[str]
            Text queries, e.g. ``("dog", "a red car")``; surrounding whitespace is stripped.

        Returns
        -------
        Float64Array
            L2-normalized embeddings in input order, shape (T, D).

        Raises
        ------
        ValueError
            If ``texts`` is empty, or a text is blank or longer than the text model reads.
        """
        if not texts:
            raise ValueError("texts must contain at least one text.")
        stripped_texts: list[str] = [TextQuery(text).text for text in texts]
        return self._to_array(
            self._query_embeddings.embed_texts(stripped_texts, TextTemplates(self.settings.text_templates))
        )

    def embedding_layout(self, prompt: Prompt) -> EmbeddingLayout:
        """
        Lay out the embeddings of a prompt as ``settings.text_templates`` and ``settings.aggregation`` say.

        Parameters
        ----------
        prompt : Prompt
            Prompt with text queries, visual queries or both.

        Returns
        -------
        EmbeddingLayout
            Embeddings ordered by class, after the ``EMBEDDING`` aggregation steps.
        """
        return self._prepared_prompts(prompt, self.settings).layout

    def embed_prompt(self, prompt: Prompt) -> Float64Array:
        """
        Embed a prompt, text queries through the templates and visual queries as reference averages.

        Parameters
        ----------
        prompt : Prompt
            Prompt with text queries, visual queries or both.

        Returns
        -------
        Float64Array
            Read-only L2-normalized embeddings in the embedding-id order of ``embedding_layout(prompt)``, shape
            (E, D); cached, so embedding the prompt again returns the same array.
        """
        return self._prepared_prompts(prompt, self.settings).embeddings

    def _iter_embedding_batches(
        self, images: Iterable[Image.Image], tiling: ImageTiling | None
    ) -> Iterator[Float64Array]:
        batch_size: int = self.settings.encoder.execution.batch_size
        if tiling is None:
            for mini_batch in batched(images, batch_size):
                yield self._to_array(self._embed_tensors(mini_batch))
            return
        for image_batch in batched(images, max(1, batch_size // tiling.view_count)):
            views: list[Image.Image] = [view for image in image_batch for view in tiling.views(self._to_rgb(image))]
            view_embeddings: torch.Tensor = torch.cat(
                [self._embed_tensors(mini_batch) for mini_batch in batched(views, batch_size)]
            )
            yield self._to_array(view_embeddings).reshape(len(image_batch), tiling.view_count, -1)

    def _prepare_prompt(self, prompt: Prompt, settings: ClassifierSettings) -> PreparedPrompt:
        layout: EmbeddingLayout = EmbeddingLayout(prompt, TextTemplates(settings.text_templates), settings.aggregation)
        embeddings: Float64Array = self._to_array(self._query_embeddings.embed(layout))
        embeddings.setflags(write=False)
        return PreparedPrompt(
            layout=layout,
            aggregation=LogitAggregation(layout.entries, layout.aggregation),
            embeddings=embeddings,
        )

    def _embed_tensors(self, images: Sequence[Image.Image]) -> torch.Tensor:
        embeddings: torch.Tensor = self._image_encoder.encode_tensors(
            [self._prepare_image(image) for image in images]
        ).global_feature
        return torch.nn.functional.normalize(embeddings.cpu(), dim=-1)

    def _embed_references(self, references: Sequence[VisualReference]) -> torch.Tensor:
        return self._embed_tensors([reference.image for reference in references])

    def _embed_sentences(self, sentences: Sequence[str]) -> torch.Tensor:
        # A query cut to the text positions would be scored as another one, so it is refused.
        return self._text_encoder.encode_tensors(sentences, is_truncated=False).cpu()

    def _prepare_image(self, image: Image.Image) -> Image.Image:
        rgb_image: Image.Image = self._to_rgb(image)
        is_padded: bool = self.settings.is_letterboxed and self._image_encoder.is_grid_shared
        return self._letterbox.apply(rgb_image) if is_padded else rgb_image

    def _logits(self, image_embeddings: Float64Array, prompt_embeddings: Float64Array) -> Float64Array:
        view_logits: Float64Array = image_embeddings @ prompt_embeddings.T * self.logit_scale + self.logit_bias
        logits: Float64Array = view_logits if view_logits.ndim == 2 else view_logits.max(axis=1)
        logits.setflags(write=False)
        return logits

    def _result(self, embedding_logits: Float64Array, prepared_prompt: PreparedPrompt) -> ClassificationResult:
        return ClassificationResult(
            layout=prepared_prompt.layout,
            embedding_logits=embedding_logits,
            class_scores=prepared_prompt.aggregation.score(
                embedding_logits, ScoreActivation.of(self.settings.encoder.backend)
            ),
        )

    @staticmethod
    def _validate_images(images: Sequence[Image.Image]) -> None:
        if not images:
            raise ValueError("images must contain at least one image.")

    @classmethod
    def _to_rgb(cls, image: Image.Image) -> Image.Image:
        return PILImageContainer.from_pil(
            image, background=cls.TRANSPARENCY_BACKGROUND, high_bit_depth=HighBitDepth.STRETCH
        ).value

    @staticmethod
    def _to_array(embeddings: torch.Tensor) -> Float64Array:
        return embeddings.numpy().astype(np.float64)

    @staticmethod
    def _mean_color(encoder: ImageEncoder) -> tuple[int, int, int]:
        image_mean: object = getattr(encoder.image_processor, "image_mean", None)
        means: list[object] = (
            list(cast(Sequence[object], image_mean)) if isinstance(image_mean, list | tuple) else [image_mean] * 3
        )
        channel_means: list[float] = [float(mean) for mean in means if isinstance(mean, float | int)]
        if len(channel_means) != 3 or len(means) != 3:
            raise TypeError(f"the image processor has no RGB image_mean. got {image_mean!r}")
        red, green, blue = (round(min(max(mean, 0.0), 1.0) * 255.0) for mean in channel_means)
        return red, green, blue
