from collections.abc import Callable, Iterable, Iterator, Sequence
from dataclasses import replace
from functools import lru_cache, partial
from itertools import batched
from typing import ClassVar

import numpy as np
import torch
from array_type import Float64Array
from image_encoding import EncoderSettings, ImageEncoder, TextEncoder
from PIL import Image

from .cache import QueryEmbedder
from .image_embedder import ImageEmbedder
from .image_tiler import ImageTiler
from .prompt import EmbeddingLayout, Prompt, TextQuery, TextTemplates, VisualReference
from .results import ClassificationResult
from .scoring import LogitAggregator, PreparedPrompt, ScoreActivation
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
    of the mean color of the model, unless the model keeps the aspect ratio by itself (SigLIP 2 NaFlex). Pixels are
    taken as stored: turn a photo with an Exif orientation upright first, e.g. with ``PIL.ImageOps.exif_transpose``.

    ``embed_images`` returns exactly the embeddings ``classify_images`` scores:
    ``classify_embeddings(embed_images(images, tiler), prompt)`` equals ``classify_images(images, prompt, tiler)`` and
    lets many prompts reuse one pass of the image encoder. With a tiler every image has one embedding per view, shape
    (V, D), and each query keeps its highest logit over the views.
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
            If ``encoder`` embeds no texts, or was loaded from other settings than ``settings.encoder``; only the batch
            size may differ.
        TypeError
            If the image processor of ``encoder`` has no RGB mean color.
        """
        if encoder.text_encoder is None:
            raise ValueError(f"{encoder.settings.weights} embeds images only; classifying needs a text encoder too.")
        self._check_encoder(settings.encoder, encoder.settings)
        self._settings: ClassifierSettings = settings
        self._text_encoder: TextEncoder = encoder.text_encoder
        self._image_embedder: ImageEmbedder = ImageEmbedder(encoder, self.TRANSPARENCY_BACKGROUND)
        # Nothing below holds a bound method of the classifier: such a cycle would keep the model in device memory after
        # the classifier is dropped, until the garbage collector runs.
        self._query_embedder: QueryEmbedder = QueryEmbedder(
            embed_sentences=partial(self._embed_sentences, self._text_encoder),
            embed_references=partial(self._embed_references, self._image_embedder),
            sentence_cache_capacity=self.SENTENCE_CACHE_CAPACITY,
        )
        self._prepared_prompts: Callable[[Prompt, ClassifierSettings], PreparedPrompt] = lru_cache(
            maxsize=self.PROMPT_CACHE_CAPACITY
        )(partial(self._prepare_prompt, self._query_embedder))

    @property
    def settings(self) -> ClassifierSettings:
        """
        Settings of the classifier.

        The templates, aggregation, letterboxing and batch size may be replaced after loading. Everything else
        about the encoder is part of the loaded model, so replacing it raises ``ValueError``.

        Returns
        -------
        ClassifierSettings
            Settings given at construction or replaced since.
        """
        return self._settings

    @settings.setter
    def settings(self, settings: ClassifierSettings) -> None:
        self._check_encoder(settings.encoder, self._settings.encoder)
        self._settings = settings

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

    def classify(self, image: Image.Image, prompt: Prompt, tiler: ImageTiler | None = None) -> ClassificationResult:
        """
        Score the prompt classes for a single image.

        Parameters
        ----------
        image : Image.Image
            Input image.
        prompt : Prompt
            Classes to choose between.
        tiler : ImageTiler | None
            Tiles to classify on top of or instead of the whole image; ``None`` classifies the whole image only.

        Returns
        -------
        ClassificationResult
            Class scores of the image.
        """
        return self.classify_images([image], prompt, tiler)[0]

    def classify_images(
        self, images: Sequence[Image.Image], prompt: Prompt, tiler: ImageTiler | None = None
    ) -> list[ClassificationResult]:
        """
        Score the prompt classes for many images, processed in mini-batches.

        Parameters
        ----------
        images : Sequence[Image.Image]
            Input images of arbitrary size and mode.
        prompt : Prompt
            Classes to choose between.
        tiler : ImageTiler | None
            Tiles to classify on top of or instead of each whole image; every query keeps its highest logit over the
            views. ``None`` classifies the whole images only.

        Returns
        -------
        list[ClassificationResult]
            One result per image, in input order.

        Raises
        ------
        TypeError
            If ``images`` is an iterator.
        ValueError
            If ``images`` is empty or an image has no pixels.
        """
        self._validate_images(images)
        return list(self.iter_classify_images(images, prompt, tiler))

    def iter_classify_images(
        self, images: Iterable[Image.Image], prompt: Prompt, tiler: ImageTiler | None = None
    ) -> Iterator[ClassificationResult]:
        """
        Score the prompt classes for a stream of images, reading one mini-batch at a time.

        Only one mini-batch of images is held at once, so a generator loading images lazily classifies datasets of
        any size in bounded memory. With a tiler, the views of several images fill one mini-batch together. The
        prompt is embedded when the first result is requested.

        Parameters
        ----------
        images : Iterable[Image.Image]
            Input images of arbitrary size and mode; may be a generator.
        prompt : Prompt
            Classes to choose between.
        tiler : ImageTiler | None
            Tiles to classify on top of or instead of each whole image; ``None`` classifies the whole images only.

        Yields
        ------
        ClassificationResult
            Result of each image, in input order; nothing for an empty stream.
        """
        settings: ClassifierSettings = self.settings
        prepared_prompt: PreparedPrompt = self._prepared_prompts(prompt, settings)
        for image_embeddings in self._iter_embedding_batches(images, tiler, settings):
            for embedding_logits in self._logits(image_embeddings, prepared_prompt.embeddings):
                yield self._result(embedding_logits, prepared_prompt)

    def classify_embeddings(self, image_embeddings: Float64Array, prompt: Prompt) -> list[ClassificationResult]:
        """
        Score the prompt classes for images embedded beforehand by ``embed_images``, without running the image encoder.

        Embedding a dataset once and classifying it with many prompts, thresholds or class sets costs one pass of the
        image encoder in total. The embeddings must come from a classifier with the same weights and pooling. View
        embeddings of a tiler, shape (N, V, D), keep the highest logit of each prompt embedding over the views of an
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

    def embed_image(self, image: Image.Image, tiler: ImageTiler | None = None) -> Float64Array:
        """
        Embed a single image into the joint image-text space.

        Parameters
        ----------
        image : Image.Image
            Input image.
        tiler : ImageTiler | None
            Views to embed; ``None`` embeds the whole image only.

        Returns
        -------
        Float64Array
            L2-normalized embedding, shape (D,), or one per view, shape (V, D), with a tiler.
        """
        image_embedding: Float64Array = self.embed_images([image], tiler)[0]
        return image_embedding

    def embed_images(self, images: Sequence[Image.Image], tiler: ImageTiler | None = None) -> Float64Array:
        """
        Embed many images into the joint image-text space, processed in mini-batches.

        The embeddings are those scored against the prompt queries, so dot products
        compare images with each other (``embed_images``) or with text (``embed_texts``) in the space the classifier
        uses, and ``classify_embeddings`` classifies them later.

        Parameters
        ----------
        images : Sequence[Image.Image]
            Input images of arbitrary size and mode.
        tiler : ImageTiler | None
            Views to embed of every image; ``None`` embeds the whole images only.

        Returns
        -------
        Float64Array
            L2-normalized embeddings in input order, shape (N, D), or (N, V, D) with the views of ``tiler`` in the
            order of ``ImageTiler.views``.

        Raises
        ------
        TypeError
            If ``images`` is an iterator.
        ValueError
            If ``images`` is empty or an image has no pixels.
        """
        self._validate_images(images)
        image_embeddings: Float64Array = np.concatenate(
            list(self._iter_embedding_batches(images, tiler, self.settings))
        )
        return image_embeddings

    def iter_embed_images(
        self, images: Iterable[Image.Image], tiler: ImageTiler | None = None
    ) -> Iterator[Float64Array]:
        """
        Embed a stream of images, reading one mini-batch at a time.

        Parameters
        ----------
        images : Iterable[Image.Image]
            Input images of arbitrary size and mode; may be a generator.
        tiler : ImageTiler | None
            Views to embed of every image; ``None`` embeds the whole images only.

        Yields
        ------
        Float64Array
            L2-normalized embedding of each image, shape (D,), or (V, D) with a tiler, in input order; nothing for
            an empty stream.
        """
        for image_embeddings in self._iter_embedding_batches(images, tiler, self.settings):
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
        TypeError
            If ``texts`` is one string, whose characters would be embedded one by one.
        ValueError
            If ``texts`` is empty, or a text is blank or longer than the text model reads.
        """
        if isinstance(texts, str):
            raise TypeError(f"texts must be a sequence of strings. got the string {texts!r}")
        stripped_texts: list[str] = [TextQuery(text).text for text in texts]
        if not stripped_texts:
            raise ValueError("texts must contain at least one text.")
        return self._to_array(
            self._query_embedder.embed_texts(stripped_texts, TextTemplates(self.settings.text_templates))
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
        self, images: Iterable[Image.Image], tiler: ImageTiler | None, settings: ClassifierSettings
    ) -> Iterator[Float64Array]:
        batch_size: int = settings.encoder.execution.batch_size
        if tiler is None:
            for mini_batch in batched(images, batch_size):
                embeddings: Float64Array = self._embed(mini_batch, settings)
                # Released before the next mini-batch is read, or two of them would be held.
                del mini_batch
                yield embeddings
            return
        views: Iterator[Image.Image] = (
            view for image in images for view in tiler.views(self._image_embedder.to_rgb(image))
        )
        # Embeddings of the image whose views the last mini-batch cut in two.
        remainder: Float64Array | None = None
        for mini_batch in batched(views, batch_size):
            embeddings = self._embed(mini_batch, settings)
            del mini_batch
            if remainder is not None:
                embeddings = np.concatenate((remainder, embeddings))
            image_count: int = len(embeddings) // tiler.view_count
            remainder = embeddings[image_count * tiler.view_count :]
            if image_count > 0:
                yield embeddings[: image_count * tiler.view_count].reshape(image_count, tiler.view_count, -1)

    def _embed(self, images: Sequence[Image.Image], settings: ClassifierSettings) -> Float64Array:
        return self._to_array(
            self._image_embedder.embed(
                images, is_letterboxed=settings.is_letterboxed, batch_size=settings.encoder.execution.batch_size
            )
        )

    @classmethod
    def _prepare_prompt(
        cls, query_embedder: QueryEmbedder, prompt: Prompt, settings: ClassifierSettings
    ) -> PreparedPrompt:
        layout: EmbeddingLayout = EmbeddingLayout(prompt, TextTemplates(settings.text_templates), settings.aggregation)
        embeddings: Float64Array = cls._to_array(
            query_embedder.embed(
                layout, is_letterboxed=settings.is_letterboxed, batch_size=settings.encoder.execution.batch_size
            )
        )
        embeddings.setflags(write=False)
        return PreparedPrompt(
            layout=layout,
            aggregator=LogitAggregator(layout.entries, layout.aggregation),
            embeddings=embeddings,
        )

    @staticmethod
    def _embed_references(
        image_embedder: ImageEmbedder, references: Sequence[VisualReference], is_letterboxed: bool, batch_size: int
    ) -> torch.Tensor:
        return image_embedder.embed(
            [reference.image for reference in references], is_letterboxed=is_letterboxed, batch_size=batch_size
        )

    @staticmethod
    def _embed_sentences(text_encoder: TextEncoder, sentences: Sequence[str]) -> torch.Tensor:
        # A query cut to the text positions would be scored as another one, so it is refused.
        return text_encoder.encode_tensors(sentences, is_truncated=False).cpu()

    def _logits(self, image_embeddings: Float64Array, prompt_embeddings: Float64Array) -> Float64Array:
        view_logits: Float64Array = image_embeddings @ prompt_embeddings.T * self.logit_scale + self.logit_bias
        logits: Float64Array = view_logits if view_logits.ndim == 2 else view_logits.max(axis=1)
        logits.setflags(write=False)
        return logits

    def _result(self, embedding_logits: Float64Array, prepared_prompt: PreparedPrompt) -> ClassificationResult:
        return ClassificationResult(
            layout=prepared_prompt.layout,
            embedding_logits=embedding_logits,
            class_scores=prepared_prompt.aggregator.score(
                embedding_logits, ScoreActivation.from_backend(self.settings.encoder.backend)
            ),
        )

    @staticmethod
    def _check_encoder(requested: EncoderSettings, loaded: EncoderSettings) -> None:
        batch_size: int = requested.execution.batch_size
        if requested != replace(loaded, execution=replace(loaded.execution, batch_size=batch_size)):
            raise ValueError(
                "the encoder settings must be those the encoder was loaded with, the batch size aside; "
                + f"load another classifier instead. got {requested} for {loaded}"
            )

    @staticmethod
    def _validate_images(images: Sequence[Image.Image]) -> None:
        # Checking the pixels would use up an iterator, and nothing would be left to embed.
        if isinstance(images, Iterator):
            raise TypeError("images must be a sequence; the iter_ methods take iterators.")
        if not images:
            raise ValueError("images must contain at least one image.")
        # Another sequence may read an image each time it is asked for one; its images are checked by mini-batch.
        if isinstance(images, list | tuple):
            ImageEmbedder.check_pixels(images)

    @staticmethod
    def _to_array(embeddings: torch.Tensor) -> Float64Array:
        return embeddings.numpy().astype(np.float64)
