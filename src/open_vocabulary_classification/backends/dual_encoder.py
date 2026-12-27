from collections.abc import Sequence
from typing import ClassVar, cast

import numpy as np
import torch
from array_type import Float64Array
from image_encoding import ImageEncoder, ImageFeatures, TextEncoder
from PIL import Image

from ..cache import QueryEmbeddingStore
from ..classifier import OpenVocabularyClassifier
from ..prompt import EmbeddingLayout, TextTemplates, VisualReference
from ..settings import ClassifierSettings


class DualEncoderClassifier(OpenVocabularyClassifier):
    """
    Base of classifiers backed by an image-text dual encoder, whose image and text encoders embed into one space where
    the scaled cosine similarity (plus a bias for SigLIP) is the logit.

    The encoders are those of ``image_encoding``, so this class serves every runtime alike. Text queries are embedded
    through the text templates and cached per sentence; visual queries are embedded by the image encoder and cached per
    reference.
    """

    TEXT_BATCH_SIZE: ClassVar[int] = 256
    SENTENCE_CACHE_CAPACITY: ClassVar[int] = 16384

    def __init__(self, settings: ClassifierSettings, encoder: ImageEncoder) -> None:
        """
        Parameters
        ----------
        settings : ClassifierSettings
            Pooling, text templates and batching.
        encoder : ImageEncoder
            Image encoder with its text encoder, loaded by ``EncoderLoader`` from ``settings.encoder_settings()``.

        Raises
        ------
        ValueError
            If the settings are for another backend, or ``encoder`` embeds no texts.
        """
        super().__init__(settings)
        if encoder.text_encoder is None:
            raise ValueError(
                f"{encoder.settings.weights.name} embeds images only; classifying needs a text encoder too."
            )
        self._image_encoder: ImageEncoder = encoder
        self._text_encoder: TextEncoder = encoder.text_encoder
        self._fill_color: tuple[int, int, int] = self._read_mean_color()
        self._query_embeddings: QueryEmbeddingStore = QueryEmbeddingStore(
            embed_sentences=self._embed_sentences,
            embed_references=self._embed_references,
            sentence_cache_capacity=self.SENTENCE_CACHE_CAPACITY,
        )

    @property
    def logit_scale(self) -> float:
        """
        Factor turning cosine similarities into logits, read from the model once after loading.

        Returns
        -------
        float
            Exponentiated learned temperature of the model.
        """
        return self._text_encoder.logit_scale

    @property
    def logit_bias(self) -> float:
        """
        Offset added to the scaled cosine similarities, read from the model once after loading.

        Returns
        -------
        float
            Learned bias of the model, ``0.0`` for a model without one.
        """
        return self._text_encoder.logit_bias

    @property
    def _letterbox_fill_color(self) -> tuple[int, int, int]:
        return self._fill_color

    def _embed_mini_batch(self, images: Sequence[Image.Image]) -> Float64Array:
        return self._to_array(self._embed_image_tensor(images))

    def _embed_texts(self, texts: Sequence[str]) -> Float64Array:
        return self._to_array(self._query_embeddings.embed_texts(texts, TextTemplates(self.settings.text_templates)))

    def _embed_layout(self, layout: EmbeddingLayout) -> Float64Array:
        return self._to_array(self._query_embeddings.embed(layout))

    def _embed_image_tensor(self, images: Sequence[Image.Image]) -> torch.Tensor:
        # The global feature of an encoder with a text encoder lies in the joint image-text space.
        features: ImageFeatures[torch.Tensor] = self._image_encoder.encode_tensors(images, batch_size=self.batch_size)
        return torch.nn.functional.normalize(features.global_feature.cpu(), dim=-1)

    def _embed_sentences(self, sentences: Sequence[str]) -> torch.Tensor:
        # A query cut to the text positions would be scored as another one, so it is refused.
        return self._text_encoder.encode_tensors(sentences, is_truncated=False, batch_size=self.TEXT_BATCH_SIZE).cpu()

    def _embed_references(self, references: Sequence[VisualReference]) -> torch.Tensor:
        return self._embed_image_tensor([self._prepare_image(reference.image) for reference in references])

    def _read_mean_color(self) -> tuple[int, int, int]:
        """
        Read the mean color the image processor normalizes by.

        Returns
        -------
        tuple[int, int, int]
            RGB mean color in ``[0, 255]``.

        Raises
        ------
        TypeError
            If the image processor has no per-channel or single mean.
        """
        image_mean: object = getattr(self._image_encoder.image_processor, "image_mean", None)
        means: list[object] = (
            list(cast(Sequence[object], image_mean)) if isinstance(image_mean, list | tuple) else [image_mean] * 3
        )
        channel_means: list[float] = [float(mean) for mean in means if isinstance(mean, float | int)]
        if len(channel_means) != 3 or len(means) != 3:
            raise TypeError(f"the image processor has no RGB image_mean. got {image_mean!r}")
        red, green, blue = (round(min(max(mean, 0.0), 1.0) * self.MAX_CHANNEL_VALUE) for mean in channel_means)
        return red, green, blue

    @staticmethod
    def _to_array(tensor: torch.Tensor) -> Float64Array:
        return tensor.numpy().astype(np.float64)
