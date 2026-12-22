from collections.abc import Mapping, Sequence
from itertools import batched
from typing import ClassVar, cast

import numpy as np
import torch
from array_type import Float64Array
from inference_engine import Array, GraphRuntime
from PIL import Image
from transformers import BatchEncoding, BatchFeature

from ..cache import QueryEmbeddingStore
from ..classifier import OpenVocabularyClassifier
from ..prompt import EmbeddingLayout, TextTemplates, VisualReference
from ..settings import ClassifierSettings
from .dual_encoder_towers import DualEncoderTowers


class DualEncoderClassifier(OpenVocabularyClassifier):
    """
    Base of classifiers backed by an image-text dual encoder, whose image and text towers embed into one space where
    the scaled cosine similarity (plus a bias for SigLIP) is the logit.

    The towers are ``GraphRuntime`` objects, so this class serves PyTorch and ONNX Runtime alike: the processor turns
    images and sentences into named arrays, and each tower takes the ones its graph declares. Text queries are embedded
    through the text templates and cached per sentence; visual queries are embedded by the image tower and cached per
    reference. Subclasses adapt the sentences to how their family was trained.
    """

    TEXT_BATCH_SIZE: ClassVar[int] = 256
    SENTENCE_CACHE_CAPACITY: ClassVar[int] = 16384

    def __init__(self, settings: ClassifierSettings, towers: DualEncoderTowers) -> None:
        """
        Parameters
        ----------
        settings : ClassifierSettings
            Pooling, text templates and batching; the towers must have been built for them.
        towers : DualEncoderTowers
            Image and text towers ready to run.
        """
        super().__init__(settings)
        self._towers: DualEncoderTowers = towers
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
        return self._towers.logit_scale

    @property
    def logit_bias(self) -> float:
        """
        Offset added to the scaled cosine similarities, read from the model once after loading.

        Returns
        -------
        float
            Learned bias of the model, ``0.0`` for a model without one.
        """
        return self._towers.logit_bias

    @property
    def _letterbox_fill_color(self) -> tuple[int, int, int]:
        return self._fill_color

    def _prepare_sentence(self, sentence: str) -> str:
        """
        Adapt a filled template to how the text tower was trained.

        Parameters
        ----------
        sentence : str
            Filled template.

        Returns
        -------
        str
            Sentence to tokenize; unchanged by default.
        """
        return sentence

    def _embed_mini_batch(self, images: Sequence[Image.Image]) -> Float64Array:
        return self._to_array(self._embed_image_tensor(images))

    def _embed_texts(self, texts: Sequence[str]) -> Float64Array:
        return self._to_array(self._query_embeddings.embed_texts(texts, TextTemplates(self.settings.text_templates)))

    def _embed_layout(self, layout: EmbeddingLayout) -> Float64Array:
        return self._to_array(self._query_embeddings.embed(layout))

    def _embed_image_tensor(self, images: Sequence[Image.Image]) -> torch.Tensor:
        features: BatchFeature = self._towers.processor.image_processor(images=list(images), return_tensors="np")
        image_embeddings: torch.Tensor = self._run_tower(self._towers.image_encoder, features)
        return torch.nn.functional.normalize(image_embeddings, dim=-1)

    def _embed_sentences(self, sentences: Sequence[str]) -> torch.Tensor:
        sentence_embeddings: list[torch.Tensor] = [
            self._run_tower(self._towers.text_encoder, self._tokenize(chunk))
            for chunk in batched(sentences, self.TEXT_BATCH_SIZE)
        ]
        return torch.cat(sentence_embeddings, dim=0)

    def _embed_references(self, references: Sequence[VisualReference]) -> torch.Tensor:
        images: list[Image.Image] = [self._prepare_image(reference.image) for reference in references]
        mini_batches: list[tuple[Image.Image, ...]] = list(batched(images, self.batch_size))
        return torch.cat([self._embed_image_tensor(mini_batch) for mini_batch in mini_batches], dim=0)

    def _tokenize(self, sentences: Sequence[str]) -> BatchEncoding:
        """
        Tokenize sentences padded to the text positions of the model, as the text towers were trained.

        Parameters
        ----------
        sentences : Sequence[str]
            Filled templates, adapted by ``_prepare_sentence`` here.

        Returns
        -------
        BatchEncoding
            ``input_ids`` and ``attention_mask`` as NumPy arrays, shape (S, ``text_token_limit``).

        Raises
        ------
        ValueError
            If a sentence does not fit in ``text_token_limit`` tokens.
        """
        token_limit: int = self._towers.text_token_limit
        prepared: list[str] = [self._prepare_sentence(sentence) for sentence in sentences]
        encoding: BatchEncoding = self._towers.processor.tokenizer(
            prepared, padding="max_length", max_length=token_limit
        )
        token_ids: list[list[int]] = encoding["input_ids"]
        longest_sentence: int = max(range(len(token_ids)), key=lambda index: len(token_ids[index]))
        token_count: int = len(token_ids[longest_sentence])
        if token_count > token_limit:
            raise ValueError(
                f"text queries filled into the templates must fit in {token_limit} tokens. "
                + f"got {token_count} tokens for {sentences[longest_sentence]!r}"
            )
        encoding.convert_to_tensors("np")
        return encoding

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
        image_mean: object = getattr(self._towers.processor.image_processor, "image_mean", None)
        means: list[object] = (
            list(cast(Sequence[object], image_mean)) if isinstance(image_mean, list | tuple) else [image_mean] * 3
        )
        channel_means: list[float] = [float(mean) for mean in means if isinstance(mean, float | int)]
        if len(channel_means) != 3 or len(means) != 3:
            raise TypeError(f"the image processor has no RGB image_mean. got {image_mean!r}")
        red, green, blue = (round(min(max(mean, 0.0), 1.0) * self.MAX_CHANNEL_VALUE) for mean in channel_means)
        return red, green, blue

    @staticmethod
    def _run_tower(tower: GraphRuntime, features: Mapping[str, object]) -> torch.Tensor:
        """
        Run a tower on the arrays it declares out of a processor output.

        Parameters
        ----------
        tower : GraphRuntime
            Image or text tower.
        features : Mapping[str, object]
            Output of the image processor or tokenizer, as NumPy arrays.

        Returns
        -------
        torch.Tensor
            Unnormalized embeddings in float32, shape (B, D).
        """
        arrays: dict[str, Array] = {name: np.asarray(values) for name, values in features.items()}
        outputs: dict[str, Array] = tower.run(tower.select_inputs(arrays))
        return torch.from_numpy(outputs[DualEncoderTowers.EMBEDDING_OUTPUT].astype(np.float32))

    @staticmethod
    def _to_array(tensor: torch.Tensor) -> Float64Array:
        return tensor.float().cpu().numpy().astype(np.float64)
