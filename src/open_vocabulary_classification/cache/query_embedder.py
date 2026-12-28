from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from weakref import WeakKeyDictionary

import torch

from ..prompt import EmbeddingLayout, TextTemplates, VisualQuery, VisualReference
from .least_recently_used import LeastRecentlyUsedMapping
from .per_key import EmbeddingCache


@dataclass
class QueryEmbedder:
    """
    Builds the embeddings of a prompt from embeddings cached per sentence and per reference.

    Every cell of the layout is a normalized sentence embedding or a visual query averaging the normalized embeddings
    of its references; every ``EMBEDDING`` step of the layout then averages its groups and normalizes again. Prompts
    sharing sentences or references reuse the cached embeddings, whatever the templates and aggregation. The sentences
    used least recently are dropped first; reference embeddings are held weakly, so they are dropped together with their
    reference, and are kept apart by whether the reference was letterboxed. Every cached embedding owns its storage, so
    evicting it frees its memory. Both caches are thread-safe.

    Attributes
    ----------
    embed_sentences : Callable[[Sequence[str]], torch.Tensor]
        Computes the text embedding of each sentence, shape (S, D).
    embed_references : Callable[[Sequence[VisualReference], bool, int], torch.Tensor]
        Computes the image embedding of each reference, shape (R, D), letterboxed if the second argument is True and in
        mini-batches of the third.
    sentence_cache_capacity : int
        Maximum number of sentences whose embeddings are kept.
    """

    embed_sentences: Callable[[Sequence[str]], torch.Tensor]
    embed_references: Callable[[Sequence[VisualReference], bool, int], torch.Tensor]
    sentence_cache_capacity: int
    _sentences: EmbeddingCache[str, torch.Tensor] = field(init=False, repr=False)
    _references: dict[bool, EmbeddingCache[VisualReference, torch.Tensor]] = field(init=False, repr=False)

    def __post_init__(self) -> None:
        self._sentences = EmbeddingCache(LeastRecentlyUsedMapping[str, torch.Tensor](self.sentence_cache_capacity))
        self._references = {
            is_letterboxed: EmbeddingCache(WeakKeyDictionary[VisualReference, torch.Tensor]())
            for is_letterboxed in (False, True)
        }

    def embed(self, layout: EmbeddingLayout, *, is_letterboxed: bool, batch_size: int) -> torch.Tensor:
        """
        Every embedding of a prompt layout.

        Parameters
        ----------
        layout : EmbeddingLayout
            Embeddings of a prompt with text queries, visual queries or both.
        is_letterboxed : bool
            Whether visual references are padded to squares, as the images they are compared with.
        batch_size : int
            Visual references per forward pass; those of all queries share mini-batches.

        Returns
        -------
        torch.Tensor
            L2-normalized float32 embeddings in embedding-id order, shape (E, D).
        """
        sentences: list[str] = [cell for cell in layout.cells if isinstance(cell, str)]
        embedding_of_sentence: dict[str, torch.Tensor] = dict(
            zip(sentences, self._sentence_embeddings(sentences), strict=True)
        )
        references: list[VisualReference] = [
            reference for cell in layout.cells if isinstance(cell, VisualQuery) for reference in cell.references
        ]
        embedding_of_reference: dict[VisualReference, torch.Tensor] = dict(
            zip(references, self._reference_embeddings(references, is_letterboxed, batch_size), strict=True)
        )
        embeddings: torch.Tensor = torch.stack(
            [
                embedding_of_sentence[cell]
                if isinstance(cell, str)
                else self._mean_direction([embedding_of_reference[reference] for reference in cell.references])
                for cell in layout.cells
            ]
        )
        for group_ids in layout.embedding_group_ids:
            group_index: torch.Tensor = torch.tensor(group_ids, dtype=torch.int64, device=embeddings.device)
            group_sums: torch.Tensor = embeddings.new_zeros((max(group_ids) + 1, embeddings.shape[1]))
            embeddings = torch.nn.functional.normalize(group_sums.index_add_(0, group_index, embeddings), dim=-1)
        return embeddings

    def embed_texts(self, texts: Sequence[str], text_templates: TextTemplates) -> torch.Tensor:
        """
        Embedding of text queries, ensembled over the templates.

        Parameters
        ----------
        texts : Sequence[str]
            Text queries; repeated sentences are embedded once.
        text_templates : TextTemplates
            Templates every text query is filled into.

        Returns
        -------
        torch.Tensor
            L2-normalized float32 embeddings in input order, shape (T, D).
        """
        sentences: list[str] = [sentence for text in texts for sentence in text_templates.fill(text)]
        sentence_embeddings: torch.Tensor = torch.stack(self._sentence_embeddings(sentences))
        grouped_embeddings: torch.Tensor = sentence_embeddings.reshape(len(texts), len(text_templates), -1)
        return torch.nn.functional.normalize(grouped_embeddings.sum(dim=1), dim=-1)

    def _sentence_embeddings(self, sentences: Sequence[str]) -> list[torch.Tensor]:
        return self._sentences.get(sentences, lambda missing: self._normalized_rows(self.embed_sentences(missing)))

    def _reference_embeddings(
        self, references: Sequence[VisualReference], is_letterboxed: bool, batch_size: int
    ) -> list[torch.Tensor]:
        return self._references[is_letterboxed].get(
            references,
            lambda missing: self._normalized_rows(self.embed_references(missing, is_letterboxed, batch_size)),
        )

    @staticmethod
    def _mean_direction(embeddings: Sequence[torch.Tensor]) -> torch.Tensor:
        return torch.nn.functional.normalize(torch.stack(list(embeddings)).mean(dim=0), dim=-1)

    @staticmethod
    def _normalized_rows(embeddings: torch.Tensor) -> list[torch.Tensor]:
        return [row.clone() for row in torch.nn.functional.normalize(embeddings.float(), dim=-1)]
