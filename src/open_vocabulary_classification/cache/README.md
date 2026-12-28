# cache

## Overview

Thread-safe prompt embeddings cached per sentence (a text query filled into one template) and per reference image, so prompts that share them do not recompute them.

## Components

| Component | Description |
| --------- | ----------- |
| [per_key.py](./per_key.py) | `EmbeddingCache`, which keeps one embedding per key for later prompts, thread-safe. |
| [least_recently_used.py](./least_recently_used.py) | `LeastRecentlyUsedMapping`, a mapping bounded to a capacity. |
| [query_embedder.py](./query_embedder.py) | `QueryEmbedder`, which assembles prompt and text embeddings from the caches. |

## Examples

```python
query_embedder = QueryEmbedder(
    embed_sentences=embed_sentences,
    embed_references=embed_references,  # takes the references, whether they are letterboxed, and the batch size
    sentence_cache_capacity=16384,
)
templates = TextTemplates(("a photo of a {}.",))
prompt_embeddings = query_embedder.embed(
    EmbeddingLayout(prompt, templates, PromptAggregation()), is_letterboxed=True, batch_size=16
)
text_embeddings = query_embedder.embed_texts(["dog", "a red car"], templates)
```
