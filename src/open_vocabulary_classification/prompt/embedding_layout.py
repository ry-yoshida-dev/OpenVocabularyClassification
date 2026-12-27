from dataclasses import dataclass, field

from ..aggregation import AggregationTiming, PromptAggregation
from .class_queries import Prompt
from .entry_label import EntryLabel
from .queries import TextQuery, VisualQuery
from .text_templates import TextTemplates


@dataclass(frozen=True)
class EmbeddingLayout:
    """
    Embeddings of a prompt the image is compared with, after the aggregation steps at ``EMBEDDING`` timing.

    Every class starts as a table with a row per query and a column per template; a visual query fills one cell.
    The ``EMBEDDING`` steps merge the cells step by step into representative embeddings, e.g. ensembling the
    templates of every prompt; every step averages the normalized embeddings of its groups and normalizes again.
    Entries and cells are ordered by class.

    Attributes
    ----------
    prompt : Prompt
        Prompt with text queries, visual queries or both.
    text_templates : TextTemplates
        Templates every text query is filled into.
    aggregation : PromptAggregation
        Aggregation whose ``EMBEDDING`` steps merge the cells.
    cells : tuple[str | VisualQuery, ...]
        What every cell of the class tables embeds: a text query filled into a template, or a visual query.
    embedding_group_ids : tuple[tuple[int, ...], ...]
        Group of every input of each ``EMBEDDING`` step, in step order; the first step groups the cells.
    entries : tuple[EntryLabel, ...]
        Label of every embedding in embedding-id order, the groups of the last step.
    """

    prompt: Prompt
    text_templates: TextTemplates
    aggregation: PromptAggregation
    cells: tuple[str | VisualQuery, ...] = field(init=False, compare=False)
    embedding_group_ids: tuple[tuple[int, ...], ...] = field(init=False, compare=False)
    entries: tuple[EntryLabel, ...] = field(init=False, compare=False)

    def __post_init__(self) -> None:
        cells: list[str | VisualQuery] = []
        labels: list[EntryLabel] = []
        for query_id, (query, class_id) in enumerate(
            zip(self.prompt.queries, self.prompt.query_class_ids, strict=True)
        ):
            match query:
                case VisualQuery():
                    cells.append(query)
                    labels.append(EntryLabel(class_id, query_id, None))
                case TextQuery(text=text):
                    cells.extend(self.text_templates.fill(text))
                    labels.extend(
                        EntryLabel(class_id, query_id, template) for template in self.text_templates.templates
                    )
        entries: tuple[EntryLabel, ...] = tuple(labels)
        embedding_group_ids: list[tuple[int, ...]] = []
        for step in self.aggregation.steps_at(AggregationTiming.EMBEDDING):
            group_ids, entries = EntryLabel.grouped(entries, step.unit)
            embedding_group_ids.append(group_ids)
        object.__setattr__(self, "cells", tuple(cells))
        object.__setattr__(self, "embedding_group_ids", tuple(embedding_group_ids))
        object.__setattr__(self, "entries", entries)

    def __len__(self) -> int:
        return len(self.entries)
