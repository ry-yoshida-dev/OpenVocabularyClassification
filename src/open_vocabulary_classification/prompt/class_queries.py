from collections.abc import Iterable, Mapping, Sequence
from dataclasses import InitVar, dataclass, field

import numpy as np
from array_type import Int64Array

from .queries import PromptQuery, TextQuery, VisualQuery
from .visual_reference import VisualReference


@dataclass(frozen=True)
class Prompt:
    """
    Classes to choose between, each with the queries the model scores for it.

    Keys are the class names (class id = key order); values are the queries of that class, text phrases, reference
    images or both::

        Prompt({
            "dog": (TextQuery("dog"), TextQuery("puppy")),
            "my mug": (VisualQuery((mug_reference_1, mug_reference_2)),),
        })

    The model scores every query against the image; the classifier settings say how the logits of the queries of a
    class are combined into the class logit, and the highest query of a class is reported as matched. Text and
    visual logits come from different distributions (image-text versus image-image similarity), so check scores on
    real data when mixing them.

    Attributes
    ----------
    class_names : tuple[str, ...]
        Class names in class-id order; surrounding whitespace is stripped.
    queries : tuple[PromptQuery, ...]
        Queries in query-id order, grouped by class.
    query_class_ids : tuple[int, ...]
        Class id of each query, in query-id order.

    Raises
    ------
    TypeError
        If a query is neither a ``TextQuery`` nor a ``VisualQuery``, e.g. a plain string; ``from_texts`` takes those.
    ValueError
        If there is no class, a class name is blank or duplicated, a class has no query, a phrase or visual query
        is given twice (phrases compared ignoring case), or one visual reference is used by two classes.
    """

    class_queries: InitVar[Mapping[str, Sequence[PromptQuery]]]
    class_names: tuple[str, ...] = field(init=False)
    queries: tuple[PromptQuery, ...] = field(init=False)
    query_class_ids: tuple[int, ...] = field(init=False)

    def __post_init__(self, class_queries: Mapping[str, Sequence[PromptQuery]]) -> None:
        if not class_queries:
            raise ValueError("a prompt needs at least one class.")
        # A dictionary keeps the order and finds a repeated name among thousands of classes at once.
        class_names: dict[str, None] = {}
        queries: list[PromptQuery] = []
        query_class_ids: list[int] = []
        for class_name, queries_of_class in class_queries.items():
            stripped_name: str = class_name.strip()
            if not stripped_name:
                raise ValueError(f"class names must not be blank. got {list(class_queries)}")
            if stripped_name in class_names:
                raise ValueError(f"class names must be unique. got {list(class_queries)}")
            if not queries_of_class:
                raise ValueError(f"{stripped_name!r} needs at least one query.")
            query_class_ids.extend([len(class_names)] * len(queries_of_class))
            class_names[stripped_name] = None
            queries.extend(queries_of_class)
        self._validate_query_types(queries)
        self._validate_distinct_queries(queries, query_class_ids)
        object.__setattr__(self, "class_names", tuple(class_names))
        object.__setattr__(self, "queries", tuple(queries))
        object.__setattr__(self, "query_class_ids", tuple(query_class_ids))

    @classmethod
    def from_texts(cls, class_texts: Mapping[str, Sequence[str]]) -> "Prompt":
        """
        Build a prompt querying every class by text phrases only.

        Parameters
        ----------
        class_texts : Mapping[str, Sequence[str]]
            Phrases of each class keyed by class name, e.g. ``{"dog": ("dog", "puppy"), "cat": ("cat",)}``.

        Returns
        -------
        Prompt
            One ``TextQuery`` per phrase.

        Raises
        ------
        TypeError
            If the phrases of a class are one string, whose characters would become phrases.
        """
        for class_name, texts in class_texts.items():
            if isinstance(texts, str):
                raise TypeError(f"the phrases of {class_name!r} must be a sequence of strings. got {texts!r}")
        return cls({class_name: tuple(TextQuery(text) for text in texts) for class_name, texts in class_texts.items()})

    @classmethod
    def from_class_names(cls, class_names: Iterable[str]) -> "Prompt":
        """
        Build a prompt querying every class by its own name.

        Parameters
        ----------
        class_names : Iterable[str]
            Class names in class-id order, e.g. ``("cat", "dog")`` or the lines of a file.

        Returns
        -------
        Prompt
            One ``TextQuery`` per class, reading the class name.

        Raises
        ------
        TypeError
            If ``class_names`` is one string, whose characters would become classes.
        ValueError
            If there is no class, or a class name is blank or duplicated.
        """
        if isinstance(class_names, str):
            raise TypeError(f"class_names must be several strings. got the string {class_names!r}")
        # Building the mapping would drop a repeated name and shift the ids of the classes after it.
        names: list[str] = list(class_names)
        if len(set(names)) != len(names):
            raise ValueError(f"class names must be unique. got {names}")
        return cls.from_texts({name: (name,) for name in names})

    @property
    def class_query_ids(self) -> tuple[Int64Array, ...]:
        """
        Queries of every class.

        Returns
        -------
        tuple[Int64Array, ...]
            Query ids of each class in class-id order, each indexing ``queries``.
        """
        query_class_ids: Int64Array = np.array(self.query_class_ids, dtype=np.int64)
        return tuple(np.flatnonzero(query_class_ids == class_id) for class_id in range(len(self.class_names)))

    @staticmethod
    def _validate_query_types(queries: Sequence[object]) -> None:
        # A query of another type would be left out of the embeddings, and shift the scores of the classes after it.
        for query in queries:
            if not isinstance(query, TextQuery | VisualQuery):
                raise TypeError(f"queries must be TextQuery or VisualQuery. got {query!r}")

    @staticmethod
    def _validate_distinct_queries(queries: Sequence[PromptQuery], query_class_ids: Sequence[int]) -> None:
        folded_texts: set[str] = set()
        visual_queries: set[VisualQuery] = set()
        reference_class_ids: dict[VisualReference, int] = {}
        for query, class_id in zip(queries, query_class_ids, strict=True):
            match query:
                case TextQuery(text=text):
                    if text.casefold() in folded_texts:
                        raise ValueError(f"text query {text!r} is given more than once.")
                    folded_texts.add(text.casefold())
                case VisualQuery(references=references):
                    if query in visual_queries:
                        raise ValueError("a visual query is given more than once.")
                    visual_queries.add(query)
                    for reference in references:
                        if reference_class_ids.setdefault(reference, class_id) != class_id:
                            raise ValueError("a visual reference must belong to only one class.")
