from dataclasses import dataclass


@dataclass(frozen=True)
class TextTemplates:
    """
    Sentences placing a text query in context, ensembled into one text embedding (prompt ensembling).

    Every text query is filled into every template, e.g. ``"a photo of a {}."`` turns ``"dog"`` into
    ``"a photo of a dog."``; the L2-normalized embeddings of the filled sentences are averaged and normalized again.
    ``("{}",)`` embeds the text query as it is.

    Attributes
    ----------
    templates : tuple[str, ...]
        Templates with exactly one ``{}`` placeholder each; literal braces are written ``{{`` and ``}}``.

    Raises
    ------
    ValueError
        If there is no template, a template is repeated, is malformed, or does not have exactly one bare ``{}``.
    """

    templates: tuple[str, ...]

    def __post_init__(self) -> None:
        if not self.templates:
            raise ValueError("at least one text template is needed.")
        if len(set(self.templates)) != len(self.templates):
            raise ValueError(f"text templates must be unique. got {list(self.templates)}")
        for template in self.templates:
            self._validate_template(template)

    def __len__(self) -> int:
        return len(self.templates)

    def fill(self, text: str) -> tuple[str, ...]:
        """
        Fill a text query into every template.

        Parameters
        ----------
        text : str
            Text query, e.g. ``"dog"``.

        Returns
        -------
        tuple[str, ...]
            One sentence per template, in template order.
        """
        return tuple(template.format(text) for template in self.templates)

    @staticmethod
    def is_valid_template(template: str) -> bool:
        """
        Whether a template would be accepted.

        Parameters
        ----------
        template : str
            Candidate template, e.g. ``"a photo of a {}."``.

        Returns
        -------
        bool
            True when the template has exactly one bare ``{}`` and every other brace is doubled.
        """
        placeholder_count: int = 0
        index: int = 0
        while index < len(template):
            pair: str = template[index : index + 2]
            if pair in ("{{", "}}"):
                index += 2
            elif pair == "{}":
                placeholder_count += 1
                index += 2
            elif template[index] in "{}":
                return False
            else:
                index += 1
        return placeholder_count == 1

    @classmethod
    def _validate_template(cls, template: str) -> None:
        if not cls.is_valid_template(template):
            raise ValueError(
                "text templates need exactly one bare '{}' placeholder, with literal braces written '{{' and '}}'. "
                + f"got {template!r}"
            )
