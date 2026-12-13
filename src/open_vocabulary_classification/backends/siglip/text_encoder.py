import torch
from transformers import Siglip2Model, SiglipModel
from transformers.modeling_outputs import BaseModelOutputWithPooling


class SiglipTextEncoder(torch.nn.Module):
    """
    Text tower of a SigLIP or SigLIP 2 model, whose head projects into the joint space, as ``get_text_features``.

    The tower reads the full padded text without an attention mask, as it was trained. Only the text tower is kept,
    so an exported graph carries no vision weights.
    """

    def __init__(self, model: SiglipModel | Siglip2Model) -> None:
        """
        Parameters
        ----------
        model : SiglipModel | Siglip2Model
            Loaded dual encoder.
        """
        super().__init__()
        self.text_model: torch.nn.Module = model.text_model

    def forward(self, input_ids: torch.Tensor) -> torch.Tensor:
        """
        Embed tokenized sentences.

        Parameters
        ----------
        input_ids : torch.Tensor
            Token ids padded to the text positions, shape (S, L).

        Returns
        -------
        torch.Tensor
            Unnormalized text embeddings, shape (S, D).

        Raises
        ------
        RuntimeError
            If the text tower returns no pooled output.
        """
        text_outputs: object = self.text_model(input_ids=input_ids)
        if not isinstance(text_outputs, BaseModelOutputWithPooling) or text_outputs.pooler_output is None:
            raise RuntimeError(f"unexpected text tower output: {type(text_outputs)}")
        return text_outputs.pooler_output
