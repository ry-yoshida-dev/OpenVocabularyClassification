import torch
from transformers import CLIPModel, MetaClip2Model
from transformers.modeling_outputs import BaseModelOutputWithPooling


class ClipTextEncoder(torch.nn.Module):
    """
    Text tower of a CLIP-architecture model with its projection into the joint space, as ``get_text_features``.

    Only the text tower and its projection are kept, so an exported graph carries no vision weights.
    """

    def __init__(self, model: CLIPModel | MetaClip2Model) -> None:
        """
        Parameters
        ----------
        model : CLIPModel | MetaClip2Model
            Loaded dual encoder.
        """
        super().__init__()
        self.text_model: torch.nn.Module = model.text_model
        self.text_projection: torch.nn.Linear = model.text_projection

    def forward(self, input_ids: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """
        Embed tokenized sentences.

        Parameters
        ----------
        input_ids : torch.Tensor
            Token ids padded to the text positions, shape (S, L).
        attention_mask : torch.Tensor
            Whether each position is a token rather than padding, shape (S, L).

        Returns
        -------
        torch.Tensor
            Unnormalized text embeddings, shape (S, D).

        Raises
        ------
        RuntimeError
            If the text tower returns no pooled output.
        """
        text_outputs: object = self.text_model(input_ids=input_ids, attention_mask=attention_mask)
        if not isinstance(text_outputs, BaseModelOutputWithPooling) or text_outputs.pooler_output is None:
            raise RuntimeError(f"unexpected text tower output: {type(text_outputs)}")
        embeddings: torch.Tensor = self.text_projection(text_outputs.pooler_output)
        return embeddings
