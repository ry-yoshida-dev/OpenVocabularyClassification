from dataclasses import dataclass

import torch
from transformers.modeling_outputs import BaseModelOutputWithPooling
from transformers.models.siglip.modeling_siglip import SiglipMultiheadAttentionPoolingHead
from transformers.models.siglip2.modeling_siglip2 import Siglip2MultiheadAttentionPoolingHead

from ...options import ImagePooling
from .uniform_attention_pooling import UniformAttentionPooling


@dataclass(frozen=True, eq=False)
class SiglipVisionTokens:
    """
    Output of a SigLIP vision tower needed by every pooling.

    Attributes
    ----------
    tokens : torch.Tensor
        Patch tokens after the final layer norm, shape (B, P, H).
    attention_pooled : torch.Tensor
        Output of the attention pooling head, the image embedding SigLIP was trained with, shape (B, H).
    patch_mask : torch.Tensor | None
        Whether each token is an image patch rather than padding, shape (B, P); ``None`` when every token is a patch.

    Raises
    ------
    ValueError
        If the shapes do not agree.
    """

    tokens: torch.Tensor
    attention_pooled: torch.Tensor
    patch_mask: torch.Tensor | None

    def __post_init__(self) -> None:
        if self.tokens.ndim != 3:
            raise ValueError(f"tokens must have shape (B, P, H). got {tuple(self.tokens.shape)}")
        if self.attention_pooled.shape != (self.tokens.shape[0], self.tokens.shape[2]):
            raise ValueError(
                f"attention_pooled must have shape {(self.tokens.shape[0], self.tokens.shape[2])}. "
                + f"got {tuple(self.attention_pooled.shape)}"
            )
        if self.patch_mask is not None and self.patch_mask.shape != self.tokens.shape[:2]:
            raise ValueError(
                f"patch_mask must have shape {tuple(self.tokens.shape[:2])}. got {tuple(self.patch_mask.shape)}"
            )

    @classmethod
    def from_output(cls, vision_outputs: object, patch_mask: torch.Tensor | None) -> "SiglipVisionTokens":
        """
        Read the token states and attention-pooled embedding of a vision tower output.

        Parameters
        ----------
        vision_outputs : object
            Output of the vision tower.
        patch_mask : torch.Tensor | None
            Whether each token is an image patch, shape (B, P); ``None`` when every token is a patch.

        Returns
        -------
        SiglipVisionTokens
            Tokens, attention-pooled embeddings and patch mask.

        Raises
        ------
        RuntimeError
            If the output lacks the token states or the pooled embedding.
        """
        if (
            not isinstance(vision_outputs, BaseModelOutputWithPooling)
            or vision_outputs.last_hidden_state is None
            or vision_outputs.pooler_output is None
        ):
            raise RuntimeError(f"unexpected vision tower output: {type(vision_outputs)}")
        return cls(
            tokens=vision_outputs.last_hidden_state,
            attention_pooled=vision_outputs.pooler_output,
            patch_mask=patch_mask,
        )

    def pooled(
        self,
        head: SiglipMultiheadAttentionPoolingHead | Siglip2MultiheadAttentionPoolingHead,
        image_pooling: ImagePooling,
    ) -> torch.Tensor:
        """
        Pool the tokens into image embeddings.

        Parameters
        ----------
        head : SiglipMultiheadAttentionPoolingHead | Siglip2MultiheadAttentionPoolingHead
            Attention pooling head of the vision tower.
        image_pooling : ImagePooling
            ``ATTENTION`` returns the output of the head, as SigLIP was trained; ``PATCH_MEAN`` sends the mean patch
            token through the head with uniform attention weights.

        Returns
        -------
        torch.Tensor
            Image embeddings, shape (B, H).

        Raises
        ------
        ValueError
            If ``image_pooling`` is ``CLASS_TOKEN``, which SigLIP lacks.
        """
        match image_pooling:
            case ImagePooling.ATTENTION:
                return self.attention_pooled
            case ImagePooling.PATCH_MEAN:
                return UniformAttentionPooling.pool(head, self.tokens, self.patch_mask)
            case ImagePooling.CLASS_TOKEN:
                raise ValueError("SigLIP has no class token.")
