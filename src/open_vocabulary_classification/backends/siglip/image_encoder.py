import torch
from transformers import SiglipModel
from transformers.models.siglip.modeling_siglip import SiglipMultiheadAttentionPoolingHead

from ...options import ImagePooling
from .vision_tokens import SiglipVisionTokens


class SiglipImageEncoder(torch.nn.Module):
    """
    Vision tower of a fixed-resolution SigLIP or SigLIP 2 model with the configured pooling.

    Every image has the same patch grid, so the tower takes the pixels only. Only the vision tower is kept, so an
    exported graph carries no text weights.
    """

    def __init__(self, model: SiglipModel, image_pooling: ImagePooling) -> None:
        """
        Parameters
        ----------
        model : SiglipModel
            Loaded dual encoder with an attention pooling head.
        image_pooling : ImagePooling
            ``ATTENTION`` or ``PATCH_MEAN``.
        """
        super().__init__()
        self.vision_model: torch.nn.Module = model.vision_model
        self.head: SiglipMultiheadAttentionPoolingHead = model.vision_model.head
        self._image_pooling: ImagePooling = image_pooling

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        """
        Embed preprocessed images.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Normalized images, shape (B, C, S, S).

        Returns
        -------
        torch.Tensor
            Unnormalized image embeddings, shape (B, D).
        """
        vision_outputs: object = self.vision_model(pixel_values=pixel_values)
        return SiglipVisionTokens.from_output(vision_outputs, patch_mask=None).pooled(self.head, self._image_pooling)
