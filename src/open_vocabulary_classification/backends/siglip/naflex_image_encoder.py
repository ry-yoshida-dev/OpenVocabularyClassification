import torch
from transformers import Siglip2Model
from transformers.models.siglip2.modeling_siglip2 import Siglip2MultiheadAttentionPoolingHead

from ...options import ImagePooling
from .vision_tokens import SiglipVisionTokens


class Siglip2NaFlexImageEncoder(torch.nn.Module):
    """
    Vision tower of a SigLIP 2 NaFlex model with the configured pooling.

    Each image has the patch grid closest to its own aspect ratio, padded within a mini-batch; the patch mask keeps
    the padding out of both the attention pooling and the patch mean. The position embeddings are resized per image
    from data-dependent grid sizes, which the ONNX exporter cannot trace, so this tower runs on PyTorch only.
    """

    def __init__(self, model: Siglip2Model, image_pooling: ImagePooling) -> None:
        """
        Parameters
        ----------
        model : Siglip2Model
            Loaded dual encoder with an attention pooling head.
        image_pooling : ImagePooling
            ``ATTENTION`` or ``PATCH_MEAN``.
        """
        super().__init__()
        self.vision_model: torch.nn.Module = model.vision_model
        self.head: Siglip2MultiheadAttentionPoolingHead = model.vision_model.head
        self._image_pooling: ImagePooling = image_pooling

    def forward(
        self, pixel_values: torch.Tensor, pixel_attention_mask: torch.Tensor, spatial_shapes: torch.Tensor
    ) -> torch.Tensor:
        """
        Embed preprocessed images.

        Parameters
        ----------
        pixel_values : torch.Tensor
            Flattened normalized patches, shape (B, P, C * patch_size ** 2).
        pixel_attention_mask : torch.Tensor
            Whether each patch belongs to the image rather than padding, shape (B, P).
        spatial_shapes : torch.Tensor
            Patch grid of each image, shape (B, 2).

        Returns
        -------
        torch.Tensor
            Unnormalized image embeddings, shape (B, D).
        """
        vision_outputs: object = self.vision_model(
            pixel_values=pixel_values, pixel_attention_mask=pixel_attention_mask, spatial_shapes=spatial_shapes
        )
        tokens: SiglipVisionTokens = SiglipVisionTokens.from_output(
            vision_outputs, patch_mask=pixel_attention_mask.bool()
        )
        return tokens.pooled(self.head, self._image_pooling)
