import torch
from transformers import CLIPModel, MetaClip2Model
from transformers.modeling_outputs import BaseModelOutputWithPooling

from ...options import ClassifierBackend, ImagePooling


class ClipImageEncoder(torch.nn.Module):
    """
    Vision tower of a CLIP-architecture model with the configured pooling and the projection into the joint space.

    The vision tower prepends a class token to the patch tokens and ends in a layer norm and a linear projection.
    ``CLASS_TOKEN`` projects the normalized class token, as CLIP was trained; ``PATCH_MEAN`` normalizes every patch
    token with the same layer norm and projects their mean. Only the vision tower and its projection are kept, so an
    exported graph carries no text weights.
    """

    def __init__(self, model: CLIPModel | MetaClip2Model, image_pooling: ImagePooling) -> None:
        """
        Parameters
        ----------
        model : CLIPModel | MetaClip2Model
            Loaded dual encoder.
        image_pooling : ImagePooling
            ``CLASS_TOKEN`` or ``PATCH_MEAN``.

        Raises
        ------
        ValueError
            If ``image_pooling`` is not offered by CLIP.
        """
        if image_pooling not in ClassifierBackend.CLIP.supported_image_poolings:
            raise ValueError(f"CLIP offers no {image_pooling} pooling.")
        super().__init__()
        self.vision_model: torch.nn.Module = model.vision_model
        self.post_layernorm: torch.nn.LayerNorm = model.vision_model.post_layernorm
        self.visual_projection: torch.nn.Linear = model.visual_projection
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

        Raises
        ------
        RuntimeError
            If the vision tower returns no token states.
        """
        vision_outputs: object = self.vision_model(pixel_values=pixel_values)
        if not isinstance(vision_outputs, BaseModelOutputWithPooling) or vision_outputs.last_hidden_state is None:
            raise RuntimeError("the vision tower returned no token states.")
        tokens: torch.Tensor = vision_outputs.last_hidden_state
        match self._image_pooling:
            case ImagePooling.CLASS_TOKEN:
                pooled: torch.Tensor = self.post_layernorm(tokens[:, 0])
            case ImagePooling.PATCH_MEAN:
                pooled = self.post_layernorm(tokens[:, 1:]).mean(dim=1)
            case ImagePooling.ATTENTION:
                raise ValueError("CLIP has no attention pooling head.")
        embeddings: torch.Tensor = self.visual_projection(pooled)
        return embeddings
