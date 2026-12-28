from collections.abc import Sequence
from dataclasses import dataclass, field, replace
from itertools import batched

import torch
from image_container import HighBitDepth, PILImageContainer
from image_encoding import ImageEncoder
from inference_engine import RuntimeSettings
from PIL import Image

from .square_padder import SquarePadder


@dataclass(frozen=True, eq=False)
class ImageEmbedder:
    """
    Turns images of any mode and size into the L2-normalized embeddings a classifier compares with its queries.

    Images to classify, their tiles and visual references all pass through here, so equal pictures get equal
    embeddings.

    Attributes
    ----------
    encoder : ImageEncoder
        Encoder with the image processor of its checkpoint.
    background : tuple[int, int, int]
        RGB color transparent pixels are composited over.
    padder : SquarePadder
        Padding that keeps an image whole through the image processor of ``encoder``.

    Raises
    ------
    TypeError
        If the image processor of ``encoder`` has no RGB mean color.
    """

    encoder: ImageEncoder
    background: tuple[int, int, int]
    padder: SquarePadder = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "padder", SquarePadder.from_encoder(self.encoder))

    def to_rgb(self, image: Image.Image) -> Image.Image:
        """
        Convert an image of any mode to RGB.

        Parameters
        ----------
        image : Image.Image
            Image of any mode.

        Returns
        -------
        Image.Image
            RGB image; the image itself when it is opaque RGB already.

        Raises
        ------
        ValueError
            If the image has no pixels.
        """
        self.check_pixels([image])
        return PILImageContainer.from_pil(image, background=self.background, high_bit_depth=HighBitDepth.STRETCH).value

    @staticmethod
    def check_pixels(images: Sequence[Image.Image]) -> None:
        """
        Refuse images without pixels, before any of them is embedded.

        Parameters
        ----------
        images : Sequence[Image.Image]
            Images of any mode and size.

        Raises
        ------
        ValueError
            If an image has no pixels.
        """
        for image in images:
            if 0 in image.size:
                raise ValueError(f"images must have pixels. got the size {image.size}")

    def embed(self, images: Sequence[Image.Image], *, is_letterboxed: bool, batch_size: int) -> torch.Tensor:
        """
        Embed images in mini-batches, converting and padding only the images of one mini-batch at a time.

        Parameters
        ----------
        images : Sequence[Image.Image]
            Images of any mode and size; at least one.
        is_letterboxed : bool
            Whether images are padded to squares; a model that keeps the aspect ratio by itself never needs it.
        batch_size : int
            Images per forward pass, whatever the batch size the encoder was loaded with.

        Returns
        -------
        torch.Tensor
            L2-normalized float32 embeddings on the CPU, in input order, shape (N, D).

        Raises
        ------
        ValueError
            If an image has no pixels.
        """
        self.check_pixels(images)
        encoder: ImageEncoder = self._encoder_running(batch_size)
        is_padded: bool = is_letterboxed and encoder.is_grid_shared
        embeddings: list[torch.Tensor] = []
        for mini_batch in batched(images, batch_size):
            # No name holds the converted images, so they are freed before those of the next mini-batch are made.
            embeddings.append(
                encoder.encode_tensors(
                    [self.padder.apply(self.to_rgb(image)) if is_padded else self.to_rgb(image) for image in mini_batch]
                ).global_feature.cpu()
            )
        return torch.nn.functional.normalize(torch.cat(embeddings), dim=-1)

    def _encoder_running(self, batch_size: int) -> ImageEncoder:
        execution: RuntimeSettings = self.encoder.settings.execution
        if batch_size == execution.batch_size:
            return self.encoder
        # The encoder splits what it is given by the batch size of its own settings; the copy shares the model.
        return replace(
            self.encoder,
            settings=replace(self.encoder.settings, execution=replace(execution, batch_size=batch_size)),
        )
