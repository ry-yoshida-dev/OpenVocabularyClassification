import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import ClassVar, cast

from image_encoding import ImageEncoder
from PIL import Image


@dataclass(frozen=True)
class SquarePadder:
    """
    Pads images to a square, centered, so a square model input shows the whole image without distortion.

    The processor of the model resizes the square afterwards. Only an image whose square would be longer than
    ``MAXIMUM_SIDE`` is shrunk first, by a whole factor, so that a long, thin image does not take the memory of a square
    of its length; the square stays several times larger than the input of any supported model.

    Attributes
    ----------
    fill_color : tuple[int, int, int]
        RGB color of the padding, e.g. the mean color the model normalizes by, so the padding is zero after
        normalization.
    kept_fraction : float
        Share of the side of the square the processor keeps when it crops the center after resizing, ``1.0`` when it
        keeps all of it. The square is enlarged by its inverse, so that the crop holds the whole image.

    Raises
    ------
    ValueError
        If a channel of ``fill_color`` is outside ``[0, 255]`` or ``kept_fraction`` outside ``(0, 1]``.
    """

    MAXIMUM_SIDE: ClassVar[int] = 4096

    fill_color: tuple[int, int, int]
    kept_fraction: float = 1.0

    def __post_init__(self) -> None:
        if not all(0 <= channel <= 255 for channel in self.fill_color):
            raise ValueError(f"fill_color channels must be in [0, 255]. got {self.fill_color}")
        if not 0.0 < self.kept_fraction <= 1.0:
            raise ValueError(f"kept_fraction must be in (0, 1]. got {self.kept_fraction}")

    @classmethod
    def from_encoder(cls, encoder: ImageEncoder) -> "SquarePadder":
        """
        Make the padder that suits the preprocessing of an encoder.

        Parameters
        ----------
        encoder : ImageEncoder
            Encoder whose image processor resizes the squares.

        Returns
        -------
        SquarePadder
            Padder with the mean color of the image processor, and room for what its center crop cuts off.

        Raises
        ------
        TypeError
            If the image processor has no RGB mean color.
        """
        values: Mapping[str, object] = encoder.image_processor.to_dict()
        return cls(fill_color=cls._mean_color(values), kept_fraction=cls._kept_fraction(values))

    def apply(self, image: Image.Image) -> Image.Image:
        """
        Pad an RGB image to a square.

        Parameters
        ----------
        image : Image.Image
            RGB image.

        Returns
        -------
        Image.Image
            The image, shrunk if its square is longer than ``MAXIMUM_SIDE``, centered on a square of ``fill_color``; the
            image itself when it needs neither.
        """
        side: int = self._square_side(image)
        if side > self.MAXIMUM_SIDE:
            image = image.reduce(math.ceil(side / self.MAXIMUM_SIDE))
            side = self._square_side(image)
        if image.size == (side, side):
            return image
        square: Image.Image = Image.new("RGB", (side, side), self.fill_color)
        square.paste(image, ((side - image.width) // 2, (side - image.height) // 2))
        return square

    def _square_side(self, image: Image.Image) -> int:
        return math.ceil(max(image.size) / self.kept_fraction)

    @staticmethod
    def _mean_color(processor_values: Mapping[str, object]) -> tuple[int, int, int]:
        image_mean: object = processor_values.get("image_mean")
        means: list[object] = (
            list(cast(Sequence[object], image_mean)) if isinstance(image_mean, list | tuple) else [image_mean] * 3
        )
        channel_means: list[float] = [float(mean) for mean in means if isinstance(mean, float | int)]
        if len(channel_means) != 3 or len(means) != 3:
            raise TypeError(f"the image processor has no RGB image_mean. got {image_mean!r}")
        red, green, blue = (round(min(max(mean, 0.0), 1.0) * 255.0) for mean in channel_means)
        return red, green, blue

    @classmethod
    def _kept_fraction(cls, processor_values: Mapping[str, object]) -> float:
        if not (processor_values.get("do_resize") and processor_values.get("do_center_crop")):
            return 1.0
        resized_sides: list[int] = cls._sides(processor_values.get("size"))
        cropped_sides: list[int] = cls._sides(processor_values.get("crop_size"))
        if not resized_sides or not cropped_sides:
            return 1.0
        return min(1.0, min(cropped_sides) / min(resized_sides))

    @staticmethod
    def _sides(size: object) -> list[int]:
        if not isinstance(size, Mapping):
            return []
        sides: Mapping[str, object] = cast(Mapping[str, object], size)
        values: list[object] = [sides.get(name) for name in ("shortest_edge", "height", "width")]
        return [value for value in values if isinstance(value, int)]
