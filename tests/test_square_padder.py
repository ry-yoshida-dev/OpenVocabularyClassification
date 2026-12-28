import pytest
from PIL import Image

from open_vocabulary_classification import SquarePadder


@pytest.mark.parametrize(("size", "offset"), [((6, 2), (0, 2)), ((2, 6), (2, 0))])
def test_non_square_images_are_centered_on_a_square(size: tuple[int, int], offset: tuple[int, int]) -> None:
    image: Image.Image = Image.new("RGB", size, (200, 100, 50))
    square: Image.Image = SquarePadder((1, 2, 3)).apply(image)
    assert square.size == (6, 6)
    assert square.getpixel(offset) == (200, 100, 50)
    assert square.getpixel((0, 0)) == (1, 2, 3)
    assert square.getpixel((5, 5)) == (1, 2, 3)


def test_square_images_are_returned_unchanged() -> None:
    image: Image.Image = Image.new("RGB", (4, 4))
    assert SquarePadder((0, 0, 0)).apply(image) is image


def test_fill_color_outside_the_channel_range_raises() -> None:
    with pytest.raises(ValueError, match="fill_color"):
        SquarePadder((0, 256, 0))


def test_fraction_outside_the_unit_interval_raises() -> None:
    with pytest.raises(ValueError, match="kept_fraction"):
        SquarePadder((0, 0, 0), kept_fraction=0.0)


@pytest.mark.parametrize("size", [(6, 2), (6, 6)])
def test_the_square_leaves_room_for_the_center_crop(size: tuple[int, int]) -> None:
    square: Image.Image = SquarePadder((1, 2, 3), kept_fraction=0.75).apply(Image.new("RGB", size, (200, 100, 50)))
    assert square.size == (8, 8)
    top: int = (8 - size[1]) // 2
    assert square.crop((1, top, 7, top + size[1])).getcolors() == [(size[0] * size[1], (200, 100, 50))]


@pytest.mark.parametrize("kept_fraction", [1.0, 0.875])
def test_long_images_do_not_take_the_memory_of_a_square_of_their_length(kept_fraction: float) -> None:
    image: Image.Image = Image.new("RGB", (20000, 100), (200, 100, 50))
    square: Image.Image = SquarePadder((1, 2, 3), kept_fraction).apply(image)
    assert square.width == square.height
    assert SquarePadder.MAXIMUM_SIDE // 2 < square.width <= SquarePadder.MAXIMUM_SIDE
    middle: int = square.height // 2
    assert square.getpixel((middle, middle)) == (200, 100, 50)
    assert square.getpixel((middle, 0)) == (1, 2, 3)
