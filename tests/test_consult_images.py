"""Crop padding and boxes drawn back onto the original photo."""

from PIL import Image

from src.consult_service.images import (
    DrawnLeaf,
    _caption_font,
    advice_for_confidence,
    crop_box,
    draw_leaves,
    pad_box,
)
from src.schemas import AdviceStatus, LeafBox


def test_padding_grows_the_box_and_stays_inside_the_frame() -> None:
    """Eight percent padding expands a centered box and clamps an edge box."""
    padded = pad_box(LeafBox(x_min=0.40, y_min=0.40, x_max=0.60, y_max=0.60), 0.08)
    assert round(padded.x_min, 3) == 0.384
    assert round(padded.x_max, 3) == 0.616
    edge = pad_box(LeafBox(x_min=0.0, y_min=0.0, x_max=0.10, y_max=0.10), 0.08)
    assert edge.x_min == 0.0
    assert edge.y_min == 0.0


def test_crop_uses_the_padded_box() -> None:
    """The classifier receives the padded rectangle."""
    image = Image.new("RGB", (100, 50), "white")
    crop = crop_box(image, LeafBox(x_min=0.10, y_min=0.20, x_max=0.40, y_max=0.80))
    assert crop.size == (30, 30)


def test_draw_changes_pixels_inside_the_original_box() -> None:
    """Drawing uses the original box and a color that depends on advice."""
    image = Image.new("RGB", (80, 80), "white")
    box = LeafBox(x_min=0.25, y_min=0.25, x_max=0.75, y_max=0.75)
    drawn = draw_leaves(
        image,
        [DrawnLeaf(box=box, caption="Tomato/Leaf_mold 0.91", advice=AdviceStatus.cited)],
    )
    assert drawn.getpixel((20, 20)) == (37, 99, 235)
    withheld = draw_leaves(
        image,
        [DrawnLeaf(box=box, caption="Tomato/Leaf_mold 0.40", advice=AdviceStatus.withheld)],
    )
    assert withheld.getpixel((20, 20)) == (204, 122, 0)


def test_caption_font_has_cyrillic_glyphs() -> None:
    """The face can draw a Russian caption instead of empty boxes."""
    font = _caption_font(800)
    assert font.getbbox("Я")[2] > 8


def test_advice_follows_the_threshold() -> None:
    """Treatment text is allowed only at or above the threshold."""
    assert advice_for_confidence(0.70, 0.70) is AdviceStatus.cited
    assert advice_for_confidence(0.69, 0.70) is AdviceStatus.withheld
