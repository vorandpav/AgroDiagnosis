"""Crop leaves for the classifier and draw boxes on the original photo."""

from __future__ import annotations

from PIL import Image, ImageDraw
from pydantic import BaseModel

from src.schemas import AdviceStatus, LeafBox

_CITED_RGB = (34, 139, 34)
_WITHHELD_RGB = (204, 122, 0)
_STROKE = 4


class DrawnLeaf(BaseModel):
    """A box and caption painted on the original photo."""

    box: LeafBox
    caption: str
    advice: AdviceStatus


def advice_for_confidence(confidence: float, threshold: float) -> AdviceStatus:
    """Allow cited treatment only when confidence reaches the threshold."""
    if confidence >= threshold:
        return AdviceStatus.cited
    return AdviceStatus.withheld


def pad_box(box: LeafBox, padding: float) -> LeafBox:
    """Expand a box by a fraction of its size and clamp it to the frame."""
    width = box.x_max - box.x_min
    height = box.y_max - box.y_min
    return LeafBox(
        x_min=max(0.0, box.x_min - width * padding),
        y_min=max(0.0, box.y_min - height * padding),
        x_max=min(1.0, box.x_max + width * padding),
        y_max=min(1.0, box.y_max + height * padding),
    )


def crop_box(image: Image.Image, box: LeafBox) -> Image.Image:
    """Return the rectangular crop for a normalized box."""
    width, height = image.size
    left = int(box.x_min * width)
    upper = int(box.y_min * height)
    right = max(int(box.x_max * width), left + 1)
    lower = max(int(box.y_max * height), upper + 1)
    return image.crop((left, upper, right, lower))


def draw_leaves(image: Image.Image, leaves: list[DrawnLeaf]) -> Image.Image:
    """Draw each original box and caption. The source image is not modified."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    for leaf in leaves:
        color = _CITED_RGB if leaf.advice is AdviceStatus.cited else _WITHHELD_RGB
        left = int(leaf.box.x_min * width)
        upper = int(leaf.box.y_min * height)
        right = int(leaf.box.x_max * width)
        lower = int(leaf.box.y_max * height)
        draw.rectangle((left, upper, right, lower), outline=color, width=_STROKE)
        text_y = upper - 14 if upper >= 14 else upper + 2
        draw.text((left + 2, text_y), leaf.caption, fill=color)
    return canvas
