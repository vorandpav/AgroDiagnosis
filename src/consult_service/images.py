"""Crop leaves for the classifier and draw boxes on the original photo."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw, ImageFont
from pydantic import BaseModel

from src.schemas import AdviceStatus, LeafBox

_CITED_RGB = (37, 99, 235)
_WITHHELD_RGB = (204, 122, 0)
_PLATE_RGB = (255, 255, 255)
_STROKE = 4
_FONT_PATH = Path(__file__).resolve().parent / "fonts" / "DejaVuSans.ttf"
_fonts: dict[int, ImageFont.FreeTypeFont] = {}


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


def _caption_font(image_width: int) -> ImageFont.FreeTypeFont:
    """Load a Cyrillic face sized to the photo."""
    size = min(32, max(16, image_width // 28))
    cached = _fonts.get(size)
    if cached is not None:
        return cached
    face = ImageFont.truetype(_FONT_PATH, size=size)
    _fonts[size] = face
    return face


def draw_leaves(image: Image.Image, leaves: list[DrawnLeaf]) -> Image.Image:
    """Draw each original box and caption. The source image is not modified."""
    canvas = image.copy()
    draw = ImageDraw.Draw(canvas)
    width, height = canvas.size
    font = _caption_font(width)
    for leaf in leaves:
        color = _CITED_RGB if leaf.advice is AdviceStatus.cited else _WITHHELD_RGB
        left = int(leaf.box.x_min * width)
        upper = int(leaf.box.y_min * height)
        right = int(leaf.box.x_max * width)
        lower = int(leaf.box.y_max * height)
        draw.rectangle((left, upper, right, lower), outline=color, width=_STROKE)
        text_y = max(4, upper - font.size - 8)
        origin = (left + 6, text_y)
        text_box = draw.textbbox(origin, leaf.caption, font=font)
        draw.rectangle(
            (text_box[0] - 4, text_box[1] - 2, text_box[2] + 4, text_box[3] + 2),
            fill=_PLATE_RGB,
        )
        draw.text(origin, leaf.caption, fill=color, font=font)
    return canvas
