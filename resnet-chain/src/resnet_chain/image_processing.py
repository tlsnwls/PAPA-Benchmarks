"""TorchVision-compatible preprocessing implemented with Pillow and NumPy."""

from __future__ import annotations

from io import BytesIO

import numpy as np
from PIL import Image, UnidentifiedImageError


RESIZE_SHORTER_EDGE = 232
CROP_SIZE = 224
MEAN = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)


class InvalidImage(ValueError):
    """Raised when a request body is not a usable RGB image."""


def _resize_shorter_edge(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    if width <= 0 or height <= 0:
        raise InvalidImage("image dimensions must be positive")
    if width < height:
        resized_width = size
        resized_height = int(size * height / width)
    else:
        resized_height = size
        resized_width = int(size * width / height)
    return image.resize(
        (resized_width, resized_height), resample=Image.Resampling.BILINEAR
    )


def _center_crop(image: Image.Image, size: int) -> Image.Image:
    width, height = image.size
    left = (width - size) // 2
    top = (height - size) // 2
    return image.crop((left, top, left + size, top + size))


def preprocess_image(payload: bytes) -> np.ndarray:
    """Decode and normalize a JPEG/PNG payload into NCHW float32 input."""

    if not payload:
        raise InvalidImage("request body is empty")
    try:
        with Image.open(BytesIO(payload)) as source:
            source.load()
            rgb = source.convert("RGB")
    except (UnidentifiedImageError, OSError, ValueError) as exc:
        raise InvalidImage("request body is not a valid image") from exc

    resized = _resize_shorter_edge(rgb, RESIZE_SHORTER_EDGE)
    cropped = _center_crop(resized, CROP_SIZE)
    array = np.asarray(cropped, dtype=np.float32) / np.float32(255.0)
    array = (array - MEAN) / STD
    chw = np.transpose(array, (2, 0, 1))
    return np.ascontiguousarray(chw[np.newaxis, ...], dtype=np.float32)
