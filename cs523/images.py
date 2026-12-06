"""Shared RGB geometry and independent test-time corruptions."""

from io import BytesIO
from pathlib import Path

import numpy as np
from PIL import Image, ImageFilter, ImageOps

SIZE = 224
CONDITIONS = ("clean", "jpeg75", "jpeg50", "blur", "downsample")
IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)
CLIP_MEAN = (0.48145466, 0.45782750, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)

PREPROCESSING = {
    "decode": "Pillow, EXIF orientation applied, convert to RGB",
    "geometry": "Pillow bilinear resize, shorter edge 224, then center crop 224 x 224",
    "corruption_order": "after shared geometry and before detector-specific normalization",
    "clean": "unchanged RGB crop",
    "jpeg75": "Pillow JPEG quality 75, 4:2:0, baseline, optimize off",
    "jpeg50": "Pillow JPEG quality 50, 4:2:0, baseline, optimize off",
    "blur": "Pillow GaussianBlur radius 1.5 px (standard deviation)",
    "downsample": "224 -> 112 -> 224, Pillow bilinear both ways",
}


def _center_crop(image):
    width, height = image.size
    short = min(width, height)
    width, height = width * SIZE // short, height * SIZE // short
    image = image.resize((width, height), Image.Resampling.BILINEAR)
    left, top = (width - SIZE) // 2, (height - SIZE) // 2
    return image.crop((left, top, left + SIZE, top + SIZE))


def _corrupt(image, condition):
    if condition == "clean":
        return image
    if condition in ("jpeg75", "jpeg50"):
        with BytesIO() as encoded:
            image.save(
                encoded,
                format="JPEG",
                quality=int(condition[4:]),
                subsampling=2,
                progressive=False,
                optimize=False,
            )
            encoded.seek(0)
            with Image.open(encoded) as compressed:
                return compressed.convert("RGB")
    if condition == "blur":
        return image.filter(ImageFilter.GaussianBlur(radius=1.5))
    if condition == "downsample":
        low = image.resize((SIZE // 2, SIZE // 2), Image.Resampling.BILINEAR)
        return low.resize((SIZE, SIZE), Image.Resampling.BILINEAR)
    raise ValueError(f"Unknown image condition {condition!r}; choose from {CONDITIONS}")


def read_image(path, condition="clean"):
    """Return the independently transformed 224 x 224 x 3 uint8 RGB crop."""
    try:
        with Image.open(path) as source:
            rgb = ImageOps.exif_transpose(source).convert("RGB")
    except (OSError, ValueError) as exc:
        raise ValueError(f"Could not decode image {path}: {exc}") from exc
    return np.asarray(_corrupt(_center_crop(rgb), condition), dtype=np.uint8)


def normalized_chw(rgb, mean, std):
    pixels = rgb.transpose(2, 0, 1).astype(np.float32) / np.float32(255)
    offset = np.asarray(mean, dtype=np.float32)[:, None, None]
    scale = np.asarray(std, dtype=np.float32)[:, None, None]
    return (pixels - offset) / scale


class ImageRows:
    """Load samples in manifest order with one fixed image condition."""

    def __init__(self, rows, data_root, condition, mean=None, std=None):
        if condition not in CONDITIONS:
            raise ValueError(f"Unknown image condition: {condition!r}")
        self.rows = rows
        self.data_root = Path(data_root)
        self.condition = condition
        self.mean = mean
        self.std = std

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, index):
        row = self.rows[index]
        sample_path = Path(row["path"])
        if sample_path.is_absolute() or ".." in sample_path.parts:
            raise ValueError(f"Manifest image path must be relative to the data root: {sample_path}")
        image_path = (self.data_root / sample_path).resolve()
        if not image_path.is_relative_to(self.data_root.resolve()):
            raise ValueError(f"Manifest image path escapes the data root: {sample_path}")
        image = read_image(image_path, self.condition)
        if self.mean is not None:
            image = normalized_chw(image, self.mean, self.std)
        return image, int(row["label"])
