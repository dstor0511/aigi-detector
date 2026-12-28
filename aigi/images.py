"""Pixel-level operations: JPEG encoding, resizing, debiasing and test-time degradations."""
import io

import numpy as np
from PIL import Image

# Standard luminance quantisation table of the JPEG reference encoder (quality 50).
IJG_LUMA_SUM = 3692.0


def encode_jpeg(img, quality):
    """Return the image as JPEG bytes at the given quality."""
    buf = io.BytesIO()
    img.convert("RGB").save(buf, format="JPEG", quality=quality)
    return buf.getvalue()


def recompress(img, quality):
    """Pass an image through JPEG once and return the decoded pixels."""
    return Image.open(io.BytesIO(encode_jpeg(img, quality))).convert("RGB")


def jpeg_quality(img):
    """Estimate JPEG quality from the quantisation table; None if the file is not a JPEG.

    The reference encoder scales one fixed table up or down with quality, so the sum of
    the table is enough to recover the quality setting.
    """
    tables = getattr(img, "quantization", None)
    if not tables:
        return None
    scale = 100.0 * sum(tables[0]) / IJG_LUMA_SUM
    return round((200 - scale) / 2) if scale <= 100 else round(5000 / scale)


def resize_short_side(img, side):
    """Resize so that the shorter side equals `side`, keeping the aspect ratio."""
    w, h = img.size
    if min(w, h) == side:
        return img
    if w <= h:
        size = (side, int(side * h / w))
    else:
        size = (int(side * w / h), side)
    return img.resize(size, Image.BILINEAR)


def size_in_range(size, low, high):
    """True if both sides lie in [low, high]: the size rule of Grommelt et al. (2025)."""
    return all(low <= s <= high for s in size)


def prepare_training_image(img, version, side, quality):
    """Turn a source image into the training image of one data version.

    Order matters. The debiased version is compressed at its source size, so that real and
    generated images carry the same last compression, and only then resized. Both versions
    are later stored as PNG, so the file on disk never gives the class away.
    """
    img = img.convert("RGB")
    if version == "debiased":
        img = recompress(img, quality)
    elif version != "original":
        raise ValueError(f"unknown data version: {version}")
    return resize_short_side(img, side)


# --- AIGIBench degradations (Li et al., 2025). `i` seeds the noise, so it repeats exactly. ---
def degrade_jpeg50(img, i):
    return recompress(img, 50)


def degrade_noise(img, i):
    pixels = np.asarray(img, dtype=np.float32)
    noisy = pixels + np.random.default_rng(i).normal(0, 4, pixels.shape)
    return Image.fromarray(np.clip(noisy, 0, 255).astype(np.uint8))


def degrade_resample(img, i):
    w, h = img.size
    small = img.resize((max(1, w // 2), max(1, h // 2)), Image.NEAREST)
    return small.resize((w, h), Image.BILINEAR)


DEGRADATIONS = {"clean": None, "jpeg50": degrade_jpeg50, "noise": degrade_noise,
                "resample": degrade_resample}
