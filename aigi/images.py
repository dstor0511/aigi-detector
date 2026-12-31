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


def difference_hash(img):
    """64-bit code of which areas are brighter than their right-hand neighbour.

    Similar pictures often share it. The leading letter keeps it a text when read from a CSV file.
    """
    a = np.asarray(img.convert("L").resize((9, 8), Image.BILINEAR), dtype=np.int16)
    bits = "".join("1" if b else "0" for b in (a[:, 1:] > a[:, :-1]).ravel())
    return f"h{int(bits, 2):016x}"


def centre_crop(img, side):
    """Cut the central side x side square, without any resizing.

    The corner is moved to a multiple of 8 because JPEG works in 8 x 8 blocks. A real photo
    that was already a JPEG then keeps its blocks lined up when it is compressed again.
    """
    w, h = img.size
    if min(w, h) < side:
        raise ValueError(f"image of {w} x {h} px is smaller than the {side} px crop")
    left, top = ((w - side) // 2) // 8 * 8, ((h - side) // 2) // 8 * 8
    return img.crop((left, top, left + side, top + side))


def prepare_training_image(img, version, side, quality):
    """Turn a source image into the training image of one data version.

    Both versions hold the same crop of the same image. The debiased one is also saved once as
    JPEG, so real and generated images share their last compression. Both are later stored as
    PNG, so the file on disk never gives the class away.
    """
    crop = centre_crop(img.convert("RGB"), side)
    if version == "debiased":
        return recompress(crop, quality)
    if version == "original":
        return crop
    raise ValueError(f"unknown data version: {version}")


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
