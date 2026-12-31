import io

import numpy as np
import pytest
from PIL import Image

from aigi.images import (DEGRADATIONS, centre_crop, difference_hash, encode_jpeg, jpeg_quality,
                         prepare_training_image, recompress)
from conftest import picture


@pytest.fixture
def img():
    return picture(np.random.default_rng(0), (500, 460))


@pytest.mark.parametrize("quality", [50, 75, 92, 96, 99])
def test_quality_estimate_recovers_the_setting(img, quality):
    assert abs(jpeg_quality(Image.open(io.BytesIO(encode_jpeg(img, quality)))) - quality) <= 1


def test_png_has_no_jpeg_quality(img):
    assert jpeg_quality(img) is None


def test_crop_copies_pixels_without_resizing(img):
    pixels = np.asarray(img)
    crop = np.asarray(centre_crop(img, 256))
    assert crop.shape == (256, 256, 3)
    top, left = (460 - 256) // 2 // 8 * 8, (500 - 256) // 2 // 8 * 8
    assert np.array_equal(crop, pixels[top:top + 256, left:left + 256])
    assert top % 8 == left % 8 == 0


def test_images_smaller_than_the_crop_are_refused():
    with pytest.raises(ValueError):
        centre_crop(Image.new("RGB", (500, 200)), 256)


def test_versions_differ_only_in_compression(img):
    original = prepare_training_image(img, "original", 256, 96)
    debiased = prepare_training_image(img, "debiased", 256, 96)
    assert np.array_equal(np.asarray(debiased), np.asarray(recompress(original, 96)))
    assert not np.array_equal(np.asarray(debiased), np.asarray(original))


def test_unknown_version_is_refused(img):
    with pytest.raises(ValueError):
        prepare_training_image(img, "debiassed", 256, 96)


@pytest.mark.parametrize("name", ["jpeg50", "noise", "resample"])
def test_degradations_change_pixels_but_repeat_exactly(img, name):
    a, b = DEGRADATIONS[name](img, 3), DEGRADATIONS[name](img, 3)
    assert a.size == img.size
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(img))


def test_hash_matches_copies_and_not_other_pictures(img):
    other = picture(np.random.default_rng(1), (500, 460))
    assert difference_hash(img) == difference_hash(recompress(img, 75).resize((250, 230)))
    assert difference_hash(img) != difference_hash(other)
