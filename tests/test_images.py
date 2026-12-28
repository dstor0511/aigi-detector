import io

import numpy as np
import pytest
from PIL import Image

from aigi.images import (DEGRADATIONS, encode_jpeg, jpeg_quality, prepare_training_image, recompress,
                         resize_short_side, size_in_range)
from conftest import picture


@pytest.fixture
def img():
    return picture(np.random.default_rng(0), (500, 460))


@pytest.mark.parametrize("quality", [50, 75, 92, 96, 99])
def test_quality_estimate_recovers_the_setting(img, quality):
    assert abs(jpeg_quality(Image.open(io.BytesIO(encode_jpeg(img, quality)))) - quality) <= 1


def test_png_has_no_jpeg_quality(img):
    assert jpeg_quality(img) is None


def test_resize_keeps_the_shape():
    assert resize_short_side(Image.new("RGB", (512, 1024)), 256).size == (256, 512)
    assert resize_short_side(Image.new("RGB", (1024, 512)), 256).size == (512, 256)


def test_size_range_checks_both_sides():
    assert size_in_range((450, 550), 450, 550)
    assert not size_in_range((500, 375), 450, 550)


def test_debiasing_compresses_first_and_resizes_second(img):
    expected = resize_short_side(recompress(img, 96), 256)
    result = prepare_training_image(img, "debiased", 256, 96)
    assert np.array_equal(np.asarray(result), np.asarray(expected))


def test_original_version_is_only_resized(img):
    result = prepare_training_image(img, "original", 256, 96)
    assert np.array_equal(np.asarray(result), np.asarray(resize_short_side(img, 256)))


def test_unknown_version_is_refused(img):
    with pytest.raises(ValueError):
        prepare_training_image(img, "debiassed", 256, 96)


@pytest.mark.parametrize("name", ["jpeg50", "noise", "resample"])
def test_degradations_change_pixels_but_repeat_exactly(img, name):
    a, b = DEGRADATIONS[name](img, 3), DEGRADATIONS[name](img, 3)
    assert a.size == img.size
    assert np.array_equal(np.asarray(a), np.asarray(b))
    assert not np.array_equal(np.asarray(a), np.asarray(img))
