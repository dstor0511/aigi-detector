import os

import pandas as pd
import pytest
from PIL import Image

from aigi.data import audit, check_no_overlap, prepare_all


@pytest.fixture
def manifest(cfg, fake_download):
    return prepare_all(cfg, fake_download)


def test_versions_and_classes_have_equal_counts(manifest):
    counts = manifest[manifest.split == "train"].groupby(["source", "version", "label"]).size()
    assert counts.groupby("source").nunique().eq(1).all()


def test_debiased_diffusion_images_respect_the_size_range(manifest):
    m = manifest[(manifest.source == "sdv1.4") & (manifest.version == "debiased")]
    assert m[["width", "height"]].min().min() >= 450
    assert m[["width", "height"]].max().max() <= 550


def test_prepared_training_files_do_not_reveal_the_class(cfg, manifest):
    for path in manifest[manifest.split == "train"].path:
        with Image.open(os.path.join(cfg["data_dir"], path)) as img:
            assert img.format == "PNG" and min(img.size) == 256


def test_audit_finds_the_planted_format_shortcut(manifest):
    a = audit(manifest).query("split == 'train' and version == 'original' and source == 'sdv1.4'")
    assert a.set_index("label").jpeg_percent.to_dict() == {"real": 100.0, "fake": 0.0}


def test_same_seed_gives_the_same_sample(cfg, fake_download, manifest):
    again = prepare_all(cfg, fake_download)
    assert list(again.member) == list(manifest.member)


def test_overlap_between_splits_is_refused():
    with pytest.raises(ValueError):
        check_no_overlap(pd.DataFrame({"sha1": ["a", "a"], "split": ["train", "test"]}))
