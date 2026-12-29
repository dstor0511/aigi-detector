import os

import pandas as pd
import pytest
from PIL import Image

from aigi.data import audit, prepare_all, remove_overlap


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


def test_same_seed_gives_the_same_sample(cfg, fake_download, manifest, tmp_path):
    again = prepare_all({**cfg, "data_dir": str(tmp_path / "again")}, fake_download)
    assert list(again.member) == list(manifest.member)


def test_validation_images_are_never_trained_on(manifest):
    m = manifest[manifest.source == "sdv1.4"]
    train, val = (set(m[m.split == s].sha1) for s in ("train", "val"))
    assert val and not train & val


def test_finished_archives_are_not_downloaded_again(cfg, fake_download, tmp_path):
    store, failed = str(tmp_path / "store"), []

    def interrupted(split, name, folder):
        if split == "val" and not failed:
            failed.append(name)
            raise ConnectionError("session lost")
        return fake_download(split, name, folder)

    with pytest.raises(ConnectionError):
        prepare_all(cfg, interrupted, store)
    calls = []

    def recorded(split, name, folder):
        calls.append(split)
        return fake_download(split, name, folder)

    new_session = {**cfg, "data_dir": str(tmp_path / "new_session")}     # an empty disk
    manifest = prepare_all(new_session, recorded, store)
    assert "train" not in calls
    assert all(os.path.exists(os.path.join(new_session["data_dir"], p)) for p in manifest.path)


def test_overlapping_training_images_are_removed(tmp_path):
    for name in ("a", "b", "c"):
        (tmp_path / name).touch()
    m = pd.DataFrame({"sha1": ["x", "y", "x"], "split": ["train", "train", "test"], "path": ["a", "b", "c"]})
    assert list(remove_overlap(m, str(tmp_path)).path) == ["b", "c"]
    assert not (tmp_path / "a").exists()
