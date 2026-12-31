"""Small synthetic archives with the AIGIBench layout and a deliberate format shortcut."""
import io
import os
import zipfile
import zlib

import numpy as np
import pytest
import yaml
from PIL import Image

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def picture(rng, size, fake=False):
    """Smooth random picture; fakes get a faint checkerboard, like upsampling traces."""
    w, h = size
    small = Image.fromarray(rng.integers(0, 256, (8, 8, 3), dtype=np.uint8))
    a = np.asarray(small.resize((w, h), Image.BICUBIC), dtype=np.int16)
    if fake:
        a = a + (12 * ((np.indices((h, w)).sum(0) % 2) * 2 - 1))[:, :, None]
    return Image.fromarray(np.clip(a, 0, 255).astype(np.uint8))


def write_archive(path, reals, fakes):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with zipfile.ZipFile(path, "w") as z:
        for folder, images in (("0_real", reals), ("1_fake", fakes)):
            for i, (img, options) in enumerate(images):
                buf = io.BytesIO()
                img.save(buf, **options)
                z.writestr(f"set/{folder}/{i}.{options['format'].lower()}", buf.getvalue())


@pytest.fixture
def cfg(tmp_path):
    with open(os.path.join(ROOT, "config.yaml")) as f:
        c = yaml.safe_load(f)
    c["aigibench_dir"] = os.environ.get("AIGIBENCH_DIR", os.path.join(ROOT, c["aigibench_dir"]))
    c["data_dir"], c["out_dir"] = str(tmp_path / "data"), str(tmp_path / "results")
    os.makedirs(c["out_dir"])
    c["data"].update(progan_classes=["chair"], progan_per_class=8, sd_per_class=8, val_sd_per_class=4,
                     test_per_class=6)
    c["train"].update(epochs=1, batch_size=4)
    c["bootstrap_samples"] = 50
    return c


@pytest.fixture
def fake_download():
    """Stands in for the Hugging Face download."""
    def get(split, name, folder):
        rng = np.random.default_rng(zlib.crc32(f"{split}/{name}".encode()))
        png, jpg = {"format": "PNG"}, {"format": "JPEG", "quality": 90}
        if name == "sdv1.4":            # GenImage pattern: JPEG reals of mixed size, some too small, 512 px PNG fakes
            sizes = [(500, 500), (500, 375), (480, 520), (900, 700), (300, 200)] * 8
            reals = [(picture(rng, s), jpg) for s in sizes]
            fakes = [(picture(rng, (512, 512), True), png) for _ in sizes]
        else:
            reals = [(picture(rng, (256, 256)), png) for _ in range(10)]
            fakes = [(picture(rng, (256, 256), True), png) for _ in range(10)]
        path = os.path.join(folder, split, f"{name}.zip")
        write_archive(path, reals, fakes)
        return path
    return get
