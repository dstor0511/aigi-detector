"""Download AIGIBench archives, sample them and write the prepared data.

Layout written under `data_dir`:
    train/original, train/debiased, val/original, val/debiased, test/<set>
each with 0_real and 1_fake, plus manifest.csv with the source of every image.
"""
import hashlib
import io
import os
import random
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image, ImageFile

from .images import jpeg_quality, prepare_training_image, size_in_range

Image.MAX_IMAGE_PIXELS = None
ImageFile.LOAD_TRUNCATED_IMAGES = True      # same setting as AIGIBench
IMG_EXT = (".png", ".jpg", ".jpeg", ".bmp", ".webp", ".tif", ".tiff")
CLASS_DIRS = {"0_real": 0, "1_fake": 1}
DIR_OF = {0: "0_real", 1: "1_fake"}
VERSIONS = ("original", "debiased")


def download_archive(split, name, folder):
    from huggingface_hub import hf_hub_download
    return hf_hub_download("HorizonTEL/AIGIBench", f"{split}/{name}.zip",
                           repo_type="dataset", local_dir=folder)


def members_by_class(archive):
    """Image names inside an open zip, grouped by label (0 = real, 1 = fake)."""
    found = {0: [], 1: []}
    for name in archive.namelist():
        parts = name.split("/")
        if "__MACOSX" in parts or parts[-1].startswith("._") or not name.lower().endswith(IMG_EXT):
            continue
        for part in parts[:-1]:
            if part in CLASS_DIRS:
                found[CLASS_DIRS[part]].append(name)
                break
    if not found[0] or not found[1]:
        raise ValueError(f"no 0_real/1_fake images found; first entries: {archive.namelist()[:5]}")
    return {label: sorted(names) for label, names in found.items()}


def sample(names, n, rng):
    return list(names) if len(names) <= n else rng.sample(names, n)


def sample_by_size(archive, names, n, low, high, rng):
    """Up to n random images whose two sides are in [low, high]. Reads headers only."""
    names, kept = list(names), []
    rng.shuffle(names)
    for name in names:
        with archive.open(name) as f, Image.open(f) as img:
            if size_in_range(img.size, low, high):
                kept.append(name)
        if len(kept) == n:
            break
    return kept


def choose_members(archive, n, debias, rng, filter_size):
    """Pick the source images of both versions, with the same count for every version and class.

    With filter_size the debiased version only takes images inside the size range. If too few
    exist, all groups shrink to the smallest one, so that amount of data is never a confound.
    """
    names = members_by_class(archive)
    chosen = {("original", label): sample(names[label], n, rng) for label in (0, 1)}
    for label in (0, 1):
        chosen["debiased", label] = (
            sample_by_size(archive, names[label], n, debias["min_side"], debias["max_side"], rng)
            if filter_size else chosen["original", label])
    count = min(len(v) for v in chosen.values())
    if count == 0:
        raise ValueError("no image fits the debiasing size range")
    return {key: v[:count] for key, v in chosen.items()}


def describe(raw, img):
    """Provenance of one source file, read before any processing."""
    return {"format": img.format, "width": img.size[0], "height": img.size[1],
            "jpeg_quality": jpeg_quality(img) if img.format == "JPEG" else None,
            "kb": len(raw) / 1024, "sha1": hashlib.sha1(raw).hexdigest()}


def prepare_training_archive(zip_path, split, source, n, cfg, rng, filter_size):
    """Write both versions of one training or validation archive; return manifest rows."""
    side, quality = cfg["data"]["short_side"], cfg["debias"]["jpeg_quality"]
    rows, jobs = [], []
    with zipfile.ZipFile(zip_path) as archive:
        chosen = choose_members(archive, n, cfg["debias"], rng, filter_size)
        for (version, label), names in chosen.items():
            folder = os.path.join(cfg["data_dir"], split, version, DIR_OF[label])
            os.makedirs(folder, exist_ok=True)
            jobs += [(version, label, name, os.path.join(folder, f"{source}_{i:05d}.png"))
                     for i, name in enumerate(names)]

        def work(job):
            version, label, name, path = job
            raw = archive.read(name)
            img = Image.open(io.BytesIO(raw))
            row = {"split": split, "version": version, "source": source, "label": label,
                   "member": name, "path": os.path.relpath(path, cfg["data_dir"]), **describe(raw, img)}
            prepare_training_image(img, version, side, quality).save(path)
            return row

        with ThreadPoolExecutor(os.cpu_count()) as pool:
            rows = list(pool.map(work, jobs))
    return rows


def prepare_test_archive(zip_path, name, n, cfg, rng):
    """Copy a sample of a test set byte for byte, so its own format is kept."""
    rows = []
    with zipfile.ZipFile(zip_path) as archive:
        for label, names in members_by_class(archive).items():
            folder = os.path.join(cfg["data_dir"], "test", name, DIR_OF[label])
            os.makedirs(folder, exist_ok=True)
            for i, member in enumerate(sample(names, n, rng)):
                raw = archive.read(member)
                path = os.path.join(folder, f"{i:05d}{os.path.splitext(member)[1].lower()}")
                with open(path, "wb") as f:
                    f.write(raw)
                rows.append({"split": "test", "version": "as stored", "source": name, "label": label,
                             "member": member, "path": os.path.relpath(path, cfg["data_dir"]),
                             **describe(raw, Image.open(io.BytesIO(raw)))})
    return rows


def prepare_all(cfg, get_archive=download_archive):
    """Build every split, one archive at a time. Each zip is deleted once it has been used."""
    d, zips = cfg["data"], os.path.join(cfg["data_dir"], "_zips")
    plan = [("train", c, d["progan_per_class"], False) for c in d["progan_classes"]]
    plan += [("train", "sdv1.4", d["sd_per_class"], True)]
    plan += [("val", c, 10**9, False) for c in d["progan_classes"]]
    plan += [("val", "sdv1.4", d["val_sd_per_class"], True)]
    plan += [("test", t, d["test_per_class"], False) for t in d["test_sets"]]
    rows = []
    for split, name, n, filter_size in plan:
        rng = random.Random(f"{cfg['seed']}/{split}/{name}")     # independent of the order of the plan
        path = get_archive(split, name, zips)
        if split == "test":
            new = prepare_test_archive(path, name, n, cfg, rng)
        else:
            new = prepare_training_archive(path, split, name, n, cfg, rng, filter_size)
        os.remove(path)
        rows += new
        print(f"{split}/{name}: {len(new)} images written")
    manifest = pd.DataFrame(rows)
    check_no_overlap(manifest)
    manifest.to_csv(os.path.join(cfg["data_dir"], "manifest.csv"), index=False)
    return manifest


def check_no_overlap(manifest):
    """Stop if the same file (by content) is in more than one of train, val and test."""
    splits = manifest.groupby("sha1")["split"].nunique()
    if (splits > 1).any():
        raise ValueError(f"{int((splits > 1).sum())} images appear in more than one split")


def audit(manifest):
    """Format, quality and size of the source files by class: where could a shortcut hide?"""
    m = manifest.assign(is_jpeg=manifest["format"].eq("JPEG") * 100.0,
                        jpeg_quality=pd.to_numeric(manifest["jpeg_quality"]),
                        label=manifest["label"].map({0: "real", 1: "fake"}))
    return (m.groupby(["split", "version", "source", "label"])
            .agg(images=("path", "size"), jpeg_percent=("is_jpeg", "mean"),
                 median_quality=("jpeg_quality", "median"), median_width=("width", "median"),
                 median_height=("height", "median"), median_kb=("kb", "median"))
            .round(1).reset_index())


def list_items(folder):
    """[(path, label)] for a folder that holds 0_real and 1_fake."""
    return [(os.path.join(folder, sub, f), label) for sub, label in CLASS_DIRS.items()
            for f in sorted(os.listdir(os.path.join(folder, sub)))]
