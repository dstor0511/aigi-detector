"""Download AIGIBench archives, sample them and write the prepared data.

Layout written under `data_dir`:
    train/original, train/debiased, val/original, val/debiased, test/<set>
each with 0_real and 1_fake, plus manifest.csv with the source of every image.
"""
import hashlib
import io
import json
import os
import random
import shutil
import tarfile
import zipfile
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
from PIL import Image, ImageFile

from .images import difference_hash, jpeg_quality, prepare_training_image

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
            if part.strip().lower() in CLASS_DIRS:
                found[CLASS_DIRS[part.strip().lower()]].append(name)
                break
    if not found[0] or not found[1]:
        folders = sorted({os.path.dirname(n) for n in archive.namelist()})[:20]
        raise ValueError(f"found {len(found[0])} real and {len(found[1])} fake images; folders: {folders}")
    return {label: sorted(names) for label, names in found.items()}


def sample(names, n, rng):
    return list(names) if len(names) <= n else rng.sample(names, n)


def sample_large_enough(archive, names, n, side, rng):
    """Up to n random images whose two sides are at least `side`. Reads headers only."""
    names, kept = list(names), []
    rng.shuffle(names)
    for name in names:
        if len(kept) == n:
            break
        with archive.open(name) as f, Image.open(f) as img:
            if min(img.size) >= side:
                kept.append(name)
    return kept


def choose_members(archive, n, n_val, side, rng):
    """{(split, label): names}: equal numbers of real and generated images, none used twice.

    With n_val, that many images per class are held out for validation. If too few images are
    large enough, training and validation shrink in proportion.
    """
    names = members_by_class(archive)
    wanted = n + n_val
    pool = {label: sample_large_enough(archive, names[label], wanted, side, rng) for label in (0, 1)}
    count = min(len(v) for v in pool.values())
    val_count = count * n_val // wanted
    if count == val_count:
        raise ValueError(f"no image is at least {side} px on both sides")
    chosen = {}
    for label, members in pool.items():
        chosen["val", label] = members[:val_count]
        chosen["main", label] = members[val_count:count]
    return chosen


def describe(raw, img):
    """Provenance of one source file, read before any processing."""
    return {"format": img.format, "width": img.size[0], "height": img.size[1],
            "jpeg_quality": jpeg_quality(img) if img.format == "JPEG" else None,
            "kb": len(raw) / 1024, "sha1": hashlib.sha1(raw).hexdigest(),
            "dhash": difference_hash(img)}


def prepare_training_archive(zip_path, split, source, n, cfg, rng, n_val=0):
    """Write both versions of one archive; return one manifest row per image and version."""
    side, quality = cfg["data"]["crop_size"], cfg["debias"]["jpeg_quality"]
    with zipfile.ZipFile(zip_path) as archive:
        available = {label: len(names) for label, names in members_by_class(archive).items()}
        jobs = []
        for (part, label), names in choose_members(archive, n, n_val, side, rng).items():
            part = split if part == "main" else part
            for version in VERSIONS if names else ():
                os.makedirs(os.path.join(cfg["data_dir"], part, version, DIR_OF[label]), exist_ok=True)
            jobs += [(part, label, name, f"{source}_{i:05d}.png") for i, name in enumerate(names)]

        def work(job):
            part, label, name, filename = job
            raw = archive.read(name)
            img = Image.open(io.BytesIO(raw))
            source_info, rows = describe(raw, img), []
            for version in VERSIONS:
                path = os.path.join(part, version, DIR_OF[label], filename)
                prepare_training_image(img, version, side, quality).save(os.path.join(cfg["data_dir"], path))
                rows.append({"split": part, "version": version, "source": source, "label": label,
                             "available": available[label], "member": name, "path": path, **source_info})
            return rows

        with ThreadPoolExecutor(os.cpu_count()) as pool:
            return [row for rows in pool.map(work, jobs) for row in rows]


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
                             "available": len(names), "member": member, "path": os.path.relpath(path, cfg["data_dir"]),
                             **describe(raw, Image.open(io.BytesIO(raw)))})
    return rows


def save_part(key, rows, cfg, store):
    """Record a finished archive, and copy its images to `store` if one is given."""
    folder = os.path.join(cfg["data_dir"], "_parts")
    os.makedirs(folder, exist_ok=True)
    table = os.path.join(folder, f"{key}.csv")
    pd.DataFrame(rows).to_csv(table, index=False)
    if store:
        os.makedirs(store, exist_ok=True)
        local = os.path.join(folder, f"{key}.tar")
        with tarfile.open(local, "w") as tar:
            for name in [r["path"] for r in rows] + [os.path.relpath(table, cfg["data_dir"])]:
                tar.add(os.path.join(cfg["data_dir"], name), arcname=name)
        target = os.path.join(store, f"{key}.tar")
        shutil.copyfile(local, target + ".tmp")
        os.replace(target + ".tmp", target)       # only complete files get the final name
        os.remove(local)


def load_part(key, cfg, store):
    """Rows of an archive that was finished before, restored from `store` if needed."""
    table = os.path.join(cfg["data_dir"], "_parts", f"{key}.csv")
    saved = os.path.join(store, f"{key}.tar") if store else ""
    if not os.path.exists(table) and os.path.exists(saved):
        os.makedirs(cfg["data_dir"], exist_ok=True)
        with tarfile.open(saved) as tar:
            tar.extractall(cfg["data_dir"], filter="data")
    return pd.read_csv(table).to_dict("records") if os.path.exists(table) else None


def recipe(cfg):
    """Short code for the data settings. Data made with other settings is never reused."""
    settings = {"method": "crop-1", "seed": cfg["seed"], "data": cfg["data"], "debias": cfg["debias"]}
    return hashlib.sha1(json.dumps(settings, sort_keys=True).encode()).hexdigest()[:8]


def clear_other_recipe(cfg):
    """Remove prepared images from the local disk if they were made with other settings."""
    marker = os.path.join(cfg["data_dir"], "recipe.txt")
    if os.path.exists(marker):
        with open(marker) as f:
            if f.read() == recipe(cfg):
                return
    for name in ("train", "val", "test", "_parts"):
        shutil.rmtree(os.path.join(cfg["data_dir"], name), ignore_errors=True)
    os.makedirs(cfg["data_dir"], exist_ok=True)
    with open(marker, "w") as f:
        f.write(recipe(cfg))


def prepare_all(cfg, get_archive=download_archive, store=None):
    """Build every split, one archive at a time.

    Each zip is deleted after use. Finished archives are recorded and skipped next time, so an
    error or a lost session never repeats a completed download.
    """
    clear_other_recipe(cfg)
    store = os.path.join(store, f"crops_{recipe(cfg)}") if store else None
    d, zips = cfg["data"], os.path.join(cfg["data_dir"], "_zips")
    plan = [("train", c, d["progan_per_class"]) for c in d["progan_classes"]]
    plan += [("train", "sdv1.4", d["sd_per_class"])]
    plan += [("val", c, 10**9) for c in d["progan_classes"]]
    plan += [("test", t, d["test_per_class"]) for t in d["test_sets"]]
    rows = []
    for split, name, n in plan:
        key = f"{split}_{name}"
        new = load_part(key, cfg, store)
        if new is None:
            rng = random.Random(f"{cfg['seed']}/{split}/{name}")     # independent of the order of the plan
            path = get_archive(split, name, zips)
            if split == "test":
                new = prepare_test_archive(path, name, n, cfg, rng)
            else:
                n_val = d["val_sd_per_class"] if name == "sdv1.4" else 0
                new = prepare_training_archive(path, split, name, n, cfg, rng, n_val)
            save_part(key, new, cfg, store)
            os.remove(path)
            print(f"{split}/{name}: {len(new)} images written", flush=True)
        else:
            print(f"{split}/{name}: {len(new)} images already prepared, skipped", flush=True)
        rows += new
    manifest = remove_overlap(pd.DataFrame(rows), cfg["data_dir"])
    manifest.to_csv(os.path.join(cfg["data_dir"], "manifest.csv"), index=False)
    return manifest


def remove_overlap(manifest, data_dir):
    """Delete training images whose exact file also appears in validation or test data."""
    seen = set(manifest.loc[manifest["split"] != "train", "sha1"])
    overlap = manifest["split"].eq("train") & manifest["sha1"].isin(seen)
    for path in manifest.loc[overlap, "path"]:
        if os.path.exists(os.path.join(data_dir, path)):
            os.remove(os.path.join(data_dir, path))
    print(f"{int(overlap.sum())} training images removed because they are also in validation or test data")
    return manifest[~overlap].reset_index(drop=True)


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
