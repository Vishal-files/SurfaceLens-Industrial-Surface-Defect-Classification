"""Identical grayscale resizing and normalization for training and inference."""
import csv
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from .config import IMAGE_SIZE, CLASSES


def preprocess(image, size=IMAGE_SIZE):
    gray = ImageOps.exif_transpose(image).convert("L").resize((size, size), Image.Resampling.LANCZOS)
    x = np.asarray(gray, dtype=np.float32) / 255.0
    # Fixed, dataset-independent normalization; never fit on validation/test.
    return ((x - .5) / .5)[..., None]


def load_manifest(manifest):
    with open(manifest, newline="") as f:
        rows = list(csv.DictReader(f))
    for r in rows:
        r["class_id"] = int(r["class_id"])
        if CLASSES[r["class_id"]] != r["label"]:
            raise ValueError("Manifest label mapping mismatch.")
    if len({r["sha256"] for r in rows}) != len(rows):
        raise ValueError("Repeated image hash in split manifest.")
    return rows


def load_split(root, manifest, split):
    rows = [r for r in load_manifest(manifest) if r["split"] == split]
    if not rows:
        raise ValueError(f"Empty split: {split}")
    xs = []
    for r in rows:
        with Image.open(Path(root) / r["path"]) as im:
            xs.append(preprocess(im))
    return np.stack(xs), np.array([r["class_id"] for r in rows], dtype=np.int64), rows


def augment(batch, rng):
    """Only training: horizontal/vertical flips, 90° rotations, light intensity jitter."""
    out = batch.copy()
    for i in range(len(out)):
        if rng.random() < .5:
            out[i] = out[i, :, ::-1]
        if rng.random() < .5:
            out[i] = out[i, ::-1, :]
        out[i] = np.rot90(out[i], int(rng.integers(4)), axes=(0,1))
        out[i] = np.clip(out[i] * rng.uniform(.9,1.1) + rng.uniform(-.08,.08), -1, 1)
    return out
