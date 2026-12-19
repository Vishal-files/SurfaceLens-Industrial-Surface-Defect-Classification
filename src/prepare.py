"""Extract the supplied Kaggle ZIP and build a leakage-resistant stratified split."""
import argparse
import csv
import hashlib
import json
import zipfile
from collections import Counter
from pathlib import Path
import numpy as np
from PIL import Image, ImageOps
from .config import CLASSES, DATA, SPLITS, IMAGE_SIZE, SEED, ARTIFACTS

EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff", ".webp"}


def extract_archive(archive, destination):
    destination = Path(destination).resolve()
    destination.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(archive) as z:
        for member in z.infolist():
            target = (destination / member.filename).resolve()
            if not target.is_relative_to(destination):
                raise ValueError(f"Unsafe archive member: {member.filename}")
        z.extractall(destination)


def label_for(path):
    for parent in path.parents:
        if parent.name in CLASSES:
            return parent.name
    return next((name for name in CLASSES if path.stem.startswith(name + "_")), None)


def scan(root):
    records, seen, duplicates = [], {}, []
    for path in sorted(Path(root).rglob("*")):
        if not path.is_file() or path.suffix.lower() not in EXTENSIONS:
            continue
        label = label_for(path)
        if label is None:
            continue
        with Image.open(path) as im:
            gray = ImageOps.exif_transpose(im).convert("L")
            digest = hashlib.sha256(str(gray.size).encode() + gray.tobytes()).hexdigest()
        rel = path.relative_to(root).as_posix()
        if digest in seen:
            previous = seen[digest]
            if previous["label"] != label:
                raise ValueError(f"Identical image has conflicting labels: {rel}, {previous['path']}")
            duplicates.append({"path": rel, "duplicate_of": previous["path"]})
            continue
        rec = {"path": rel, "label": label, "class_id": CLASSES.index(label), "sha256": digest}
        seen[digest] = rec
        records.append(rec)
    return records, duplicates


def stratified_split(records, seed=SEED):
    """Pool the provided folders, then make a fresh 70/15/15 split per class."""
    rng = np.random.default_rng(seed)
    result = []
    for label in CLASSES:
        items = [r for r in records if r["label"] == label]
        if len(items) < 10:
            raise ValueError(f"Not enough images for {label}: {len(items)}")
        rng.shuffle(items)
        n = len(items)
        n_train, n_val = round(n * .7), round(n * .15)
        for i, row in enumerate(items):
            result.append({**row, "split": "train" if i < n_train else
                           "validation" if i < n_train + n_val else "test"})
    rng.shuffle(result)
    if len({r["sha256"] for r in result}) != len(result):
        raise ValueError("Duplicate image content in manifest.")
    return result


def prepare(data_root=DATA, splits=SPLITS, archive=None, seed=SEED):
    data_root, splits = Path(data_root), Path(splits)
    if archive:
        extract_archive(archive, data_root)
    records, duplicates = scan(data_root)
    rows = stratified_split(records, seed)
    splits.mkdir(parents=True, exist_ok=True)
    manifest = splits / "manifest.csv"
    with manifest.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "class_id", "sha256", "split"])
        writer.writeheader()
        writer.writerows(rows)
    counts = {split: dict(Counter(r["label"] for r in rows if r["split"] == split))
              for split in ("train", "validation", "test")}
    report = {"seed": seed, "strategy": "pooled, class-stratified 70/15/15",
              "images_scanned": len(records) + len(duplicates), "unique_images": len(records),
              "duplicates_removed": len(duplicates), "duplicate_records": duplicates,
              "class_counts": counts, "split_totals": {k: sum(v.values()) for k,v in counts.items()},
              "manifest_sha256": hashlib.sha256(manifest.read_bytes()).hexdigest()}
    (splits / "split_summary.json").write_text(json.dumps(report, indent=2))
    print(json.dumps({k:v for k,v in report.items() if k != "duplicate_records"}, indent=2))
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--zip", type=Path, help="Path to the original Kaggle archive.zip")
    p.add_argument("--data-root", type=Path, default=DATA)
    p.add_argument("--splits", type=Path, default=SPLITS)
    p.add_argument("--seed", type=int, default=SEED)
    a = p.parse_args()
    prepare(a.data_root, a.splits, a.zip, a.seed)

if __name__ == "__main__":
    main()
