# -*- coding: utf-8 -*-
"""Build 3-channel dataset layouts for RGB-only / IR-only training (run once on the cloud).

This baseline's ultralytics has a patched `img2label_paths` that derives the label path by
replacing the '/visible/' path segment with '/labels/' (instead of the stock '/images/').
So each modality gets a symlinked folder pair whose image folder is named `visible`:

    data/single/rgb/visible -> ../../Train2000/visible     data/single/rgb/labels -> ../../Train2000/labels
    data/single/ir/visible  -> ../../Train2000/infrared    data/single/ir/labels  -> ../../Train2000/labels
                             ^ named "visible" only to satisfy the label-path rule; it points to infrared

Train/val image lists are derived from the 7-channel full_2000.yaml (same images, same val
split), by basename. Writes:
    data/single/rgb/train.txt, val.txt, rgb.yaml
    data/single/ir/train.txt,  val.txt, ir.yaml

Usage: python setup_single_modality.py [--dry-run]
"""
import argparse
import os
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
FULL_YAML = ROOT / "ultralytics/cfg/datasets/splits/full_2000.yaml"
NAMES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car",
         "ball", "light", "garbage can", "uav", "tricycle"]
IMG_EXT = {".png", ".jpg", ".jpeg"}
LAYOUT = {"rgb": "visible", "ir": "infrared"}
IMG_DIR = "visible"  # must contain '/visible/' for this baseline's img2label_paths


def list_images(entry):
    """Resolve a yaml train/val entry (txt list or directory) to a list of image paths."""
    p = Path(entry)
    if not p.is_absolute():
        p = ROOT / entry
    if p.suffix == ".txt":
        items = [Path(ln.strip()) for ln in p.read_text().splitlines() if ln.strip()]
        items = [x if x.is_absolute() else ROOT / x for x in items]
    else:
        items = [x for x in p.iterdir() if x.is_file() and x.suffix.lower() in IMG_EXT]
    return sorted(items)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--full-yaml", default=str(FULL_YAML),
                    help="override the 7-channel full_2000.yaml (for local tests)")
    args = ap.parse_args()

    cfg = yaml.safe_load(Path(args.full_yaml).read_text())
    train_imgs = list_images(cfg["train"])
    val_imgs = list_images(cfg["val"])
    print(f"7-channel yaml: train={len(train_imgs)} val={len(val_imgs)}")
    missing = [x for x in train_imgs if not x.is_file()]
    if missing:
        raise SystemExit(f"{len(missing)} training images missing, e.g. {missing[:2]}")

    for key, modality in LAYOUT.items():
        base = ROOT / "data/single" / key
        img_link, lbl_link = base / IMG_DIR, base / "labels"
        if not args.dry_run:
            base.mkdir(parents=True, exist_ok=True)
            for stale in ("images",):
                if (base / stale).is_symlink():
                    (base / stale).unlink()
            for link, target in ((img_link, ROOT / "data/Train2000" / modality),
                                 (lbl_link, ROOT / "data/Train2000/labels")):
                if link.is_symlink() or link.exists():
                    if link.resolve() != target.resolve():
                        raise SystemExit(f"{link} exists but points elsewhere")
                else:
                    os.symlink(target, link)
            for cache in base.glob("*.cache"):
                cache.unlink()  # never reuse a cache built from another layout

        # path of the first training image inside the new layout
        sample = Path(f"{base}/{IMG_DIR}/{train_imgs[0].name}")
        probe_label = Path(f"{base}/labels/{Path(train_imgs[0]).stem}.txt")
        if not args.dry_run:
            assert sample.is_file(), f"image link broken: {img_link}"
            assert probe_label.is_file(), f"label link broken: {lbl_link}"
            # the real rule used by this baseline's ultralytics
            from ultralytics.data.utils import img2label_paths
            inferred = Path(img2label_paths([str(sample)])[0])
            assert inferred == probe_label, f"label inference mismatch: {inferred} vs {probe_label}"

            train_txt, val_txt = base / "train.txt", base / "val.txt"
            data_yaml = base / f"{key}.yaml"
            train_txt.write_text("".join(f"{base}/{IMG_DIR}/{x.name}\n" for x in train_imgs))
            val_txt.write_text("".join(f"{base}/{IMG_DIR}/{x.name}\n" for x in val_imgs))
            names_block = "".join(f"  {i}: {n}\n" for i, n in enumerate(NAMES))
            data_yaml.write_text(
                f"path: {ROOT}\n"
                f"train: {train_txt}\n"
                f"val: {val_txt}\n"
                f"names:\n{names_block}"
            )
        print(f"[{key}] {len(train_imgs)} train / {len(val_imgs)} val -> {base}/{key}.yaml "
              f"({IMG_DIR} -> {modality}; labels via /visible/ -> /labels/)")

    print("done" if not args.dry_run else "dry-run OK")


if __name__ == "__main__":
    main()
