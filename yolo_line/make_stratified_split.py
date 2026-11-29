# -*- coding: utf-8 -*-
"""Build a deterministic, stratified 1700/300 split on the official 2000 images.

Stratification keys
--------------------
1. Source format (".jpg" small image vs ".png" large image), so both domains are
   represented in the held-out set.
2. Rarest class contained in each image (rarity = global instance count), which
   guarantees the rare classes (tricycle, ball, boat, ...) are sampled instead of
   being swallowed by the dominant person/animal images.

The 300-image validation list never participates in training, so its mAP can be
used to compare augmentation variants without the overlap-inflated scores that
broke model selection after full-data training.

Outputs (under ultralytics/cfg/datasets/splits/):
  - stratified_train_1700.txt
  - stratified_val_300.txt
  - stratified_1700_300.yaml
"""
from collections import defaultdict
from pathlib import Path
import random

from multimodal_config import ROOT

TRAIN_VIS_DIR = ROOT / "data/Train2000/visible"
LABEL_DIR = ROOT / "data/Train2000/labels"
OUT_DIR = ROOT / "ultralytics/cfg/datasets/splits"
SEED = 42
VAL_TARGET = 300
NAMES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car",
         "ball", "light", "garbage can", "uav", "tricycle"]


def load_records():
    """Return per-image records and the global instance count for every class."""
    images = sorted(p for p in TRAIN_VIS_DIR.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    if len(images) != 2000:
        raise RuntimeError(f"expected 2000 images, found {len(images)}")

    class_count = defaultdict(int)
    records = []
    for img in images:
        label_file = LABEL_DIR / f"{img.stem}.txt"
        if not label_file.is_file():
            raise FileNotFoundError(f"missing label: {label_file}")
        cls_ids = []
        for line in label_file.read_text().splitlines():
            parts = line.split()
            if parts:
                c = int(float(parts[0]))
                cls_ids.append(c)
                class_count[c] += 1
        if not cls_ids:
            raise RuntimeError(f"unexpected empty label: {label_file}")
        records.append({"img": img, "ext": img.suffix.lower(), "cls": cls_ids})
    return records, class_count


def main():
    records, class_count = load_records()

    # Rarest class inside each image (smallest global count wins ties by id).
    for rec in records:
        rec["rarest"] = min(rec["cls"], key=lambda c: (class_count[c], c))

    groups = defaultdict(list)
    for rec in records:
        groups[(rec["ext"], rec["rarest"])].append(rec)

    rng = random.Random(SEED)
    selected = set()
    group_quota = {}
    for key, members in groups.items():
        quota = int(len(members) * VAL_TARGET / len(records) + 0.5)
        quota = max(0, min(quota, len(members)))
        group_quota[key] = quota
        order = list(range(len(members)))
        rng.shuffle(order)
        for idx in order[:quota]:
            selected.add(members[idx]["img"])

    # Deterministic adjustment so the validation set has exactly VAL_TARGET items.
    def group_size_order():
        # Largest groups first so fine-tuning barely disturbs small rare-class groups.
        return sorted(groups.keys(), key=lambda k: len(groups[k]), reverse=True)

    while len(selected) != VAL_TARGET:
        if len(selected) < VAL_TARGET:
            moved = False
            for key in group_size_order():
                members = groups[key]
                pool = [r["img"] for r in members if r["img"] not in selected]
                if pool:
                    rng.shuffle(pool)
                    selected.add(pool[0])
                    group_quota[key] += 1
                    moved = True
                    break
            if not moved:
                raise RuntimeError("cannot grow validation set any further")
        else:
            for key in group_size_order():
                members = groups[key]
                pool = [r["img"] for r in members if r["img"] in selected]
                if pool and group_quota[key] > 0:
                    rng.shuffle(pool)
                    selected.remove(pool[0])
                    group_quota[key] -= 1
                    break

    val_imgs = sorted(selected)
    train_imgs = sorted(rec["img"] for rec in records if rec["img"] not in selected)
    if len(val_imgs) != VAL_TARGET or len(train_imgs) != len(records) - VAL_TARGET:
        raise RuntimeError("split size mismatch")

    train_list = OUT_DIR / "stratified_train_1700.txt"
    val_list = OUT_DIR / "stratified_val_300.txt"
    train_list.write_text("\n".join(p.as_posix() for p in train_imgs) + "\n")
    val_list.write_text("\n".join(p.as_posix() for p in val_imgs) + "\n")

    yaml_path = OUT_DIR / "stratified_1700_300.yaml"
    name_lines = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    yaml_path.write_text(
        f"path: {ROOT}\n"
        f"train: {train_list.resolve().as_posix()}\n"
        f"val: {val_list.resolve().as_posix()}\n"
        f"test: null\n"
        f"channels: 7\n"
        f"names:\n{name_lines}\n"
    )

    # ---- report ----
    val_by_ext = defaultdict(int)
    train_by_ext = defaultdict(int)
    for p in val_imgs:
        val_by_ext[p.suffix.lower()] += 1
    for p in train_imgs:
        train_by_ext[p.suffix.lower()] += 1

    val_class_count = defaultdict(int)
    for rec in records:
        if rec["img"] in selected:
            for c in rec["cls"]:
                val_class_count[c] += 1

    print(f"seed={SEED}  train={len(train_imgs)}  val={len(val_imgs)}")
    print("format split (train / val):")
    for ext in sorted(set(list(val_by_ext) + list(train_by_ext))):
        print(f"  {ext:5s} train={train_by_ext[ext]:4d}  val={val_by_ext[ext]:4d}  "
              f"val%={val_by_ext[ext] / VAL_TARGET:.3f}")
    print("validation instances per class:")
    for c, name in enumerate(NAMES):
        print(f"  {c:2d} {name:11s} total={class_count[c]:5d}  val={val_class_count[c]:3d}")
    print(f"group quotas: {dict(sorted(group_quota.items(), key=lambda kv: str(kv[0])))}")
    print(f"wrote:\n  {train_list}\n  {val_list}\n  {yaml_path}")


if __name__ == "__main__":
    main()
