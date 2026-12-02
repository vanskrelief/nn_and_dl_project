# -*- coding: utf-8 -*-
"""LVIS-style Repeat Factor Sampling list for the rare classes (Stage F, E3).

Per class c:  f_c = (#images containing c) / N,   r_c = max(1, sqrt(t / f_c))
Per image:    r(img) = max_{c in img} r_c
The image is repeated floor(r) times, plus one extra with probability frac(r) (seeded), which
is the deterministic equivalent of sampling with probability r (Gupta et al., LVIS).

With t=0.10 on the official 2000-image train set:
    tricycle 21 imgs (1.05%) -> x3.09, boat 62 (3.1%) -> x1.80, ball 75 (3.75%) -> x1.63,
    uav 148 (7.4%) -> x1.16, all other classes x1.0.

Writes splits/rfs_train_t{tt}.txt and splits/full_2000_rfs_t{tt}.yaml (copy of full_2000.yaml
with the train key replaced). Everything else (val, channels, names) is unchanged.

Usage: python make_rfs_list.py --t 0.10
"""
import argparse
import math
import random
from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parent
FULL_YAML = ROOT / "ultralytics/cfg/datasets/splits/full_2000.yaml"
IMG_EXT = {".png", ".jpg", ".jpeg"}


def label_for(img):
    """Training label path for a visible image path (same stem under data/Train2000/labels)."""
    return ROOT / "data/Train2000/labels" / (Path(img).stem + ".txt")


def list_images(entry):
    p = Path(entry)
    if not p.is_absolute():
        p = ROOT / entry
    if p.suffix == ".txt":
        items = [Path(ln.strip()) for ln in p.read_text().splitlines() if ln.strip()]
        return sorted(x if x.is_absolute() else ROOT / x for x in items)
    return sorted(x for x in p.iterdir() if x.is_file() and x.suffix.lower() in IMG_EXT)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--t", type=float, default=0.10, help="repeat-factor threshold t")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--full-yaml", default=str(FULL_YAML),
                    help="override the 7-channel full_2000.yaml (for local tests)")
    args = ap.parse_args()

    full_yaml = Path(args.full_yaml)
    cfg = yaml.safe_load(full_yaml.read_text())
    imgs = list_images(cfg["train"])
    n = len(imgs)
    per_img_cls = []
    img_cnt = [0] * 12
    for im in imgs:
        cls = set()
        lf = label_for(im)
        if lf.is_file():
            for ln in lf.read_text().splitlines():
                p = ln.split()
                if len(p) >= 5:
                    cls.add(int(float(p[0])))
        per_img_cls.append(cls)
        for c in cls:
            img_cnt[c] += 1

    r = [max(1.0, math.sqrt(args.t / (cnt / n))) if cnt else 1.0 for cnt in img_cnt]
    print(f"N={n}  t={args.t}")
    for c in range(12):
        print(f"  class {c:2d}: imgs={img_cnt[c]:4d}  f={img_cnt[c]/n:.4f}  r={r[c]:.2f}")

    rng = random.Random(args.seed)
    out = []
    for im, cls in zip(imgs, per_img_cls):
        ri = max([r[c] for c in cls], default=1.0)
        k = int(math.floor(ri)) + (1 if rng.random() < ri - math.floor(ri) else 0)
        out.extend([im] * k)
    repeat = {im: out.count(im) for im in set(out)}
    print(f"repeat-factor list: {len(out)} entries from {n} images "
          f"(x{len(out)/n:.2f}); max repeat={max(repeat.values())}; "
          f"images repeated: {sum(1 for v in repeat.values() if v > 1)}")

    split_dir = full_yaml.parent
    tt = f"{args.t:.2f}".replace(".", "")
    out_txt = split_dir / f"rfs_train_t{tt}.txt"
    out_txt.write_text("".join(f"{im}\n" for im in out))
    new_cfg = dict(cfg)
    new_cfg["train"] = str(out_txt)
    out_yaml = split_dir / f"full_2000_rfs_t{tt}.yaml"
    out_yaml.write_text(yaml.safe_dump(new_cfg, sort_keys=False, allow_unicode=True))
    print(f"wrote {out_txt}\nwrote {out_yaml}")


if __name__ == "__main__":
    main()
