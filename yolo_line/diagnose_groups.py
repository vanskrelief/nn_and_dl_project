# -*- coding: utf-8 -*-
"""Grouped validation diagnostics on the 600-image local val split.

Groups mAP by:
  - resolution / source format (JPG small vs PNG large)
  - depth invalid-ratio buckets
Also reports per-class AP from the full validation run.
No training is performed.
"""
from pathlib import Path
import cv2
import numpy as np
from ultralytics import YOLO

ROOT = Path("/data/MMD_baseline")
WEIGHTS = ROOT / "runs/rgbdt/cloud-gpu-100ep-img1024-s/weights/best.pt"
VAL_TXT = ROOT / "ultralytics/cfg/datasets/splits/multimodal_val_30.txt"
TMP = ROOT / "diag_tmp"
TMP.mkdir(exist_ok=True)
IMGSZ = 1024
NAMES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car",
         "ball", "light", "garbage can", "uav", "tricycle"]


def sibling(path_str, modality):
    return path_str.replace("/visible/", f"/{modality}/")


def collect_meta(val_paths):
    meta = {}
    for p in val_paths:
        vis = cv2.imread(p)
        h, w = vis.shape[:2]
        dpath = sibling(p, "depth")
        d = cv2.imread(dpath, cv2.IMREAD_UNCHANGED)
        if d is None:
            raise RuntimeError(f"cannot read depth {dpath}")
        if d.ndim == 3:
            d = cv2.cvtColor(d, cv2.COLOR_BGR2GRAY)
        invalid = float((d == 0).sum()) / d.size
        ext = Path(p).suffix.lower()
        meta[p] = {"w": w, "h": h, "ext": ext, "invalid": invalid}
    return meta


def write_dataset(subset, tag):
    list_file = TMP / f"{tag}.txt"
    list_file.write_text("\n".join(subset) + "\n")
    yaml_file = TMP / f"{tag}.yaml"
    name_lines = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    yaml_file.write_text(
        f"path: {ROOT}\n"
        f"train: {list_file}\n"
        f"val: {list_file}\n"
        f"nc: 12\n"
        f"channels: 7\n"
        f"names:\n{name_lines}\n"
    )
    return yaml_file


def run_val(model, subset, tag):
    if not subset:
        return None
    yaml_file = write_dataset(subset, tag)
    res = model.val(data=str(yaml_file), imgsz=IMGSZ, device=0, split="val",
                    verbose=False, plots=False, save_json=False)
    return {"n": len(subset), "map": float(res.box.map),
            "map50": float(res.box.map50), "maps": np.asarray(res.box.maps)}


def main():
    val_paths = [ln.strip() for ln in VAL_TXT.read_text().splitlines() if ln.strip()]
    print(f"val images: {len(val_paths)}")
    meta = collect_meta(val_paths)

    jpg = [p for p in val_paths if meta[p]["ext"] == ".jpg"]
    png = [p for p in val_paths if meta[p]["ext"] == ".png"]
    print("\n== source format distribution ==")
    for grp, g in (("JPG small", jpg), ("PNG large", png)):
        if g:
            inv = [meta[p]["invalid"] for p in g]
            sizes = {(meta[p]["w"], meta[p]["h"]) for p in g}
            print(f"{grp}: n={len(g)} ({len(g)/len(val_paths)*100:.1f}%), "
                  f"depth invalid mean={np.mean(inv):.3f}, sizes={sizes}")

    buckets = [(0.0, 0.25), (0.25, 0.50), (0.50, 0.75), (0.75, 1.01)]
    depth_groups = []
    for lo, hi in buckets:
        grp = [p for p in val_paths if lo <= meta[p]["invalid"] < hi]
        depth_groups.append((f"depth invalid {lo:.2f}-{hi:.2f}", grp))

    model = YOLO(str(WEIGHTS))

    print("\n== overall mAP (and per-class AP) ==")
    all_res = run_val(model, val_paths, "all")
    print(f"ALL          n={all_res['n']:3d}  mAP50-95={all_res['map']:.4f}  mAP50={all_res['map50']:.4f}")
    print("\n-- per-class AP50-95 --")
    order = np.argsort(all_res["maps"])
    for i in order:
        print(f"  {i:2d} {NAMES[i]:12s} {all_res['maps'][i]:.4f}")

    print("\n== mAP by source format ==")
    for tag, grp in (("JPG small", jpg), ("PNG large", png)):
        r = run_val(model, grp, "fmt_" + tag.split()[0].lower())
        if r:
            print(f"{tag:10s} n={r['n']:3d}  mAP50-95={r['map']:.4f}  mAP50={r['map50']:.4f}")

    print("\n== mAP by depth invalid-ratio bucket ==")
    for k, (tag, grp) in enumerate(depth_groups):
        r = run_val(model, grp, f"depth_{k}")
        if r:
            print(f"{tag:22s} n={r['n']:3d}  mAP50-95={r['map']:.4f}  mAP50={r['map50']:.4f}")


if __name__ == "__main__":
    main()
