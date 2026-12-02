# -*- coding: utf-8 -*-
"""Evaluate a Stage-A checkpoint (trained on the 1700 clean split) on the 300-image
stratified holdout, split by source format (.jpg small 640x360 vs .png 1920x1080).

Writes subset lists/yamls under runs/diag/subsets/ and prints overall mAP50-95 and
per-class AP for: ALL 300 | PNG subset | JPG subset. Uses the depth encoding given
by the environment (legacy for Stage-A models).

Usage: python diag_subset_val.py runs/rgbdt/A1-mixup/weights/best.pt [imgsz]
"""
import sys
from pathlib import Path

from ultralytics import YOLO
from multimodal_config import ROOT

NAMES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car",
         "ball", "light", "garbage can", "uav", "tricycle"]


def main():
    weights = sys.argv[1]
    imgsz = int(sys.argv[2]) if len(sys.argv) > 2 else 1024
    val_list = ROOT / "ultralytics/cfg/datasets/splits/stratified_val_300.txt"
    train_list = ROOT / "ultralytics/cfg/datasets/splits/stratified_train_1700.txt"
    lines = [l.strip() for l in val_list.read_text().splitlines() if l.strip()]
    out_dir = ROOT / "runs/diag/subsets"
    out_dir.mkdir(parents=True, exist_ok=True)
    subsets = {"all": lines,
               "png": [l for l in lines if l.lower().endswith(".png")],
               "jpg": [l for l in lines if l.lower().endswith((".jpg", ".jpeg"))]}
    report = []
    model = YOLO(weights)
    for name, imgs in subsets.items():
        lst = out_dir / f"val_{name}.txt"
        lst.write_text("\n".join(imgs) + "\n")
        yaml = out_dir / f"val_{name}.yaml"
        names = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
        yaml.write_text(f"path: {ROOT}\ntrain: {train_list.as_posix()}\nval: {lst.as_posix()}\n"
                        f"test: null\nchannels: 7\nnames:\n{names}\n")
        m = model.val(data=str(yaml), imgsz=imgsz, batch=8, plots=False, verbose=False, project=str(out_dir), name=name, exist_ok=True)
        maps = m.box.maps  # per-class AP50-95
        header = (f"[{name}] images={len(imgs)}  mAP50={m.box.map50:.4f}  mAP50-95={m.box.map:.4f}  "
                  f"mAP75={m.box.map75:.4f}")
        print(header); report.append(header)
        row = "  " + "  ".join(f"{NAMES[i]}={maps[i]:.3f}" for i in range(len(NAMES)))
        print(row); report.append(row)
    (out_dir / "subset_eval_report.txt").write_text("\n".join(report) + "\n")
    print(f"report -> {out_dir / 'subset_eval_report.txt'}")


if __name__ == "__main__":
    main()
