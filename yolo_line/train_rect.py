# -*- coding: utf-8 -*-
"""Stage-C1 rectangular (aspect-ratio preserving) full-data training.

Single-variable change vs the proven full-1024 square baseline (online 0.553):
rect=True keeps every image's native aspect ratio with letterbox padding only,
auto-disables mosaic/mixup/cutmix, and buckets same-ratio images into batches.
Everything else is identical: s model, yolo11s.pt partial load, imgsz 1024,
batch 8, amp, full 2000 images. The framework's set_rectangle() computes the
per-batch shapes; no square stretching is introduced.
"""
import argparse
from pathlib import Path

from ultralytics import YOLO
from multimodal_config import ROOT

S_MODEL_CONFIG = ROOT / "ultralytics/cfg/models/multimodal/rgbdt-fusion-yolo11s.yaml"
PRETRAINED = ROOT / "yolo11s.pt"
DEFAULT_DATA = ROOT / "ultralytics/cfg/datasets/splits/full_2000.yaml"


def parse_args():
    p = argparse.ArgumentParser(description="Rectangular multimodal YOLO training")
    p.add_argument("--run-name", required=True)
    p.add_argument("--data", default=str(DEFAULT_DATA))
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--save-period", type=int, default=50)
    p.add_argument("--patience", type=int, default=100,
                   help="set high to run the full schedule (Stage B proved 100 epochs needed)")
    return p.parse_args()


def main():
    args = parse_args()
    data_yaml = Path(args.data)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data yaml not found: {data_yaml}")

    out_dir = ROOT / "runs/rgbdt" / args.run_name
    if out_dir.exists():
        raise FileExistsError(
            f"output directory already exists: {out_dir}; choose a new --run-name"
        )

    model = YOLO(str(S_MODEL_CONFIG))
    if not PRETRAINED.is_file():
        raise FileNotFoundError(f"pretrained weights missing: {PRETRAINED}")
    model.load(str(PRETRAINED))  # fusion layer and 12-class head stay random

    train_kwargs = dict(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(ROOT / "runs/rgbdt"),
        name=args.run_name,
        exist_ok=True,
        close_mosaic=10,
        pretrained=False,
        plots=True,
        amp=True,
        patience=args.patience,
        save_period=args.save_period,
        rect=True,
        mixup=0.0,
        cutmix=0.0,
    )
    print("train config:", {k: v for k, v in train_kwargs.items()
                            if k in {"name", "epochs", "imgsz", "batch",
                                     "rect", "patience", "save_period"}})
    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
