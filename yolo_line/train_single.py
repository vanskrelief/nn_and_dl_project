# -*- coding: utf-8 -*-
"""Single-modality (3-channel) YOLO11s training: RGB-only or IR-only detector.

Motivation (Stage F, "P" branch): ProbEn (Chen et al., ECCV 2022) shows that late-fusing
single-modality detectors with a fused-modality detector gives large gains. Unlike the
7-channel model, every COCO tensor (including the stem) transfers here; only the 12-class
head is re-initialised by ultralytics.

Usage
-----
python setup_single_modality.py                      # once: symlinks + yamls + lists
python train_single.py --run-name P-rgb --data ultralytics/cfg/datasets/single/rgb.yaml
python train_single.py --run-name P-ir  --data ultralytics/cfg/datasets/single/ir.yaml --ir
"""
import argparse
from pathlib import Path

from ultralytics import YOLO
from multimodal_config import ROOT

PRETRAINED = ROOT / "yolo11s.pt"


def parse_args():
    p = argparse.ArgumentParser(description="Single-modality YOLO11s training")
    p.add_argument("--run-name", required=True)
    p.add_argument("--data", required=True, help="3-channel dataset yaml (no 'channels: 7')")
    p.add_argument("--pretrained", default=PRETRAINED.name)
    p.add_argument("--ir", action="store_true",
                   help="infrared input: disable hue/saturation jitter (pseudo-colour), keep value jitter")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-period", type=int, default=50)
    p.add_argument("--close-mosaic", type=int, default=10)
    p.add_argument("--patience", type=int, default=20)
    p.add_argument("--device", default="0")
    return p.parse_args()


def main():
    args = parse_args()
    data_yaml = Path(args.data)
    if not data_yaml.is_absolute():
        data_yaml = ROOT / args.data
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data yaml not found: {data_yaml}")

    out_dir = ROOT / "runs/rgbdt" / args.run_name
    if out_dir.exists():
        raise FileExistsError(f"output directory already exists: {out_dir}")

    pretrained = ROOT / args.pretrained
    if not pretrained.is_file():
        raise FileNotFoundError(f"pretrained weights missing: {pretrained}")

    model = YOLO(str(pretrained))  # full COCO transfer; nc 80 -> 12 head rebuilt automatically
    n_params = sum(x.numel() for x in model.model.parameters())
    print(f"single-modality={'infrared' if args.ir else 'rgb'} params={n_params/1e6:.2f}M "
          f"init={pretrained.name} data={data_yaml}")

    aug = dict(hsv_h=0.0, hsv_s=0.0) if args.ir else {}
    model.train(
        data=str(data_yaml),
        epochs=args.epochs,
        imgsz=args.imgsz,
        batch=args.batch,
        workers=args.workers,
        device=args.device,
        project=str(ROOT / "runs/rgbdt"),
        name=args.run_name,
        exist_ok=True,
        close_mosaic=args.close_mosaic,
        pretrained=False,
        plots=True,
        amp=True,
        weight_decay=0.0005,
        patience=args.patience,
        save_period=args.save_period,
        mixup=args.mixup,
        seed=args.seed,
        **aug,
    )


if __name__ == "__main__":
    main()
