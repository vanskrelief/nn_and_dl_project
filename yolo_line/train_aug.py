# -*- coding: utf-8 -*-
"""Parametric s-model training entry point for augmentation experiments.

The same script runs every Stage-A variant and the Stage-B full-data variants.
Only the explicitly passed augmentation knobs differ; everything else stays
identical to the proven full-1024 recipe (s model, yolo11s.pt partial load,
imgsz 1024, batch 8, amp, close_mosaic 10).

Examples
--------
python train_aug.py --run-name A0-base --data <stratified yaml>
python train_aug.py --run-name A1-mixup --data <stratified yaml> --mixup 0.15
python train_aug.py --run-name B1-mixup-full --data <full yaml> --mixup 0.15
"""
import argparse
import re
from pathlib import Path

from ultralytics import YOLO
from multimodal_config import ROOT

S_MODEL_CONFIG = ROOT / "ultralytics/cfg/models/multimodal/rgbdt-fusion-yolo11s.yaml"
PRETRAINED = ROOT / "yolo11s.pt"
# Scale letter (n/s/m/l/x) is resolved by ultralytics from the yaml filename stem;
# e.g. "rgbdt-fusion-yolo11m.yaml" -> base file rgbdt-fusion-yolo11.yaml + scales[m].


def parse_args():
    p = argparse.ArgumentParser(description="Parametric multimodal YOLO training")
    p.add_argument("--run-name", required=True)
    p.add_argument("--data", required=True, help="dataset yaml (stratified or full)")
    p.add_argument("--model", default=S_MODEL_CONFIG.name,
                   help="model yaml filename under ultralytics/cfg/models/multimodal/ "
                        "(scale letter n/s/m/l/x is taken from the filename)")
    p.add_argument("--pretrained", default=PRETRAINED.name,
                   help="COCO pretrained .pt filename under ROOT (partial load)")
    p.add_argument("--epochs", type=int, default=100)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--batch", type=int, default=8)
    p.add_argument("--workers", type=int, default=8)
    p.add_argument("--device", default="0")
    p.add_argument("--mixup", type=float, default=0.0)
    p.add_argument("--cutmix", type=float, default=0.0)
    p.add_argument("--multi-scale", type=float, default=0.0)
    p.add_argument("--weight-decay", type=float, default=0.0005)
    p.add_argument("--patience", type=int, default=20,
                   help="early stop after N epochs without fitness improvement")
    p.add_argument("--save-period", type=int, default=-1,
                   help="save a checkpoint every N epochs (e.g. 50 -> epoch50.pt)")
    p.add_argument("--close-mosaic", type=int, default=10,
                   help="disable mosaic/mixup/cutmix for the last N epochs")
    p.add_argument("--no-pretrained", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    data_yaml = Path(args.data)
    if not data_yaml.is_file():
        raise FileNotFoundError(f"data yaml not found: {data_yaml}")

    out_dir = ROOT / "runs/rgbdt" / args.run_name
    if out_dir.exists():
        raise FileExistsError(
            f"output directory already exists: {out_dir}; "
            f"choose a new --run-name or delete the old folder"
        )

    model_cfg = ROOT / "ultralytics/cfg/models/multimodal" / args.model
    if not model_cfg.is_file():
        # ultralytics strips the trailing scale letter (yolo11m -> yolo11) when resolving
        base_cfg = model_cfg.with_name(re.sub(r"([nslmx])(\.yaml)$", r"\2", model_cfg.name))
        if not base_cfg.is_file():
            raise FileNotFoundError(f"model yaml not found: {model_cfg} (nor {base_cfg})")
    pretrained = ROOT / args.pretrained

    model = YOLO(str(model_cfg))
    if not args.no_pretrained:
        if not pretrained.is_file():
            raise FileNotFoundError(f"pretrained weights missing: {pretrained}")
        model.load(str(pretrained))  # fusion layer and 12-class head stay random
    n_params = sum(x.numel() for x in model.model.parameters())
    print(f"model={model_cfg.name} params={n_params/1e6:.2f}M pretrained={pretrained.name}")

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
        close_mosaic=args.close_mosaic,
        pretrained=False,
        plots=True,
        amp=True,
        weight_decay=args.weight_decay,
        patience=args.patience,
        save_period=args.save_period,
        mixup=args.mixup,
        cutmix=args.cutmix,
        multi_scale=args.multi_scale,
    )
    print("train config:", {k: v for k, v in train_kwargs.items()
                            if k in {"name", "epochs", "imgsz", "batch",
                                     "mixup", "cutmix", "multi_scale", "close_mosaic",
                                     "weight_decay", "patience", "save_period"}})
    model.train(**train_kwargs)


if __name__ == "__main__":
    main()
