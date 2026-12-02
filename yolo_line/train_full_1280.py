# -*- coding: utf-8 -*-
"""Cloud GPU training on the FULL 2000 images at imgsz 1280 (s model).

Single variable versus train_full_1024.py:
  - input resolution 1024 -> 1280 (better small-object localization)
  - batch 8 -> 6 to keep the larger activations safely within 24G
Same full-2000 data, s model, yolo11s.pt partial load, amp, augmentation.
"""
from pathlib import Path
from ultralytics import YOLO
from multimodal_config import ROOT

S_MODEL_CONFIG = ROOT / "ultralytics/cfg/models/multimodal/rgbdt-fusion-yolo11s.yaml"
DATA_FILE = ROOT / "ultralytics/cfg/datasets/splits/full_2000.yaml"
EPOCHS = 100
IMGSZ = 1280
BATCH = 6
WORKERS = 8
DEVICE = 0
PRETRAINED = ROOT / "yolo11s.pt"
RUN_NAME = "full-1280-s"


def main():
    if not DATA_FILE.is_file():
        raise FileNotFoundError(f"missing data config {DATA_FILE}; run train_full_1024.py first")
    train_dir = ROOT / "runs/rgbdt" / RUN_NAME
    if train_dir.exists():
        raise FileExistsError(
            f"Output directory already exists: {train_dir}. "
            f"Change RUN_NAME or delete the old folder."
        )
    model = YOLO(str(S_MODEL_CONFIG))
    if PRETRAINED is not None:
        model.load(str(PRETRAINED))  # fusion layer and 12-class head stay random
    model.train(
        data=str(DATA_FILE),
        epochs=EPOCHS,
        imgsz=IMGSZ,
        batch=BATCH,
        workers=WORKERS,
        device=DEVICE,
        project=str(ROOT / "runs/rgbdt"),
        name=RUN_NAME,
        exist_ok=True,
        close_mosaic=10,
        pretrained=False,
        plots=True,
        amp=True,
    )


if __name__ == "__main__":
    main()
