# -*- coding: utf-8 -*-
"""Cloud GPU training on the FULL 2000 labeled images (s model, imgsz 1024).

Single variable versus the previous s run (cloud-gpu-100ep-img1024-s):
  - training data 1400 -> all 2000 images
The existing 600-image val list is kept only as a convergence monitor (it
overlaps the training set); the final decision rests on the online score.
All other hyperparameters stay identical: s model, yolo11s.pt partial load,
imgsz 1024, batch 8, amp, close_mosaic, augmentation.
"""
from pathlib import Path
from ultralytics import YOLO
from multimodal_config import ROOT

# ---- knobs ----
S_MODEL_CONFIG = ROOT / "ultralytics/cfg/models/multimodal/rgbdt-fusion-yolo11s.yaml"
EPOCHS = 100
IMGSZ = 1024
BATCH = 8
WORKERS = 8
DEVICE = 0
PRETRAINED = ROOT / "yolo11s.pt"
RUN_NAME = "full-1024-s"

TRAIN_VIS_DIR = ROOT / "data/Train2000/visible"
VAL_LIST = ROOT / "ultralytics/cfg/datasets/splits/multimodal_val_30.txt"
NAMES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car",
         "ball", "light", "garbage can", "uav", "tricycle"]


def prepare_full_data():
    images = sorted(p.resolve() for p in TRAIN_VIS_DIR.iterdir()
                    if p.is_file() and p.suffix.lower() in {".jpg", ".png", ".jpeg"})
    if len(images) != 2000:
        raise RuntimeError(f"expected 2000 training images, found {len(images)}")
    full_list = ROOT / "ultralytics/cfg/datasets/splits/full_train_2000.txt"
    full_list.write_text("\n".join(p.as_posix() for p in images) + "\n")

    yaml_path = ROOT / "ultralytics/cfg/datasets/splits/full_2000.yaml"
    name_lines = "\n".join(f"  {i}: {n}" for i, n in enumerate(NAMES))
    yaml_path.write_text(
        f"path: {ROOT}\n"
        f"train: {full_list.resolve().as_posix()}\n"
        f"val: {VAL_LIST.resolve().as_posix()}\n"
        f"test: null\n"
        f"channels: 7\n"
        f"names:\n{name_lines}\n"
    )
    print(f"full train list: {len(images)} images -> {full_list}")
    return yaml_path


def main():
    data_file = prepare_full_data()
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
        data=str(data_file),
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
