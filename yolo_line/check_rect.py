# -*- coding: utf-8 -*-
"""Quick check that rectangular training produces per-batch aspect-ratio shapes."""
import yaml
import numpy as np
from ultralytics.cfg import get_cfg
from ultralytics.utils import DEFAULT_CFG
from ultralytics.data.build import build_yolo_dataset

cfg = get_cfg(DEFAULT_CFG)
cfg.imgsz = 1024
cfg.rect = True
data = yaml.safe_load(open("ultralytics/cfg/datasets/splits/full_2000.yaml"))
ds = build_yolo_dataset(
    cfg,
    "ultralytics/cfg/datasets/splits/full_train_2000.txt",
    8,
    data,
    mode="train",
    rect=True,
    stride=32,
)
print("rect flag      :", ds.rect)
print("num batches    :", len(ds.batch_shapes))
uniq = np.unique(ds.batch_shapes, axis=0)
print("unique (h,w)   :")
for row in uniq:
    print("  ", row.tolist())
print("mosaic/mixup   :", ds.transforms[0].mosaic if hasattr(ds.transforms[0], "mosaic") else "n/a")
