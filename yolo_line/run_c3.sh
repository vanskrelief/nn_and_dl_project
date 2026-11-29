#!/bin/bash
# Stage C3-1: square 1024 + mixup 0.20 + close_mosaic 20 (vs B3: only close_mosaic 10 -> 20 differs).
# Rationale: give the model 20 clean-image epochs at the end to adapt to unaugmented
# statistics, targeting high-IoU localization. Everything else identical to B3.
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python
DATA=ultralytics/cfg/datasets/splits/full_2000.yaml

echo "===== [C3-1] training square1024 mixup0.20 close_mosaic20, 100 epochs ====="
$PY train_aug.py --run-name C3-cm20 --data $DATA --mixup 0.20 --close-mosaic 20 \
    --epochs 100 --imgsz 1024 --batch 8 --save-period 50

echo "===== [C3-1] packaging best ====="
$PY infer_pack.py --weights runs/rgbdt/C3-cm20/weights/best.pt \
    --out-name C3-cm20-best --imgsz 1024 --conf 0.25

echo "===== [C3-1] packaging epoch50 ====="
$PY infer_pack.py --weights runs/rgbdt/C3-cm20/weights/epoch50.pt \
    --out-name C3-cm20-ep50 --imgsz 1024 --conf 0.25

echo "===== [C3-1] flip-fusion on best (C0 recipe, online +0.007 on B3) ====="
$PY flip_fuse_pack.py --weights runs/rgbdt/C3-cm20/weights/best.pt \
    --out-name C3-cm20-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75

echo "C3_ALL_DONE"
