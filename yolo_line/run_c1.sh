#!/bin/bash
# Stage C1: rectangular (aspect-ratio preserving) full-data training, then package best + ep50.
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python

echo "===== training C1 rect 100 epochs ====="
$PY train_rect.py --run-name C1-rect1024 --epochs 100 --save-period 50

echo "===== packaging C1 best ====="
$PY infer_pack.py --weights runs/rgbdt/C1-rect1024/weights/best.pt \
    --out-name C1-rect1024-best --conf 0.25

echo "===== packaging C1 epoch50 ====="
$PY infer_pack.py --weights runs/rgbdt/C1-rect1024/weights/epoch50.pt \
    --out-name C1-rect1024-ep50 --conf 0.25

echo "C1_ALL_DONE"
