#!/bin/bash
# Stage C0: inference-only experiments on the existing B3 best checkpoint (online 0.552).
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python
B3=runs/rgbdt/B3-mixup20/weights/best.pt

echo "===== [1/4] conservative horizontal-flip fusion ====="
$PY flip_fuse_pack.py --weights $B3 --out-name C0-flipfuse --conf 0.25 --fuse-iou 0.75

echo "===== [2/4] plain inference conf=0.15 ====="
$PY infer_pack.py --weights $B3 --out-name C0-conf15 --conf 0.15

echo "===== [3/4] plain inference conf=0.35 ====="
$PY infer_pack.py --weights $B3 --out-name C0-conf35 --conf 0.35

echo "===== [4/4] plain inference NMS iou=0.6 ====="
$PY infer_pack.py --weights $B3 --out-name C0-iou6 --conf 0.25 --iou 0.6

echo "C0_ALL_DONE"
