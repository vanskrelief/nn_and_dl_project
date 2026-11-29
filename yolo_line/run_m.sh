#!/bin/bash
# Stage M1: model capacity upgrade s -> m (vs full-1024-s baseline 0.553: ONLY the model differs).
# yolo11m.pt partial load (637/670 layers; fusion layer + 12-class head random), square 1024,
# mixup 0, batch 8 (same as s baseline -> same iters/epoch, same auto-optimizer regime),
# full 2000, 100 epochs, close_mosaic 10 (default). Outputs: best, epoch50, best+flipfuse.
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python
DATA=ultralytics/cfg/datasets/splits/full_2000.yaml
RUN=M1-m1024

echo "===== [M1] training m model square1024 mixup0 batch8, 100 epochs ====="
$PY train_aug.py --run-name $RUN --data $DATA \
    --model rgbdt-fusion-yolo11m.yaml --pretrained yolo11m.pt \
    --mixup 0.0 --epochs 100 --imgsz 1024 --batch 8 --save-period 50

echo "===== [M1] packaging best ====="
$PY infer_pack.py --weights runs/rgbdt/$RUN/weights/best.pt \
    --out-name M1-m-best --imgsz 1024 --conf 0.25

echo "===== [M1] packaging epoch50 ====="
$PY infer_pack.py --weights runs/rgbdt/$RUN/weights/epoch50.pt \
    --out-name M1-m-ep50 --imgsz 1024 --conf 0.25

echo "===== [M1] flip-fusion on best (C0 recipe, online +0.006~0.007) ====="
$PY flip_fuse_pack.py --weights runs/rgbdt/$RUN/weights/best.pt \
    --out-name M1-m-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75

echo "M1_ALL_DONE"
