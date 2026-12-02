#!/bin/bash
# Stage E: two single-variable experiments vs the 0.553 baseline (s, square 1024, mixup 0,
# batch 8, full 2000, 100 epochs, close_mosaic 10). Each produces best / epoch50 / best+flipfuse.
#   E1: pretrained weights COCO yolo11s.pt -> Objects365-grounded YOLOE-11s (flat state dict)
#   E2: depth encoding legacy (uint16>>8, inconsistent with JPG) -> unified per-image relative
# Everything else identical to the baseline.
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python
DATA=ultralytics/cfg/datasets/splits/full_2000.yaml

echo "===== [E1] training YOLOE-11s pretrained, legacy depth, 100 epochs ====="
$PY train_aug.py --run-name E1-yoloe-s --data $DATA \
    --model rgbdt-fusion-yolo11s.yaml --pretrained yoloe-11s-seg.flat.pt \
    --mixup 0.0 --epochs 100 --imgsz 1024 --batch 8 --save-period 50

echo "===== [E1] packaging best ====="
$PY infer_pack.py --weights runs/rgbdt/E1-yoloe-s/weights/best.pt --out-name E1-yoloe-best --imgsz 1024 --conf 0.25
echo "===== [E1] packaging epoch50 ====="
$PY infer_pack.py --weights runs/rgbdt/E1-yoloe-s/weights/epoch50.pt --out-name E1-yoloe-ep50 --imgsz 1024 --conf 0.25
echo "===== [E1] flip-fusion on best ====="
$PY flip_fuse_pack.py --weights runs/rgbdt/E1-yoloe-s/weights/best.pt --out-name E1-yoloe-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75

export MMD_DEPTH_ENCODING=relative
echo "===== [E2] training COCO yolo11s with unified relative depth encoding, 100 epochs ====="
$PY train_aug.py --run-name E2-depthrel --data $DATA \
    --mixup 0.0 --epochs 100 --imgsz 1024 --batch 8 --save-period 50

echo "===== [E2] packaging best (relative depth) ====="
$PY infer_pack.py --weights runs/rgbdt/E2-depthrel/weights/best.pt --out-name E2-depthrel-best --imgsz 1024 --conf 0.25
echo "===== [E2] packaging epoch50 (relative depth) ====="
$PY infer_pack.py --weights runs/rgbdt/E2-depthrel/weights/epoch50.pt --out-name E2-depthrel-ep50 --imgsz 1024 --conf 0.25
echo "===== [E2] flip-fusion on best (relative depth) ====="
$PY flip_fuse_pack.py --weights runs/rgbdt/E2-depthrel/weights/best.pt --out-name E2-depthrel-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75
unset MMD_DEPTH_ENCODING

echo "E_ALL_DONE"
