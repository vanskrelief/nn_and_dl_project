#!/bin/bash
# Stage E2 only: unified relative depth encoding (MMD_DEPTH_ENCODING=relative) for training AND
# all three packaging steps. Single variable vs the 0.553 baseline (COCO yolo11s.pt, s, square 1024,
# mixup 0, batch 8, full 2000, 100 epochs, close_mosaic 10).
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python
DATA=ultralytics/cfg/datasets/splits/full_2000.yaml
export MMD_DEPTH_ENCODING=relative
echo "===== [E2] MMD_DEPTH_ENCODING=$MMD_DEPTH_ENCODING training COCO yolo11s, 100 epochs ====="
$PY -c "import ultralytics.data.multimodal as mm; print('reader DEPTH_ENCODING =', mm.DEPTH_ENCODING)"
$PY train_aug.py --run-name E2-depthrel --data $DATA \
    --mixup 0.0 --epochs 100 --imgsz 1024 --batch 8 --save-period 50

echo "===== [E2] packaging best (relative depth) ====="
$PY infer_pack.py --weights runs/rgbdt/E2-depthrel/weights/best.pt --out-name E2-depthrel-best --imgsz 1024 --conf 0.25
echo "===== [E2] packaging epoch50 (relative depth) ====="
$PY infer_pack.py --weights runs/rgbdt/E2-depthrel/weights/epoch50.pt --out-name E2-depthrel-ep50 --imgsz 1024 --conf 0.25
echo "===== [E2] flip-fusion on best (relative depth) ====="
$PY flip_fuse_pack.py --weights runs/rgbdt/E2-depthrel/weights/best.pt --out-name E2-depthrel-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75
unset MMD_DEPTH_ENCODING
echo "E2_DONE"
