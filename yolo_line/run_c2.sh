#!/bin/bash
# Stage C2: rectangular training at two higher resolutions, sequential, then package best + ep50 for each.
# C2-a: rect imgsz 1920 (1920x1088), batch 8 (12 OOMs on 4090).
# C2-b: rect imgsz 1280 (1280x720), batch 8 (kept identical to isolate the resolution variable).
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python

echo "===== [C2-a] training rect 1920, batch 8, 100 epochs ====="
$PY train_rect.py --run-name C2a-rect1920 --imgsz 1920 --batch 8 --epochs 100 --save-period 50

echo "===== [C2-a] packaging best ====="
$PY infer_pack.py --weights runs/rgbdt/C2a-rect1920/weights/best.pt \
    --out-name C2a-rect1920-best --imgsz 1920 --conf 0.25

echo "===== [C2-a] packaging epoch50 ====="
$PY infer_pack.py --weights runs/rgbdt/C2a-rect1920/weights/epoch50.pt \
    --out-name C2a-rect1920-ep50 --imgsz 1920 --conf 0.25

echo "===== [C2-b] training rect 1280, batch 8, 100 epochs ====="
$PY train_rect.py --run-name C2b-rect1280 --imgsz 1280 --batch 8 --epochs 100 --save-period 50

echo "===== [C2-b] packaging best ====="
$PY infer_pack.py --weights runs/rgbdt/C2b-rect1280/weights/best.pt \
    --out-name C2b-rect1280-best --imgsz 1280 --conf 0.25

echo "===== [C2-b] packaging epoch50 ====="
$PY infer_pack.py --weights runs/rgbdt/C2b-rect1280/weights/epoch50.pt \
    --out-name C2b-rect1280-ep50 --imgsz 1280 --conf 0.25

echo "C2_ALL_DONE"
