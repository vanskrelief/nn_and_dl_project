#!/bin/bash
# Phase 0 / D1: predict the TRAINING set with existing models (legacy depth encoding).
# Output label dirs: /data/MMD_baseline/runs/diag/train_pred/<tag>/labels/*.txt  (class cx cy w h conf)
# NOTE: ultralytics prefixes RELATIVE project paths with runs/detect/, so project must be absolute.
# The three models run as parallel processes (I/O-bound PNG decoding, GPU mostly idle).
cd /data/MMD_baseline
PY=/opt/conda/bin/python
OUT=/data/MMD_baseline/runs/diag/train_pred
mkdir -p $OUT
for pair in "B3:runs/rgbdt/B3-mixup20/weights/best.pt" "fulls:runs/rgbdt/full-1024-s/weights/best.pt" "M1:runs/rgbdt/M1-m1024/weights/best.pt"; do
    tag=${pair%%:*}; w=${pair#*:}
    if [ -d "$OUT/$tag/labels" ] && [ "$(ls $OUT/$tag/labels | wc -l)" -eq 2000 ]; then
        echo "train-set predictions already complete: $tag"; continue
    fi
    ( $PY - "$tag" "$w" "$OUT" <<'EOF'
import sys
from ultralytics import YOLO
tag, w, out = sys.argv[1:4]
m = YOLO(w)
n = 0
for _ in m(source="/data/MMD_baseline/data/Train2000/visible", stream=True, imgsz=1024, conf=0.25, iou=0.7,
           device="0", save=False, save_txt=True, save_conf=True, project=out, name=tag, exist_ok=True, verbose=False):
    n += 1
print(f"train-set predictions done: {tag} ({w}) images={n}", flush=True)
EOF
    ) &
done
wait
echo "D1 predictions finished: $(for t in B3 fulls M1; do printf '%s=%s ' $t $(ls $OUT/$t/labels | wc -l); done)"
