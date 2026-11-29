#!/bin/bash
# Stage B: full 2000 images, s model, imgsz 1024, 100 epochs, only mixup strength
# differs. Each variant saves an epoch50 checkpoint for the 50-vs-best comparison.
# After all training finishes it automatically runs the 6-pack inference script.
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python
FULL=ultralytics/cfg/datasets/splits/full_2000.yaml

echo "########## B1 mixup=0.15 ##########"
$PY train_aug.py --run-name B1-mixup15 --data $FULL --mixup 0.15 --save-period 50

echo "########## B2 mixup=0.10 ##########"
$PY train_aug.py --run-name B2-mixup10 --data $FULL --mixup 0.10 --save-period 50

echo "########## B3 mixup=0.20 ##########"
$PY train_aug.py --run-name B3-mixup20 --data $FULL --mixup 0.20 --save-period 50

echo "########## training done, running 6-pack inference ##########"
bash infer_stage_b.sh
echo STAGE_B_ALL_DONE
