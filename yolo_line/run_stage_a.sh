#!/bin/bash
# Stage A: deterministic 1700/300 split, then one variant per augmentation knob.
# All variants share the same held-out 300 images, so their best mAP is directly
# comparable. Run with: nohup bash run_stage_a.sh > stage_a.log 2>&1 &
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python
STRAT=ultralytics/cfg/datasets/splits/stratified_1700_300.yaml

echo "########## building stratified split ##########"
$PY make_stratified_split.py

echo "########## A0 baseline (default augmentation) ##########"
$PY train_aug.py --run-name A0-base --data $STRAT

echo "########## A1 mixup=0.15 ##########"
$PY train_aug.py --run-name A1-mixup --data $STRAT --mixup 0.15

echo "########## A2 cutmix=0.10 ##########"
$PY train_aug.py --run-name A2-cutmix --data $STRAT --cutmix 0.10

echo "########## A3 multi_scale=0.25 ##########"
$PY train_aug.py --run-name A3-multiscale --data $STRAT --multi-scale 0.25

echo "########## summary ##########"
$PY summarize.py A0-base A1-mixup A2-cutmix A3-multiscale
echo "STAGE_A_DONE"
