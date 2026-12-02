#!/bin/bash
# Phase 0: zero-training diagnostics on n1770 (GPU ~5-8 min), then E-stage training starts.
cd /data/MMD_baseline
PY=/opt/conda/bin/python
echo "===== D1 train-set predictions (3 models, legacy depth) ====="
bash diag_train_pred.sh
echo "===== D1 label-noise report ====="
$PY diag_label_noise.py --pred-dirs runs/diag/train_pred/B3/labels runs/diag/train_pred/fulls/labels runs/diag/train_pred/M1/labels --out runs/diag/label_noise_report.txt
echo "===== re-infer full-1024-s best (online 0.553 reference) ====="
$PY infer_pack.py --weights runs/rgbdt/full-1024-s/weights/best.pt --out-name fulls-best --imgsz 1024 --conf 0.25
echo "===== D3 clean-holdout subset val (A1-mixup best): all / png / jpg ====="
$PY diag_subset_val.py runs/rgbdt/A1-mixup/weights/best.pt 1024
echo "P0_DONE"
