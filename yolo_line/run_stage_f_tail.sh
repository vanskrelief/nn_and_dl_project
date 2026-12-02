#!/bin/bash
# Stage F tail v2: the SWA fine-tune itself (AdamW @ 2e-5, 10 epochs, mAP 0.766-0.773) is done and its
# per-epoch checkpoints (epoch0..epoch9.pt, 0-based) are on disk; only the averaging failed
# (ckpt['model'] is None in per-epoch checkpoints + 0/1-based name mix-up). Resume from averaging.
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python
DET=runs/detect
B3F=$DET/C0-flipfuse/labels
FLSF=$DET/fulls-flipfuse/labels

echo "===== [SWA v2 tail] average csv-epochs 3-10 of fulls-swa, flip-fuse package ====="
$PY swa_average.py --run fulls-swa --epochs 3-10
$PY flip_fuse_pack.py --weights runs/rgbdt/fulls-swa/weights/swa.pt --out-name fulls-swa-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75
echo "SWA_DONE"

echo "===== [F5] ensembles over all flip-fused members ====="
S1F=$DET/S1-flipfuse/labels
S2F=$DET/S2-flipfuse/labels
PRF=$DET/P-rgb-flipfuse/labels
PIF=$DET/P-ir-flipfuse/labels
SWAF=$DET/fulls-swa-flipfuse/labels
$PY wbf_fuse.py --inputs $B3F $FLSF $S1F $S2F --out runs/fuse/F5_seeds4/results.zip
$PY wbf_fuse.py --inputs $B3F $FLSF $S1F --out runs/fuse/F5_seeds3/results.zip
$PY wbf_fuse.py --inputs $B3F $FLSF $PRF $PIF --weights 1,1,0.7,0.7 --out runs/fuse/F5_modal4w/results.zip
$PY wbf_fuse.py --inputs $B3F $FLSF $PRF $PIF --out runs/fuse/F5_modal4u/results.zip
$PY wbf_fuse.py --inputs $B3F $FLSF $S1F $S2F $PRF $PIF --weights 1,1,1,1,0.7,0.7 --out runs/fuse/F5_all6/results.zip
$PY wbf_fuse.py --inputs $B3F $FLSF $SWAF --out runs/fuse/F5_swa3/results.zip
echo "F_ALL_DONE"
