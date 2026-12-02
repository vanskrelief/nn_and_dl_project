#!/bin/bash
# Stage F resume (after the setup_single_modality.py probe bug stopped the chain at 07:30):
# runs the remaining branches P (RGB-only / IR-only), SWA and the final F5 ensembles.
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python
DATA=ultralytics/cfg/datasets/splits/full_2000.yaml
DET=runs/detect
B3F=$DET/C0-flipfuse/labels
FLSF=$DET/fulls-flipfuse/labels

echo "===== [P] single-modality layout + RGB-only / IR-only detectors (resumed) ====="
$PY setup_single_modality.py
$PY train_single.py --run-name P-rgb --data data/single/rgb/rgb.yaml
$PY infer_pack.py --weights runs/rgbdt/P-rgb/weights/best.pt --out-name P-rgb-best --imgsz 1024 --conf 0.25
$PY flip_fuse_pack.py --weights runs/rgbdt/P-rgb/weights/best.pt --out-name P-rgb-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75
$PY train_single.py --run-name P-ir --data data/single/ir/ir.yaml --ir
$PY infer_pack.py --weights runs/rgbdt/P-ir/weights/best.pt --out-name P-ir-best --imgsz 1024 --conf 0.25 --src data/Test1000/infrared
$PY flip_fuse_pack.py --weights runs/rgbdt/P-ir/weights/best.pt --out-name P-ir-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75 --modality infrared
echo "P_DONE"

echo "===== [SWA] low-LR fine-tune of full-1024-s + checkpoint averaging ====="
$PY train_aug.py --run-name fulls-swa --resume-from runs/rgbdt/full-1024-s/weights/last.pt --data $DATA \
    --epochs 10 --lr0 0.0002 --lrf 1.0 --warmup-epochs 0 --mosaic 0 --close-mosaic 0 \
    --save-period 1 --patience 100 --seed 0 --mixup 0.0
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
