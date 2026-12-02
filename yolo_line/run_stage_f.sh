#!/bin/bash
# Stage F (one boot, all packages). Everything is measured against the online 0.571 of
# F2_wbf2 = WBF(B3-flipfuse, fulls-flipfuse). Four independent levers, each single-variable:
#   F0  inference-only: multi-scale (1280) WBF, weighted-WBF control (does down-weighting a weak
#       member recover the loss?), WBF IoU 0.6 control
#   E3  rare-class repeat-factor sampling (LVIS RFS, t=0.10: tricycle x3.1, boat x1.8, ball x1.6)
#   S1/S2  seed ensembling: same proven recipe, seed 1 / mixup 0 and seed 2 / mixup 0.2
#   P   single-modality detectors (RGB-only, IR-only; full COCO transfer incl. stem) as
#       heterogeneous WBF members (ProbEn-style late fusion)
#   SWA low-LR fine-tune of full-1024-s (10 ep, constant 2e-4, no mosaic) + checkpoint averaging
#   F5  final ensembles over all flip-fused members
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python
DATA=ultralytics/cfg/datasets/splits/full_2000.yaml
DET=runs/detect
B3F=$DET/C0-flipfuse/labels          # B3-mixup20 best + flip fusion  (online 0.560)
FLSF=$DET/fulls-flipfuse/labels      # full-1024-s best + flip fusion (online 0.558)
M1F=$DET/M1-m-flipfuse/labels        # weak member control         (online 0.535)

echo "===== [F0] 1280 inference of the two strongest models (orig + flipfuse) ====="
$PY infer_pack.py --weights runs/rgbdt/B3-mixup20/weights/best.pt --out-name B3-best-1280 --imgsz 1280 --conf 0.25
$PY flip_fuse_pack.py --weights runs/rgbdt/B3-mixup20/weights/best.pt --out-name B3-flipfuse-1280 --imgsz 1280 --conf 0.25 --fuse-iou 0.75
$PY infer_pack.py --weights runs/rgbdt/full-1024-s/weights/best.pt --out-name fulls-best-1280 --imgsz 1280 --conf 0.25
$PY flip_fuse_pack.py --weights runs/rgbdt/full-1024-s/weights/best.pt --out-name fulls-flipfuse-1280 --imgsz 1280 --conf 0.25 --fuse-iou 0.75

echo "===== [F0] WBF variants (CPU) ====="
$PY wbf_fuse.py --inputs $B3F $FLSF $DET/B3-flipfuse-1280/labels $DET/fulls-flipfuse-1280/labels \
    --out runs/fuse/F0_ms4/results.zip
$PY wbf_fuse.py --inputs $DET/B3-flipfuse-1280/labels $DET/fulls-flipfuse-1280/labels \
    --out runs/fuse/F0_ms2/results.zip
$PY wbf_fuse.py --inputs $B3F $FLSF $M1F --weights 1,1,0.5 --out runs/fuse/F0_w3half/results.zip
$PY wbf_fuse.py --inputs $B3F $FLSF --iou 0.60 --out runs/fuse/F0_wbf2_iou6/results.zip
echo "F0_DONE"

echo "===== [E3] repeat-factor sampling list + training (t=0.10) ====="
$PY make_rfs_list.py --t 0.10
$PY train_aug.py --run-name E3-rfs --data ultralytics/cfg/datasets/splits/full_2000_rfs_t010.yaml \
    --mixup 0.0 --seed 0 --epochs 100 --imgsz 1024 --batch 8 --save-period 50
$PY infer_pack.py --weights runs/rgbdt/E3-rfs/weights/best.pt --out-name E3-rfs-best --imgsz 1024 --conf 0.25
$PY flip_fuse_pack.py --weights runs/rgbdt/E3-rfs/weights/best.pt --out-name E3-rfs-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75
echo "E3_DONE"

echo "===== [S1] seed 1 / mixup 0 ====="
$PY train_aug.py --run-name S1-seed1-mix0 --data $DATA --mixup 0.0 --seed 1 --epochs 100 --imgsz 1024 --batch 8
$PY flip_fuse_pack.py --weights runs/rgbdt/S1-seed1-mix0/weights/best.pt --out-name S1-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75
echo "S1_DONE"

echo "===== [S2] seed 2 / mixup 0.2 ====="
$PY train_aug.py --run-name S2-seed2-mix20 --data $DATA --mixup 0.2 --seed 2 --epochs 100 --imgsz 1024 --batch 8
$PY flip_fuse_pack.py --weights runs/rgbdt/S2-seed2-mix20/weights/best.pt --out-name S2-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75
echo "S2_DONE"

echo "===== [P] single-modality layout + RGB-only / IR-only detectors ====="
$PY setup_single_modality.py
$PY train_single.py --run-name P-rgb --data ultralytics/cfg/datasets/single/rgb.yaml
$PY infer_pack.py --weights runs/rgbdt/P-rgb/weights/best.pt --out-name P-rgb-best --imgsz 1024 --conf 0.25
$PY flip_fuse_pack.py --weights runs/rgbdt/P-rgb/weights/best.pt --out-name P-rgb-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75
$PY train_single.py --run-name P-ir --data ultralytics/cfg/datasets/single/ir.yaml --ir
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
