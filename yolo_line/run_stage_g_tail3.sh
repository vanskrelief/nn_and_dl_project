#!/bin/bash
# Stage G tail v3. Finding: Val600 (multimodal_val_30.txt) is a SUBSET of full_train_2000.txt, so the
# baseline already trains on all 2000 labeled images and the local val is leaky for every fulls-recipe
# model; G1b/G1c (add Val600) would be no-ops. Use the slot for a clean single-variable run instead:
# L1 = fulls recipe with epochs 150 (fulls best was the LAST epoch, 0.756@90 -> 0.769@99: not converged).
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python
DET=runs/detect
L() { echo $DET/$1/labels; }
MS4="$(L C0-flipfuse) $(L fulls-flipfuse) $(L B3-flipfuse-1280) $(L fulls-flipfuse-1280)"
G1A="$(L G1a-flipfuse) $(L G1a-flipfuse-1280)"

echo "===== [L1] fulls recipe, 150 epochs (single variable vs full-1024-s) ====="
$PY train_aug.py --run-name L1-ep150 --data ultralytics/cfg/datasets/splits/full_2000.yaml \
    --mixup 0.0 --seed 0 --epochs 150 --imgsz 1024 --batch 8 --patience 1000
$PY infer_pack.py    --weights runs/rgbdt/L1-ep150/weights/best.pt --out-name L1-best          --imgsz 1024 --conf 0.25
$PY flip_fuse_pack.py --weights runs/rgbdt/L1-ep150/weights/best.pt --out-name L1-flipfuse     --imgsz 1024 --conf 0.25 --fuse-iou 0.75
$PY flip_fuse_pack.py --weights runs/rgbdt/L1-ep150/weights/best.pt --out-name L1-flipfuse-1280 --imgsz 1280 --conf 0.25 --fuse-iou 0.75
echo "L1_DONE"

echo "===== [G1] ensembles (CPU): new models + old two strong members, multi-scale {1024,1280} ====="
NEW="$G1A $(L L1-flipfuse) $(L L1-flipfuse-1280)"
$PY wbf_fuse.py --inputs $NEW --out runs/fuse/G1_ens2/results.zip
$PY wbf_fuse.py --inputs $G1A $MS4 --out runs/fuse/G1_ens3a/results.zip
$PY wbf_fuse.py --inputs $(L L1-flipfuse) $(L L1-flipfuse-1280) $MS4 --out runs/fuse/G1_ens3l/results.zip
$PY wbf_fuse.py --inputs $NEW $MS4 --out runs/fuse/G1_ens4/results.zip
echo "G_ALL_DONE"
