#!/bin/bash
# Stage G (one boot, all packages). Baseline to beat: F0_ms4 = 0.576 online.
#   G0  inference-only: scale curve (1536), higher/wider multi-scale sets, conf 0.10 and WBF-IoU variants,
#       strong-but-same member (SWA) under multi-scale. Members unchanged: B3-mixup20 + full-1024-s.
#   G1  training with test-set pseudo labels (F0_ms4 labels, conf >= 0.25, one round):
#       G1a = Train2000 + Test1000(pseudo), G1b = Train2000 + Val600 + Test1000(pseudo); recipe = fulls.
#   G1 ensembles: new models + old two strong models, multi-scale {1024,1280} WBF.
set -e
cd /data/MMD_baseline
PY=/opt/conda/bin/python
DET=runs/detect
B3W=runs/rgbdt/B3-mixup20/weights/best.pt
FLW=runs/rgbdt/full-1024-s/weights/best.pt
SWAW=runs/rgbdt/fulls-swa/weights/swa.pt
L() { echo $DET/$1/labels; }

echo "===== [G0] test image native sizes (sample) ====="
$PY - <<'EOF'
from PIL import Image
import glob, collections
fs = sorted(glob.glob('data/Test1000/visible/*.jpg'))[::25]
print('test sizes:', dict(collections.Counter(Image.open(f).size for f in fs)))
fs = sorted(glob.glob('data/Train2000/visible/*.jpg'))[::100]
print('train sizes:', dict(collections.Counter(Image.open(f).size for f in fs)))
EOF

echo "===== [G0] flip-fuse at 896/1152/1408/1536 (both models), conf-0.10 at 1024/1280, SWA at 1280 ====="
for S in 1536 1408 1152 896; do
    $PY flip_fuse_pack.py --weights $B3W  --out-name B3-flipfuse-$S    --imgsz $S   --conf 0.25 --fuse-iou 0.75
    $PY flip_fuse_pack.py --weights $FLW  --out-name fulls-flipfuse-$S --imgsz $S   --conf 0.25 --fuse-iou 0.75
done
$PY flip_fuse_pack.py --weights $B3W  --out-name B3-ff1024-conf10    --imgsz 1024 --conf 0.10 --fuse-iou 0.75
$PY flip_fuse_pack.py --weights $FLW  --out-name fulls-ff1024-conf10 --imgsz 1024 --conf 0.10 --fuse-iou 0.75
$PY flip_fuse_pack.py --weights $B3W  --out-name B3-ff1280-conf10    --imgsz 1280 --conf 0.10 --fuse-iou 0.75
$PY flip_fuse_pack.py --weights $FLW  --out-name fulls-ff1280-conf10 --imgsz 1280 --conf 0.10 --fuse-iou 0.75
$PY flip_fuse_pack.py --weights $SWAW --out-name fulls-swa-flipfuse-1280 --imgsz 1280 --conf 0.25 --fuse-iou 0.75
echo "G0_INFER_DONE"

echo "===== [G0] WBF variants (CPU) ====="
MS4="$(L C0-flipfuse) $(L fulls-flipfuse) $(L B3-flipfuse-1280) $(L fulls-flipfuse-1280)"
$PY wbf_fuse.py --inputs $(L B3-flipfuse-1536) $(L fulls-flipfuse-1536) --out runs/fuse/G0_ms2_1536/results.zip
$PY wbf_fuse.py --inputs $MS4 $(L B3-flipfuse-1408) $(L fulls-flipfuse-1408) $(L B3-flipfuse-1536) $(L fulls-flipfuse-1536) \
    --out runs/fuse/G0_ms4hi/results.zip
$PY wbf_fuse.py --inputs $(L B3-flipfuse-1280) $(L fulls-flipfuse-1280) $(L B3-flipfuse-1408) $(L fulls-flipfuse-1408) \
    $(L B3-flipfuse-1536) $(L fulls-flipfuse-1536) --out runs/fuse/G0_ms3hi/results.zip
$PY wbf_fuse.py --inputs $MS4 $(L B3-flipfuse-896) $(L fulls-flipfuse-896) $(L B3-flipfuse-1152) $(L fulls-flipfuse-1152) \
    $(L B3-flipfuse-1408) $(L fulls-flipfuse-1408) $(L B3-flipfuse-1536) $(L fulls-flipfuse-1536) --out runs/fuse/G0_ms6/results.zip
$PY wbf_fuse.py --inputs $(L B3-ff1024-conf10) $(L fulls-ff1024-conf10) $(L B3-ff1280-conf10) $(L fulls-ff1280-conf10) \
    --out runs/fuse/G0_ms4_conf10/results.zip
$PY wbf_fuse.py --inputs $MS4 --iou 0.50 --out runs/fuse/G0_ms4_iou50/results.zip
$PY wbf_fuse.py --inputs $MS4 --iou 0.60 --out runs/fuse/G0_ms4_iou60/results.zip
$PY wbf_fuse.py --inputs $MS4 $(L fulls-swa-flipfuse) $(L fulls-swa-flipfuse-1280) --out runs/fuse/G0_ms4_swa3/results.zip
echo "G0_DONE"

echo "===== [G1] pseudo labels + G1a: Train2000 + Test1000(pseudo) ====="
$PY make_pseudo_split.py --pseudo-zip runs/fuse/F0_ms4/results.zip
$PY train_aug.py --run-name G1a-pseudo --data ultralytics/cfg/datasets/splits/g1a_pseudo.yaml \
    --mixup 0.0 --seed 0 --epochs 100 --imgsz 1024 --batch 8 --patience 100
$PY infer_pack.py    --weights runs/rgbdt/G1a-pseudo/weights/best.pt --out-name G1a-best          --imgsz 1024 --conf 0.25
$PY flip_fuse_pack.py --weights runs/rgbdt/G1a-pseudo/weights/best.pt --out-name G1a-flipfuse     --imgsz 1024 --conf 0.25 --fuse-iou 0.75
$PY flip_fuse_pack.py --weights runs/rgbdt/G1a-pseudo/weights/best.pt --out-name G1a-flipfuse-1280 --imgsz 1280 --conf 0.25 --fuse-iou 0.75
echo "G1A_DONE"

echo "===== [G1] G1b: Train2000 + Val600 + Test1000(pseudo); last.pt (val is leaky, monitor only) ====="
$PY train_aug.py --run-name G1b-pseudoall --data ultralytics/cfg/datasets/splits/g1b_pseudoall.yaml \
    --mixup 0.0 --seed 0 --epochs 100 --imgsz 1024 --batch 8 --patience 100
$PY infer_pack.py    --weights runs/rgbdt/G1b-pseudoall/weights/last.pt --out-name G1b-last          --imgsz 1024 --conf 0.25
$PY flip_fuse_pack.py --weights runs/rgbdt/G1b-pseudoall/weights/last.pt --out-name G1b-flipfuse     --imgsz 1024 --conf 0.25 --fuse-iou 0.75
$PY flip_fuse_pack.py --weights runs/rgbdt/G1b-pseudoall/weights/last.pt --out-name G1b-flipfuse-1280 --imgsz 1280 --conf 0.25 --fuse-iou 0.75
echo "G1B_DONE"

echo "===== [G1] ensembles (CPU): new + old strong members, multi-scale {1024,1280} ====="
NEW="$(L G1a-flipfuse) $(L G1a-flipfuse-1280) $(L G1b-flipfuse) $(L G1b-flipfuse-1280)"
$PY wbf_fuse.py --inputs $NEW --out runs/fuse/G1_ens2/results.zip
$PY wbf_fuse.py --inputs $(L G1a-flipfuse) $(L G1a-flipfuse-1280) $MS4 --out runs/fuse/G1_ens3/results.zip
$PY wbf_fuse.py --inputs $NEW $MS4 --out runs/fuse/G1_ens4/results.zip
echo "G_ALL_DONE"
