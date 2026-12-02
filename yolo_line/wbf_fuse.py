# -*- coding: utf-8 -*-
"""Weighted Boxes Fusion (WBF) over several prediction label folders -> compliant results.zip.

Each --inputs folder holds one TXT per test image with lines `cls cx cy w h conf`
(the ultralytics save_txt/save_conf layout used by infer_pack.py).

Algorithm (Solovyev et al. 2019): per image and class, boxes sorted by score are
greedily clustered by IoU>iou_thr against the running weighted-mean box; cluster box =
score-weighted coordinate average; cluster score = mean(score) * min(n_models, len)/n_models.
Single-model clusters with score < skip_box_thr are dropped. Output capped at 100 boxes/img.

Example
-------
python wbf_fuse.py --inputs runs/detect/A/labels runs/detect/B/labels \
    --weights 1.0,1.0 --out runs/fuse/F1/results.zip
"""
import argparse
import zipfile
from pathlib import Path

import numpy as np


def parse_args():
    p = argparse.ArgumentParser(description="WBF fusion of label folders")
    p.add_argument("--inputs", nargs="+", required=True, help="label folders (each 1000 txt)")
    p.add_argument("--weights", default=None, help="comma list of model weights, default all 1")
    p.add_argument("--iou", type=float, default=0.55, help="WBF IoU threshold")
    p.add_argument("--skip-box-thr", type=float, default=0.0, help="drop single-model clusters below this rescaled score")
    p.add_argument("--conf-thr", type=float, default=0.005, help="drop fused boxes below this score")
    p.add_argument("--max-boxes", type=int, default=100)
    p.add_argument("--out", required=True, help="output results.zip path")
    return p.parse_args()


def read_labels(d):
    out = {}
    for t in Path(d).glob("*.txt"):
        rows = []
        for ln in t.read_text().splitlines():
            p = ln.split()
            if len(p) == 6:
                rows.append([float(p[0])] + [float(x) for x in p[1:]])
        out[t.stem] = np.array(rows, dtype=np.float64).reshape(-1, 6)
    return out


def iou_matrix(a, b):
    """a: (N,4) xywh, b: (M,4) xywh -> (N,M) IoU."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    ax1, ay1, ax2, ay2 = a[:, 0] - a[:, 2] / 2, a[:, 1] - a[:, 3] / 2, a[:, 0] + a[:, 2] / 2, a[:, 1] + a[:, 3] / 2
    bx1, by1, bx2, by2 = b[:, 0] - b[:, 2] / 2, b[:, 1] - b[:, 3] / 2, b[:, 0] + b[:, 2] / 2, b[:, 1] + b[:, 3] / 2
    iw = np.clip(np.minimum(ax2[:, None], bx2[None, :]) - np.maximum(ax1[:, None], bx1[None, :]), 0, None)
    ih = np.clip(np.minimum(ay2[:, None], by2[None, :]) - np.maximum(ay1[:, None], by1[None, :]), 0, None)
    inter = iw * ih
    area_a = (ax2 - ax1) * (ay2 - ay1)
    area_b = (bx2 - bx1) * (by2 - by1)
    return inter / (area_a[:, None] + area_b[None, :] - inter + 1e-9)


def wbf_image(preds, weights, iou_thr, skip_thr, n_models):
    """preds: list of (K_i,6) arrays [cls,cx,cy,w,h,conf]; returns fused (K,6)."""
    allb = []
    for k, (p, w) in enumerate(zip(preds, weights)):
        for r in p:
            allb.append([int(r[0]), r[1], r[2], r[3], r[4], r[5] * w, k])
    if not allb:
        return np.zeros((0, 6))
    allb = np.array(allb)
    fused = []
    for c in np.unique(allb[:, 0]).astype(int):
        bc = allb[allb[:, 0] == c]
        order = np.argsort(-bc[:, 5], kind="stable")
        clusters = []  # each: dict(boxes=(n,4), scores=(n,), wsum, models=set)
        for idx in order:
            box, score, mid = bc[idx, 1:5], bc[idx, 5], bc[idx, 6]
            placed = False
            for cl in clusters:
                if iou_matrix(box[None, :], cl["mean"][None, :])[0, 0] > iou_thr:
                    cl["boxes"].append(box); cl["scores"].append(score); cl["models"].add(mid)
                    s = np.array(cl["scores"]); cl["mean"] = (np.array(cl["boxes"]) * s[:, None]).sum(0) / s.sum()
                    placed = True
                    break
            if not placed:
                clusters.append({"boxes": [box], "scores": [score], "models": {mid}, "mean": box.copy()})
        for cl in clusters:
            s = np.array(cl["scores"])
            score = s.mean() * min(n_models, len(cl["models"])) / n_models
            if len(cl["models"]) == 1 and score < skip_thr:
                continue
            if score < 1e-6:
                continue
            coords = (np.array(cl["boxes"]) * s[:, None]).sum(0) / s.sum()
            fused.append([c, *coords, score])
    fused = np.array(fused).reshape(-1, 6)
    fused = fused[np.argsort(-fused[:, 5], kind="stable")]
    return fused


def main():
    args = parse_args()
    n = len(args.inputs)
    weights = [float(x) for x in args.weights.split(",")] if args.weights else [1.0] * n
    if len(weights) != n:
        raise ValueError("--weights count must match --inputs")
    data = [read_labels(d) for d in args.inputs]
    stems = sorted(set().union(*[set(d) for d in data]))
    missing = [(i, s) for i, d in enumerate(data) for s in stems if s not in d]
    print(f"inputs={n} images={len(stems)} missing_entries={len(missing)}")

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmp = out.parent / "labels"
    tmp.mkdir(exist_ok=True)
    n_boxes = 0
    for s in stems:
        preds = [d.get(s, np.zeros((0, 6))) for d in data]
        f = wbf_image(preds, weights, args.iou, args.skip_box_thr, n)
        if args.conf_thr > 0:
            f = f[f[:, 5] >= args.conf_thr]
        f = f[: args.max_boxes]
        n_boxes += len(f)
        lines = [f"{int(r[0])} {r[1]:.6f} {r[2]:.6f} {r[3]:.6f} {r[4]:.6f} {r[5]:.6f}" for r in f]
        (tmp / f"{s}.txt").write_text("\n".join(lines) + ("\n" if lines else ""))
    if out.exists():
        out.unlink()
    with zipfile.ZipFile(out, "w", zipfile.ZIP_DEFLATED) as z:
        for s in stems:
            z.write(tmp / f"{s}.txt", f"{s}.txt")
    print(f"boxes total={n_boxes}  per-image mean={n_boxes/len(stems):.2f}")
    print(f"wrote {out}  ({out.stat().st_size/1024:.0f} KB)  entries={len(stems)}")


if __name__ == "__main__":
    main()
