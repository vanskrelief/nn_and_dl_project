# -*- coding: utf-8 -*-
"""Label-noise diagnosis: compare K models' predictions on the TRAINING images with GT labels.

Categories (all on the official training set only; test data untouched):
  uncovered   - GT box with no prediction of any class (IoU>=0.3, conf>=0.25) from any model
  conflict    - GT matched (IoU>=0.5, conf>=0.5) by >=2 models, all with a class != GT class
  loose       - GT matched same-class by >=2 models (conf>=0.5) with mean IoU in [0.3, 0.6)
  missing     - reference-model prediction (conf>=0.6) confirmed by >=1 other model (same class,
                IoU>=0.7, conf>=0.5) with NO GT of any class within IoU 0.3  -> likely unlabelled object
Usage:
  python diag_label_noise.py --pred-dirs <B3 labels> <fulls labels> <M1 labels> --out report.txt
"""
import argparse
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np

from wbf_fuse import iou_matrix, read_labels

NAMES = ["person", "boat", "animal", "seat", "sign", "bicycle", "car",
         "ball", "light", "garbage can", "uav", "tricycle"]


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--pred-dirs", nargs="+", required=True)
    p.add_argument("--gt-dir", default="data/Train2000/labels")
    p.add_argument("--out", default="runs/diag/label_noise_report.txt")
    return p.parse_args()


def read_gt(d):
    """GT labels: 5 columns (cls cx cy w h), conf padded with 1.0; 6-column files also accepted."""
    out = {}
    for t in Path(d).glob("*.txt"):
        rows = []
        for ln in t.read_text().splitlines():
            p = ln.split()
            if len(p) == 5:
                rows.append([float(p[0])] + [float(x) for x in p[1:]] + [1.0])
            elif len(p) == 6:
                rows.append([float(p[0])] + [float(x) for x in p[1:]])
        out[t.stem] = np.array(rows, dtype=np.float64).reshape(-1, 6)
    return out


def main():
    a = parse_args()
    preds = [read_labels(d) for d in a.pred_dirs]
    K = len(preds)
    gt = read_gt(a.gt_dir)
    if not sum(len(v) for v in gt.values()):
        raise SystemExit(f"no GT boxes parsed from {a.gt_dir}")
    stems = sorted(gt)
    tot = Counter()
    per_cls = defaultdict(Counter)
    lines_missing, lines_conflict, lines_loose = [], [], []
    for s in stems:
        g = gt[s]
        P = [preds[k].get(s, np.zeros((0, 6))) for k in range(K)]
        conf = [p[:, 5] for p in P]
        strong = [p[p[:, 5] >= 0.5] for p in P]
        for gi, gb in enumerate(g):
            c = int(gb[0]); tot["gt"] += 1; per_cls[c]["gt"] += 1
            # --- uncovered: any prediction of any class with IoU>=0.3
            best_any = 0.0
            for p in P:
                if len(p):
                    best_any = max(best_any, iou_matrix(gb[None, 1:5], p[:, 1:5])[0].max())
            if best_any < 0.3:
                tot["uncovered"] += 1; per_cls[c]["uncovered"] += 1
                continue
            # --- same-class / other-class matches from strong predictions (conf>=0.5)
            same_ious, other_classes = [], Counter()
            for sp in strong:
                if len(sp):
                    ious = iou_matrix(gb[None, 1:5], sp[:, 1:5])[0]
                    m = ious >= 0.5
                    for iou, cls in zip(ious[m], sp[m, 0].astype(int)):
                        (same_ious.append(iou) if cls == c else other_classes.update([cls]))
            if len(same_ious) == 0 and sum(other_classes.values()) >= 2 and len(other_classes) >= 1:
                # matched by >=2 strong predictions, none with the GT class
                if min(2, K) >= 2:
                    tot["conflict"] += 1; per_cls[c]["conflict"] += 1
                    lines_conflict.append(f"{s}: GT {NAMES[c]} box={gb[1:5].round(3).tolist()} -> predicted {dict(other_classes)}")
            elif len(same_ious) >= 2 and np.mean(same_ious) < 0.6:
                tot["loose"] += 1; per_cls[c]["loose"] += 1
                lines_loose.append(f"{s}: GT {NAMES[c]} box={gb[1:5].round(3).tolist()} meanIoU={np.mean(same_ious):.2f}")
        # --- missing-annotation candidates (reference model = first dir)
        if len(P[0]) and len(g):
            cand = P[0][P[0][:, 5] >= 0.6]
            gious = iou_matrix(cand[:, 1:5], g[:, 1:5]) if len(cand) else np.zeros((0, len(g)))
            for i, r in enumerate(cand):
                if gious[i].max() >= 0.3:
                    continue
                confirmed = 0
                for k in range(1, K):
                    q = P[k]
                    q = q[(q[:, 0] == r[0]) & (q[:, 5] >= 0.5)]
                    if len(q) and iou_matrix(r[None, 1:5], q[:, 1:5])[0].max() >= 0.7:
                        confirmed += 1
                if confirmed >= 1:
                    tot["missing"] += 1; per_cls[int(r[0])]["missing"] += 1
                    lines_missing.append(f"{s}: pred {NAMES[int(r[0])]} conf={r[5]:.2f} box={r[1:5].round(3).tolist()} confirmed_by={confirmed}")
    out = Path(a.out); out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        w = lambda t="": (print(t), f.write(t + "\n"))
        w(f"models={K} images={len(stems)} gt_boxes={tot['gt']}")
        w(f"uncovered GT (no pred any class IoU>=0.3): {tot['uncovered']} ({100*tot['uncovered']/tot['gt']:.2f}%)")
        w(f"class-conflict GT (>=2 strong preds, other class): {tot['conflict']} ({100*tot['conflict']/tot['gt']:.2f}%)")
        w(f"loose GT (>=2 same-class strong preds, meanIoU<0.6): {tot['loose']} ({100*tot['loose']/tot['gt']:.2f}%)")
        w(f"missing-annotation candidates (conf>=0.6 + cross-model confirm, no GT): {tot['missing']}")
        w("")
        w(f"{'class':12s} {'gt':>6s} {'uncovered':>9s} {'conflict':>8s} {'loose':>6s} {'missing':>7s}")
        for c in range(12):
            pc = per_cls[c]
            w(f"{NAMES[c]:12s} {pc['gt']:6d} {pc['uncovered']:9d} {pc['conflict']:8d} {pc['loose']:6d} {pc['missing']:7d}")
        for title, L in [("MISSING candidates", lines_missing), ("CLASS-CONFLICT candidates", lines_conflict), ("LOOSE candidates", lines_loose)]:
            w("\n== " + title + " ==")
            for ln in L:
                w(ln)
    print(f"report -> {out}")


if __name__ == "__main__":
    main()
