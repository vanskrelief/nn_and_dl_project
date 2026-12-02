# -*- coding: utf-8 -*-
"""Conservative horizontal-flip fusion + results.zip packaging (Stage C0).

Runs inference on the original test images and on horizontally flipped copies,
maps the flipped boxes back to the original frame, and fuses a pair only when
same-class boxes agree at IoU >= fuse-iou (0.75). A fused box uses the average
geometry and average confidence. Original-only boxes are kept; flip-only boxes
are conservatively dropped.

This is deliberately stricter than standard TTA (which proved harmful online):
it only refines high-agreement boxes to improve high-IoU localization, not
recall, and never adds a box that the original image did not detect.
"""
import argparse
import zipfile
from pathlib import Path

import cv2
import numpy as np

from ultralytics import YOLO
from multimodal_config import ROOT

TEST_ROOT = ROOT / "data/Test1000"
VISIBLE_SRC = TEST_ROOT / "visible"
FLIP_ROOT = ROOT / "runs/flip_test"


def parse_args():
    p = argparse.ArgumentParser(description="Conservative flip-fusion inference")
    p.add_argument("--weights", required=True)
    p.add_argument("--out-name", required=True)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--fuse-iou", type=float, default=0.75)
    p.add_argument("--device", default="0")
    p.add_argument("--modality", default="visible", choices=["visible", "infrared"],
                   help="input modality for single-modality models (7-channel models use visible)")
    return p.parse_args()


def build_flipped_images(modality):
    """Create horizontally flipped copies of one modality, preserving dtype."""
    src = TEST_ROOT / modality
    dst = FLIP_ROOT / modality
    dst.mkdir(parents=True, exist_ok=True)
    for f in sorted(src.iterdir()):
        if not f.is_file():
            continue
        out = dst / f.name
        if out.exists():
            continue
        img = cv2.imread(str(f), cv2.IMREAD_UNCHANGED)
        if img is None:
            raise ValueError(f"cannot read {f}")
        cv2.imwrite(str(out), cv2.flip(img, 1))


def xywhn_to_xyxy(boxes):
    x, y, w, h = boxes[:, 0], boxes[:, 1], boxes[:, 2], boxes[:, 3]
    return np.stack([x - w / 2, y - h / 2, x + w / 2, y + h / 2], axis=1)


def iou_matrix(a, b):
    """Pairwise IoU between two Nx4 / Mx4 xyxy arrays."""
    if len(a) == 0 or len(b) == 0:
        return np.zeros((len(a), len(b)))
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = np.maximum(a[:, None, :2], b[None, :, :2])
    rb = np.minimum(a[:, None, 2:], b[None, :, 2:])
    wh = np.clip(rb - lt, 0, None)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area_a[:, None] + area_b[None, :] - inter
    return inter / np.clip(union, 1e-9, None)


def parse_boxes(result):
    if result is None or result.boxes is None or len(result.boxes) == 0:
        return (np.zeros((0, 4)), np.zeros(0), np.zeros(0, dtype=int))
    return (
        result.boxes.xywhn.cpu().numpy(),
        result.boxes.conf.cpu().numpy(),
        result.boxes.cls.cpu().numpy().astype(int),
    )


def fuse_one(a_xy, a_conf, a_cls, b_xy, b_conf, b_cls, fuse_iou):
    """Return a list of (cls, xywhn, conf) after conservative flip fusion."""
    b_xy = b_xy.copy()
    if len(b_xy):
        b_xy[:, 0] = 1.0 - b_xy[:, 0]  # horizontal flip back

    used_a, used_b = set(), set()
    fused = []
    if len(a_cls) + len(b_cls) == 0:
        return []
    for c in np.unique(np.concatenate([a_cls, b_cls])):
        ai = np.where(a_cls == c)[0]
        bi = np.where(b_cls == c)[0]
        if len(ai) == 0 or len(bi) == 0:
            continue
        iou = iou_matrix(xywhn_to_xyxy(a_xy[ai]), xywhn_to_xyxy(b_xy[bi]))
        cand = [(iou[x, y], x, y) for x in range(len(ai)) for y in range(len(bi))]
        cand.sort(reverse=True)
        for v, x, y in cand:
            if v < fuse_iou:
                break
            ga, gb = ai[x], bi[y]
            if ga in used_a or gb in used_b:
                continue
            used_a.add(ga)
            used_b.add(gb)
            geo = (a_xy[ga] + b_xy[gb]) / 2.0
            cf = (a_conf[ga] + b_conf[gb]) / 2.0
            fused.append((int(c), geo, float(cf)))

    out = [(int(a_cls[i]), a_xy[i], float(a_conf[i]))
           for i in range(len(a_xy)) if i not in used_a]
    out.extend(fused)
    out.sort(key=lambda t: t[2], reverse=True)
    return out[:100]


def validate_and_zip(labels, src_stems):
    issues, over100 = [], []
    txts = sorted(labels.glob("*.txt"))
    missing = src_stems - {t.stem for t in txts}
    if missing:
        issues.append(f"{len(missing)} missing TXT")
    for t in txts:
        lines = [ln for ln in t.read_text().splitlines() if ln.strip()]
        if len(lines) > 100:
            over100.append(t.name)
        for ln in lines:
            p = ln.split()
            if len(p) != 6:
                issues.append(f"{t.name}: field count {len(p)}")
                continue
            c = int(float(p[0]))
            vals = list(map(float, p[1:]))
            if not 0 <= c <= 11 or any(v < 0 or v > 1 for v in vals):
                issues.append(f"{t.name}: illegal value")
    result_zip = labels.parent / "results.zip"
    if result_zip.exists():
        result_zip.unlink()
    with zipfile.ZipFile(result_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for t in txts:
            z.write(t, t.name)
    return txts, issues, over100, result_zip


def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_file():
        raise FileNotFoundError(f"checkpoint not found: {weights}")

    print(f"building flipped copies of the {args.modality} modality ...")
    build_flipped_images(args.modality)
    src_dir = TEST_ROOT / args.modality

    model = YOLO(str(weights))
    print("inferring original images ...")
    res_a = model.predict(source=str(src_dir), imgsz=args.imgsz, device=args.device,
                          augment=False, conf=args.conf, verbose=False)
    print("inferring flipped images ...")
    res_b = model.predict(source=str(FLIP_ROOT / args.modality), imgsz=args.imgsz,
                          device=args.device, augment=False, conf=args.conf, verbose=False)

    map_a = {Path(r.path).stem: r for r in res_a}
    map_b = {Path(r.path).stem: r for r in res_b}

    out_dir = ROOT / "runs/detect" / args.out_name
    labels = out_dir / "labels"
    labels.mkdir(parents=True, exist_ok=True)

    stems = sorted(p.stem for p in src_dir.iterdir() if p.is_file())
    for stem in stems:
        a_xy, a_cf, a_cl = parse_boxes(map_a.get(stem))
        b_xy, b_cf, b_cl = parse_boxes(map_b.get(stem))
        boxes = fuse_one(a_xy, a_cf, a_cl, b_xy, b_cf, b_cl, args.fuse_iou)
        with open(labels / f"{stem}.txt", "w") as fh:
            for c, geo, cf in boxes:
                fh.write(f"{c} {geo[0]:.6f} {geo[1]:.6f} {geo[2]:.6f} {geo[3]:.6f} {cf:.6f}\n")

    src_stems = set(stems)
    txts, issues, over100, result_zip = validate_and_zip(labels, src_stems)
    print(f"weights       : {weights}")
    print(f"TXT files     : {len(txts)} (expected 1000)")
    print(f"over-100 boxes: {over100 if over100 else 'none'}")
    print(f"validation    : {'PASS, no issues' if not issues else issues[:10]}")
    print(f"results.zip   : {result_zip} ({result_zip.stat().st_size/1024:.0f} KB)")
    with zipfile.ZipFile(result_zip) as z:
        print(f"zip entries   : {len(z.namelist())}")


if __name__ == "__main__":
    main()
