# -*- coding: utf-8 -*-
"""Parametric inference + results.zip packaging for any trained checkpoint.

Produces a compliant submission: one same-named TXT per test image (empty files
kept for background images), each line `class cx cy w h conf`, flat layout,
archive named results.zip. No TTA (TTA already proved harmful online).

Example
-------
python infer_pack.py --weights runs/rgbdt/A1-mixup/weights/best.pt --out-name A1-mixup-test
"""
import argparse
import zipfile
from pathlib import Path

from ultralytics import YOLO
from multimodal_config import ROOT

TEST_SRC = ROOT / "data/Test1000/visible"


def parse_args():
    p = argparse.ArgumentParser(description="Multimodal inference and packaging")
    p.add_argument("--weights", required=True)
    p.add_argument("--out-name", required=True)
    p.add_argument("--imgsz", type=int, default=1024)
    p.add_argument("--conf", type=float, default=0.25)
    p.add_argument("--iou", type=float, default=0.7, help="NMS IoU threshold")
    p.add_argument("--device", default="0")
    p.add_argument("--src", default="data/Test1000/visible",
                   help="image folder to infer (relative to ROOT); e.g. runs/flip_test/visible "
                        "or data/Test1000/infrared for the IR-only model")
    return p.parse_args()


def validate(labels: Path, src_stems: set):
    issues, over100 = [], []
    txts = sorted(labels.glob("*.txt"))
    missing = src_stems - {t.stem for t in txts}
    if missing:
        issues.append(f"{len(missing)} missing TXT, e.g. {sorted(missing)[:3]}")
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
            cx, cy, w, h, conf = map(float, p[1:])
            if not 0 <= c <= 11:
                issues.append(f"{t.name}: illegal class {c}")
            if any(v < 0 or v > 1 for v in (cx, cy, w, h)):
                issues.append(f"{t.name}: illegal coords")
            if not 0 <= conf <= 1:
                issues.append(f"{t.name}: illegal conf")
    return txts, issues, over100


def main():
    args = parse_args()
    weights = Path(args.weights)
    if not weights.is_file():
        raise FileNotFoundError(f"checkpoint not found: {weights}")

    model = YOLO(str(weights))
    src = Path(args.src)
    if not src.is_absolute():
        src = ROOT / args.src
    if not src.is_dir():
        raise FileNotFoundError(f"source folder not found: {src}")
    for _ in model(source=str(src), stream=True, imgsz=args.imgsz, device=args.device,
                   augment=False,
                   project=str(ROOT / "runs/detect"), name=args.out_name,
                   exist_ok=True, save=False, save_txt=True, save_conf=True,
                   conf=args.conf, iou=args.iou):
        pass

    save_dir = Path(model.predictor.save_dir)
    labels = save_dir / "labels"
    src_stems = {p.stem for p in src.iterdir() if p.is_file()}
    txts, issues, over100 = validate(labels, src_stems)

    result_zip = save_dir / "results.zip"
    if result_zip.exists():
        result_zip.unlink()
    with zipfile.ZipFile(result_zip, "w", zipfile.ZIP_DEFLATED) as z:
        for t in txts:
            z.write(t, t.name)

    print(f"weights       : {weights}")
    print(f"inference dir : {save_dir}")
    print(f"TXT files     : {len(txts)} (expected 1000)")
    print(f"over-100 boxes: {over100 if over100 else 'none'}")
    print(f"validation    : {'PASS, no issues' if not issues else issues[:10]}")
    print(f"results.zip   : {result_zip}  ({result_zip.stat().st_size/1024:.0f} KB)")
    with zipfile.ZipFile(result_zip) as z:
        names = z.namelist()
        print(f"zip entries   : {len(names)}, sample: {names[:3]}")


if __name__ == "__main__":
    main()
