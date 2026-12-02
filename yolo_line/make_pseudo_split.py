# -*- coding: utf-8 -*-
"""Stage G: build training splits that add the pseudo-labeled Test1000 to the labeled data.

Pseudo labels = the flip-fused multi-scale WBF package (F0_ms4 = B3+fulls @ {1024,1280}, online 0.576),
already conf >= 0.25. One round only (Kaggle Wheat 2020: a second round with the same teacher did nothing).

Writes
  data/Test1000/labels/<stem>.txt          (refuses to overwrite a non-empty labels dir)
  ultralytics/cfg/datasets/splits/g1a_train.txt   = Train2000 + Test1000(pseudo)            3000
  ultralytics/cfg/datasets/splits/g1b_train.txt   = Train2000 + Val600 + Test1000(pseudo)   3600
  ultralytics/cfg/datasets/splits/g1a_pseudo.yaml / g1b_pseudoall.yaml   (val = Val600; leaky for g1b, monitor only)
"""
import argparse
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent
SPL = ROOT / "ultralytics/cfg/datasets/splits"


def read_list(p):
    return [l.strip() for l in p.read_text().splitlines() if l.strip()]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--pseudo-zip", default="runs/fuse/F0_ms4/results.zip")
    ap.add_argument("--base-yaml", default="full_2000.yaml")
    ap.add_argument("--overwrite", action="store_true", help="replace an existing pseudo-label dir (ours)")
    args = ap.parse_args()

    vis_dir = ROOT / "data/Test1000/visible"
    # test set is 155 jpg + 845 png per modality
    imgs = sorted(p.name for p in vis_dir.iterdir() if p.suffix.lower() in {".jpg", ".jpeg", ".png"})
    assert len(imgs) == 1000, f"expected 1000 test images, got {len(imgs)}"
    for i in imgs[:5] + imgs[-5:]:
        for m in ("infrared", "depth"):
            f = ROOT / "data/Test1000" / m / i
            assert f.is_file(), f"missing {f}"

    lab_dir = ROOT / "data/Test1000/labels"
    if lab_dir.exists() and any(lab_dir.iterdir()):
        if not args.overwrite:
            raise SystemExit(f"{lab_dir} is not empty; refusing to overwrite (pass --overwrite for our own pseudo labels)")
        for f in lab_dir.iterdir():
            f.unlink()
    lab_dir.mkdir(parents=True, exist_ok=True)
    for cache in (ROOT / "data/Test1000").glob("labels*.cache"):
        cache.unlink()

    z = zipfile.ZipFile(ROOT / args.pseudo_zip)
    names = sorted(n for n in z.namelist() if n.endswith(".txt"))
    assert len(names) == 1000, len(names)
    assert {Path(n).stem for n in names} == {Path(i).stem for i in imgs}, "label stems != image stems"
    n_box = 0
    for n in names:
        lines = []
        for l in z.read(n).decode().splitlines():
            if not l.strip():
                continue
            q = l.split()
            assert len(q) == 6, (n, l)                      # submission format: cls cx cy w h conf
            c = int(float(q[0]))
            vals = list(map(float, q[1:5]))
            assert 0 <= c <= 11 and all(0.0 <= v <= 1.0 for v in vals), (n, l)
            lines.append(" ".join(q[:5]))                  # YOLO training labels: cls cx cy w h only
            n_box += 1
        assert len(lines) <= 100, n
        (lab_dir / Path(n).name).write_text("\n".join(lines) + ("\n" if lines else ""))
    print(f"pseudo labels from {args.pseudo_zip}: {len(names)} files, {n_box} boxes ({n_box/1000:.2f}/img)")

    sys.path.insert(0, str(ROOT))
    from ultralytics.data.utils import img2label_paths  # the baseline's patched rule: /visible/ -> /labels/
    p = img2label_paths([str(vis_dir / imgs[0])])[0]
    assert Path(p).is_file(), f"img2label_paths -> {p} (missing)"
    print("img2label_paths check ok:", p)

    base = (SPL / args.base_yaml).read_text()
    train_base = read_list(SPL / "full_train_2000.txt")
    val = read_list(SPL / "multimodal_val_30.txt")
    test = [str(vis_dir / i) for i in imgs]
    assert len(train_base) == 2000 and len(val) == 600 and "full_train_2000.txt" in base
    (SPL / "g1a_train.txt").write_text("\n".join(train_base + test) + "\n")
    (SPL / "g1b_train.txt").write_text("\n".join(train_base + val + test) + "\n")
    for name, lst in (("g1a_pseudo", "g1a_train.txt"), ("g1b_pseudoall", "g1b_train.txt")):
        (SPL / f"{name}.yaml").write_text(base.replace("full_train_2000.txt", lst))
        print(f"wrote {name}.yaml (train={lst}, val=multimodal_val_30.txt)")


if __name__ == "__main__":
    main()
