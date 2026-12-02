# -*- coding: utf-8 -*-
"""Average late checkpoints of one run into a single SWA / checkpoint-averaged model.

Reference: "SWA Object Detection" (Zhang et al., 2020): extra epochs at a (cyclical or
constant) LR, then average the checkpoints -> ~+1 AP on COCO without inference cost.
Ultralytics checkpoints store the EMA weights as a pickled module under ckpt['ema']; we
average their float state dicts and write them back into both 'ema' and 'model' of a
template checkpoint, dropping the optimizer state.

Usage
-----
python swa_average.py --run fulls-swa --epochs 3-10            # -> runs/rgbdt/fulls-swa/weights/swa.pt
python swa_average.py --run fulls-swa --epochs 1,2,3,4,5 --out swa5.pt
"""
import argparse
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent


def parse_epoch_list(spec):
    out = []
    for part in spec.split(","):
        part = part.strip()
        if "-" in part:
            a, b = part.split("-")
            out.extend(range(int(a), int(b) + 1))
        elif part:
            out.append(int(part))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--run", required=True, help="run name under runs/rgbdt")
    ap.add_argument("--epochs", default="3-10", help="e.g. 3-10 or 3,4,5")
    ap.add_argument("--out", default="swa.pt")
    args = ap.parse_args()

    wdir = ROOT / "runs/rgbdt" / args.run / "weights"
    epochs = parse_epoch_list(args.epochs)
    # results.csv numbers epochs from 1; ultralytics names per-epoch checkpoints epoch{N-1}.pt
    # (0-based, i.e. the file written AFTER csv-epoch N is epoch{N-1}.pt). Detect the convention
    # from the last csv epoch instead of guessing per file (epoch3.pt exists under both).
    n_csv = 0
    csv = ROOT / "runs/rgbdt" / args.run / "results.csv"
    if csv.is_file():
        n_csv = sum(1 for _ in open(csv)) - 1
    if (wdir / f"epoch{n_csv}.pt").is_file():
        base = 0   # 1-based file names
    elif (wdir / f"epoch{n_csv - 1}.pt").is_file():
        base = -1  # 0-based file names (ultralytics default)
    else:
        raise SystemExit(f"cannot tell checkpoint naming in {wdir} (csv epochs={n_csv})")
    files = [wdir / f"epoch{e + base}.pt" for e in epochs]
    missing = [f.name for f in files if not f.is_file()]
    if missing:
        raise SystemExit(f"missing checkpoints: {missing}")
    print(f"csv epochs {epochs[0]}-{epochs[-1]} (n_csv={n_csv}) -> files:", [f.name for f in files])

    avg, template = None, None
    for f in files:
        ck = torch.load(str(f), map_location="cpu", weights_only=False)
        src = ck.get("ema") if ck.get("ema") is not None else ck["model"]  # per-epoch ckpts keep weights in 'ema' only
        if template is None:
            template = ck
        sd = {k: v.float() for k, v in src.state_dict().items()}
        avg = sd if avg is None else {k: avg[k] + sd[k] for k in avg}
        print(f"  loaded {f.name}: epoch={ck.get('epoch')} n_tensors={len(sd)}")
    avg = {k: v / len(files) for k, v in avg.items()}

    import copy
    swa_model = copy.deepcopy(src).float()
    swa_model.load_state_dict(avg)
    # make the file usable by any loader: 'ema' first for attempt_load_one_weight, 'model' as fallback
    template["ema"] = swa_model
    template["model"] = copy.deepcopy(swa_model).half()
    template.pop("optimizer", None)
    for k in ("best_fitness", "updates"):
        template[k] = None
    template["epoch"] = -1
    template["swa_epochs"] = epochs
    out = wdir / args.out
    torch.save(template, str(out))
    print(f"averaged {len(files)} checkpoints -> {out} ({out.stat().st_size/1e6:.1f} MB)")


if __name__ == "__main__":
    main()
