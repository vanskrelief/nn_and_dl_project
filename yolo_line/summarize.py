# -*- coding: utf-8 -*-
"""Summarize best held-out mAP across training runs from their results.csv.

Usage: python summarize.py A0-base A1-mixup A2-cutmix A3-multiscale
"""
import csv
import sys
from pathlib import Path

from multimodal_config import ROOT


def find_col(fieldnames, *needles):
    for name in fieldnames:
        n = name.strip().lower()
        if all(nd in n for nd in needles):
            return name
    return None


def main(runs):
    rows = []
    for run in runs:
        csv_path = ROOT / "runs/rgbdt" / run / "results.csv"
        if not csv_path.is_file():
            rows.append((run, None, None, None, None))
            continue
        with open(csv_path, newline="") as f:
            reader = csv.DictReader(f)
            fields = reader.fieldnames
            col95 = find_col(fields, "map50-95")
            col50 = find_col(fields, "map50")
            col_ep = find_col(fields, "epoch")
            best95, best50, best_ep = -1.0, None, None
            last_ep = None
            for r in reader:
                ep = int(round(float(r[col_ep]))) if col_ep else None
                v95 = float(r[col95]) if col95 else float("nan")
                v50 = float(r[col50]) if col50 else float("nan")
                last_ep = ep
                if v95 > best95:
                    best95, best50, best_ep = v95, v50, ep
            rows.append((run, best95, best50, best_ep, last_ep))

    print(f"{'run':<16}{'best mAP50-95':>14}{'mAP50':>9}{'@epoch':>8}{'last ep':>9}")
    for run, b95, b50, bep, last in rows:
        if b95 is None:
            print(f"{run:<16}{'no results.csv':>14}")
        else:
            print(f"{run:<16}{b95:>14.4f}{b50:>9.4f}{str(bep):>8}{str(last):>9}")


if __name__ == "__main__":
    if len(sys.argv) < 2:
        raise SystemExit("provide at least one run name")
    main(sys.argv[1:])
