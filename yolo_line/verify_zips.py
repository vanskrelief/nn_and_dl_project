# -*- coding: utf-8 -*-
"""Verify submission zips: 1000 flat txt entries, legal fields, <=100 boxes, box totals."""
import glob
import hashlib
import os
import sys
import zipfile

root = sys.argv[1] if len(sys.argv) > 1 else r"D:\HuaweiMoveData\Users\qq223\Desktop\神经网络与深度学习\NN_DL_project"
for p in sorted(glob.glob(os.path.join(root, "results_*.zip"))):
    with open(p, "rb") as f:
        md5 = hashlib.md5(f.read()).hexdigest()
    z = zipfile.ZipFile(p)
    names = z.namelist()
    bad_names = [n for n in names if "/" in n or "\\" in n or not n.endswith(".txt")]
    issues, n_boxes, over = [], 0, []
    for n in names:
        lines = [l for l in z.read(n).decode().splitlines() if l.strip()]
        if len(lines) > 100:
            over.append(n)
        for l in lines:
            q = l.split()
            if len(q) != 6:
                issues.append(n)
                continue
            c = int(float(q[0]))
            vals = list(map(float, q[1:]))
            if not 0 <= c <= 11 or any(v < 0 or v > 1 for v in vals):
                issues.append(n)
        n_boxes += len(lines)
    print(f"{os.path.basename(p):30s} entries={len(names)} badnames={len(bad_names)} "
          f"boxes={n_boxes} over100={len(over)} issues={len(issues)} md5={md5}")
