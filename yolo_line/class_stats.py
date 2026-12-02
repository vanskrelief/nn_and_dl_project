# -*- coding: utf-8 -*-
"""Per-class image/instance frequencies of the official training set and LVIS-style
repeat factors r_c = max(1, sqrt(t / f_c)) for several thresholds t."""
import collections
import glob
import math
import os

ROOT = os.path.dirname(os.path.abspath(__file__))
NAMES = ['person', 'boat', 'animal', 'seat', 'sign', 'bicycle', 'car',
         'ball', 'light', 'garbage can', 'uav', 'tricycle']
img_cnt, box_cnt, n = collections.Counter(), collections.Counter(), 0
for t in glob.glob(os.path.join(ROOT, 'data', 'Train2000', 'labels', '*.txt')):
    n += 1
    cls = set()
    for ln in open(t):
        p = ln.split()
        if len(p) >= 5:
            c = int(float(p[0]))
            cls.add(c)
            box_cnt[c] += 1
    for c in cls:
        img_cnt[c] += 1
print(f"images={n}")
print(f"{'class':12s} {'imgs':>5s} {'f_img':>6s} {'boxes':>6s}   r(t=.10)  r(t=.06)  r(t=.03)")
for c in range(12):
    f = img_cnt[c] / n
    rs = [max(1.0, math.sqrt(t / f)) for t in (0.10, 0.06, 0.03)]
    print(f"{NAMES[c]:12s} {img_cnt[c]:5d} {f:6.4f} {box_cnt[c]:6d}   "
          f"{rs[0]:6.2f}    {rs[1]:6.2f}    {rs[2]:6.2f}")
