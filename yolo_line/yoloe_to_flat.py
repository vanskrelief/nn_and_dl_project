# -*- coding: utf-8 -*-
"""Convert a YOLOE checkpoint (needs newer ultralytics classes to unpickle) into a
plain flat state-dict checkpoint that any ultralytics version can partially load:

    {'model': {key: float32 tensor, ...}, 'source': <name>, 'note': ...}

Usage: python yoloe_to_flat.py yoloe-11s-seg.pt
Output: yoloe-11s-seg.flat.pt next to the input.
"""
import sys
from collections import OrderedDict
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from check_yoloe_compat import _PickleStub, flatten  # noqa: E402


def main():
    src = Path(sys.argv[1])
    dst = src.with_suffix(".flat.pt")
    ck = torch.load(src, map_location="cpu", weights_only=False, pickle_module=_PickleStub())
    flat = flatten(ck["model"])
    sd = OrderedDict((k, v.float().clone()) for k, v in flat.items())
    n = sum(v.numel() for v in sd.values())
    out = {"model": sd, "source": src.name,
           "note": "flat float32 state dict extracted from a YOLOE checkpoint for partial loading"}
    torch.save(out, dst)
    print(f"wrote {dst} : {len(sd)} tensors, {n/1e6:.2f}M params, {dst.stat().st_size/1e6:.1f} MB")


if __name__ == "__main__":
    main()
