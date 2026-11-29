# -*- coding: utf-8 -*-
"""Check how many layers of a YOLOE-11 checkpoint (Objects365-pretrained, YOLO11 arch)
can be partially loaded into our rgbdt-fusion-yolo11 yaml. Runs on CPU.

Usage:  python check_yoloe_compat.py yoloe-11s-seg.pt [rgbdt-fusion-yolo11s.yaml]
"""
import pickle
import sys
from collections import OrderedDict
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))


class _Stub:
    """Placeholder for classes that do not exist in this (older) ultralytics."""

    def __setstate__(self, state):
        if isinstance(state, dict):
            self.__dict__.update(state)
        else:
            self.__dict__["_state"] = state


class _StubUnpickler(pickle.Unpickler):
    def __init__(self, *a, **k):
        super().__init__(*a)

    def find_class(self, module, name):
        try:
            return super().find_class(module, name)
        except Exception:
            return type(name, (_Stub,), {})


class _PickleStub:
    Unpickler = _StubUnpickler
    load = staticmethod(pickle.load)
    __name__ = "pickle_stub"

    def __getattr__(self, n):
        return getattr(pickle, n)


def flatten(module, prefix=""):
    """Walk an (possibly stubbed) nn.Module tree and collect parameters + buffers."""
    out = OrderedDict()
    d = module.__dict__
    for name, p in d.get("_parameters", {}).items():
        if p is not None:
            out[prefix + name] = p.data if hasattr(p, "data") else p
    for name, b in d.get("_buffers", {}).items():
        if b is not None:
            out[prefix + name] = b.data if hasattr(b, "data") else b
    for name, child in d.get("_modules", {}).items():
        if child is not None:
            out.update(flatten(child, f"{prefix}{name}."))
    return out


def main():
    weights = Path(sys.argv[1])
    yaml = sys.argv[2] if len(sys.argv) > 2 else "rgbdt-fusion-yolo11s.yaml"
    ck = torch.load(weights, map_location="cpu", weights_only=False, pickle_module=_PickleStub())
    print("checkpoint keys:", list(ck.keys()))
    print("train_args model:", ck.get("train_args", {}).get("model") if isinstance(ck.get("train_args"), dict) else None)
    src = flatten(ck["model"])
    n_src = sum(v.numel() for v in src.values())
    print(f"source: {len(src)} tensors, {n_src/1e6:.2f}M params")

    import multimodal_config  # noqa: F401  (registers ThreeModalFusion)
    from ultralytics import YOLO
    m = YOLO(str(ROOT / "ultralytics/cfg/models/multimodal" / yaml))
    dst = m.model.state_dict()
    n_dst = sum(v.numel() for v in dst.values())
    print(f"target: {len(dst)} tensors, {n_dst/1e6:.2f}M params")

    matched = [k for k in dst if k in src and src[k].shape == dst[k].shape]
    shape_mismatch = [k for k in dst if k in src and src[k].shape != dst[k].shape]
    missing = [k for k in dst if k not in src]
    n_m = sum(dst[k].numel() for k in matched)
    print(f"\nmatched: {len(matched)}/{len(dst)} tensors  ({n_m/1e6:.2f}M / {n_dst/1e6:.2f}M params, {100*n_m/n_dst:.1f}%)")
    print(f"shape mismatch: {len(shape_mismatch)}")
    for k in shape_mismatch[:20]:
        print(f"  {k}: src {tuple(src[k].shape)} vs dst {tuple(dst[k].shape)}")
    print(f"missing in source: {len(missing)}")
    for k in missing[:40]:
        print(f"  {k}")
    # which top-level indices are fully covered
    idx_ok, idx_bad = {}, {}
    for k in dst:
        i = k.split(".")[1] if k.startswith("model.") else "other"
        bucket = idx_ok if k in matched else idx_bad
        bucket[i] = bucket.get(i, 0) + 1
    print("\nper-layer coverage (matched/total):")
    for i in sorted(set(idx_ok) | set(idx_bad), key=lambda x: int(x) if x.isdigit() else 999):
        print(f"  model.{i}: {idx_ok.get(i,0)}/{idx_ok.get(i,0)+idx_bad.get(i,0)}")


if __name__ == "__main__":
    main()
