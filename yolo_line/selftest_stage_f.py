# -*- coding: utf-8 -*-
"""Local self-test for the Stage F scripts (no GPU, no cloud)."""
import os
import subprocess
import sys
from pathlib import Path

import torch

ROOT = Path(__file__).resolve().parent
PY = sys.executable
TMP = ROOT / "_tmp_test"
TMP.mkdir(exist_ok=True)


def run(*args):
    print(f"\n$ {' '.join(args)}")
    r = subprocess.run([PY, *args], cwd=ROOT, capture_output=True, text=True)
    out = (r.stdout + r.stderr).strip()
    print(out[-1800:])
    return r.returncode, out


# 1. help / syntax of every entry point
for s in ("train_aug.py", "train_single.py", "infer_pack.py", "flip_fuse_pack.py",
          "make_rfs_list.py", "swa_average.py", "setup_single_modality.py"):
    rc, out = run(s, "--help")
    assert rc == 0, s
    for flag in {"train_aug.py": ["--seed", "--resume-from", "--lr0", "--mosaic"],
                 "train_single.py": ["--ir", "--seed"],
                 "infer_pack.py": ["--src"],
                 "flip_fuse_pack.py": ["--modality"]}.get(s, []):
        assert flag in out, f"{s}: missing {flag}"

# 2. RFS list on the local copy of the training set (mock yaml: train dir, val = train dir)
mock = TMP / "full_2000.yaml"
mock.write_text("path: .\ntrain: data/Train2000/visible/\nval: data/Train2000/visible/\nchannels: 7\n")
rc, out = run("make_rfs_list.py", "--full-yaml", str(mock), "--t", "0.10")
assert rc == 0
rfs = TMP / "rfs_train_t010.txt"
lines = rfs.read_text().splitlines()
assert all(Path(x).is_file() for x in lines[:50])
assert "max repeat=4" in out and "(x1.08)" in out, out  # tricycle r=3.09 -> 3 + Bernoulli(0.09)
print(f"RFS list OK: {len(lines)} entries")

# 3. single-modality layout dry-run
rc, out = run("setup_single_modality.py", "--dry-run", "--full-yaml", str(mock))
assert rc == 0 and "dry-run OK" in out

# 4. SWA averaging on a synthetic ultralytics-style checkpoint
run_dir = ROOT / "runs/rgbdt/_swa_selftest/weights"
run_dir.mkdir(parents=True, exist_ok=True)
for e in range(1, 5):
    ck = {"epoch": e, "ema": torch.nn.Linear(4, 4), "model": torch.nn.Linear(4, 4),
          "optimizer": {"state": {}}}
    with torch.no_grad():
        ck["ema"].weight.fill_(float(e)); ck["ema"].bias.fill_(float(e))
        ck["model"].weight.fill_(0.0); ck["model"].bias.fill_(0.0)
    torch.save(ck, run_dir / f"epoch{e}.pt")
rc, out = run("swa_average.py", "--run", "_swa_selftest", "--epochs", "2-4")
assert rc == 0, out
ck = torch.load(run_dir / "swa.pt", map_location="cpu", weights_only=False)
w = ck["ema"].state_dict()["weight"]
assert torch.allclose(w, torch.full_like(w, 3.0)), w
assert "optimizer" not in ck
print("SWA average OK: mean of epochs 2,3,4 =", w[0, 0].item())

for p in TMP.glob("*"):
    p.unlink()
TMP.rmdir()
for p in run_dir.glob("*"):
    p.unlink()
run_dir.rmdir()          # runs/rgbdt/_swa_selftest/weights
run_dir.parent.rmdir()   # runs/rgbdt/_swa_selftest  (runs/rgbdt itself is never touched)
print("\nALL LOCAL SELF-TESTS PASSED")
