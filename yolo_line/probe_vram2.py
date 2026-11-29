# -*- coding: utf-8 -*-
"""Probe peak GPU memory for a few training iterations.

Usage:
    python probe_vram2.py <model_yaml_name> <pretrained_pt> <imgsz> <batch> [rect:0|1]

model_yaml_name is a filename under ultralytics/cfg/models/multimodal/ (scale letter from stem).
Runs 40 train iterations then stops; prints nvidia-smi peak and torch max_alloc.
"""
import subprocess, sys, time, threading

import torch
from ultralytics import YOLO
from multimodal_config import ROOT

model_name = sys.argv[1]
pretrained = sys.argv[2]
imgsz = int(sys.argv[3])
batch = int(sys.argv[4])
rect = bool(int(sys.argv[5])) if len(sys.argv) > 5 else False
peak = {"vram": 0}


def sampler():
    while not peak.get("stop"):
        out = subprocess.run(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            capture_output=True, text=True,
        ).stdout.strip()
        if out.isdigit():
            peak["vram"] = max(peak["vram"], int(out))
        time.sleep(0.5)


t = threading.Thread(target=sampler, daemon=True)
t.start()

_state = {"n": 0}


def _stop_after(trainer):
    """Stop after enough iterations to observe the peak."""
    _state["n"] += 1
    if _state["n"] >= 40:
        raise KeyboardInterrupt


model = YOLO(str(ROOT / "ultralytics/cfg/models/multimodal" / model_name))
model.load(str(ROOT / pretrained))
model.add_callback("on_train_batch_end", _stop_after)
tag = f"probe2-{model_name.split('yolo11')[-1].split('.')[0]}-{imgsz}-{batch}-r{int(rect)}"
try:
    model.train(
        data=str(ROOT / "ultralytics/cfg/datasets/splits/full_2000.yaml"),
        epochs=1, imgsz=imgsz, batch=batch, workers=4, device="0",
        project=str(ROOT / "runs/rgbdt"), name=tag, exist_ok=True,
        rect=rect, mixup=0.0, cutmix=0.0, plots=False, amp=True, patience=100,
        val=False, verbose=False,
    )
except KeyboardInterrupt:
    pass
finally:
    peak["stop"] = True
    time.sleep(0.6)
    print(f"PEAK_VRAM_MB {tag} -> {peak['vram']}")
    if torch.cuda.is_available():
        print(f"torch max_alloc_mb -> {torch.cuda.max_memory_allocated()/1024/1024:.0f}")
