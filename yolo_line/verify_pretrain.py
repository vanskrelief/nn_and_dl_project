"""验证标准 yolo11n COCO 预训练权重向 7 通道融合模型的部分加载情况。

只做构建 + 加载诊断，不训练。
"""
from pathlib import Path

import torch
from ultralytics import YOLO
from ultralytics.utils.torch_utils import intersect_dicts

ROOT = Path(__file__).resolve().parent
MODEL_CFG = ROOT / "ultralytics" / "cfg" / "models" / "multimodal" / "rgbdt-fusion-yolo11.yaml"
PRETRAINED = ROOT / "yolo11n.pt"

# 从 yaml 构建 7 通道融合模型（随机初始化）
model = YOLO(str(MODEL_CFG))
net = model.model
own_sd = net.state_dict()

# 读取预训练权重
ckpt = torch.load(str(PRETRAINED), map_location="cpu", weights_only=False)
pre_sd = (ckpt.get("ema") or ckpt["model"]).float().state_dict()

matched = intersect_dicts(pre_sd, own_sd)
matched_keys = set(matched.keys())
all_keys = set(own_sd.keys())

print(f"融合模型参数项总数: {len(all_keys)}")
print(f"匹配并将加载的参数项: {len(matched_keys)}")
print(f"因名称/形状不匹配而跳过: {len(all_keys - matched_keys)}")

# 按顶层模块（model.X）分组统计
def layer_index(k):
    parts = k.split(".")
    return parts[1] if parts[0] == "model" else "?"

print("\n=== 各层加载情况（model.索引）===")
for idx in sorted({layer_index(k) for k in all_keys}, key=lambda x: int(x) if x.isdigit() else -1):
    layer_keys = {k for k in all_keys if layer_index(k) == idx}
    hit = len(layer_keys & matched_keys)
    module = net.model[int(idx)] if idx.isdigit() else None
    tag = type(module).__name__ if module is not None else "?"
    status = "全部加载" if hit == len(layer_keys) else ("部分加载" if hit else "全部跳过(随机)")
    print(f"model.{idx:>2} {tag:<16} {hit:>3}/{len(layer_keys):<3} {status}")

# 真正执行一次加载，确认无报错
net.load_state_dict(matched, strict=False)
print("\n实际 load_state_dict(strict=False) 成功，无异常。")

# 抽查：model.0 融合层应保持随机（不在 matched），model.1 首层卷积应已加载
m0 = [k for k in all_keys if k.startswith("model.0.")]
m1 = [k for k in all_keys if k.startswith("model.1.")]
print(f"model.0 融合层被加载项: {len(set(m0) & matched_keys)}（应为 0，保持随机）")
print(f"model.1 卷积被加载项: {len(set(m1) & matched_keys)}/{len(m1)}（应全部加载）")
