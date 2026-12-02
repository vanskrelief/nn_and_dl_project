# 阶段 E 记录（2026-11-30 00:33–03:38，n1770 开机 3h ¥5.70）

## 本次产出（已交付，待线上测分）
| 包 | 内容 | 本地 best mAP | 线上 |
|---|---|---|---|
| results_fulls_flipfuse | 0.553 full-s + 保守翻转融合 | 0.7686 | |
| results_F2_wbf2 | WBF(C0-flipfuse, fulls-flipfuse) | – | |
| results_F1_wbf3 | WBF(+M1-flipfuse) | – | |
| results_F3_wbf4 | WBF(+C3-flipfuse) | – | |
| results_F4_wbf6base | WBF(B3, fulls, C3, M1, C2a, C2b 六基模型) | – | |
| results_E2-depthrel-best | E2 统一相对深度编码，100 轮 | 0.7723 | |
| results_E2-depthrel-ep50 | E2 第 50 轮 | | |
| results_E2-depthrel-flipfuse | E2 best + 保守翻转融合 | | |

## Phase 0 诊断结论
- 标签噪声（B3/full-s/M1 三模型对训练集预测 vs GT，14,417 框）：类别冲突 5（0.03%）、松框 74（0.5%）、三模型均检不到的 GT 346（2.4%）、漏标候选 138（≈1%）。**噪声总量 ≈3%，不是主瓶颈**。
- 干净 holdout（A1-mixup，300 张）：全部 0.469 / PNG 278 张 0.455 / **JPG 22 张 0.654**。JPG 小图反而更容易，深度 78% 无效无影响 → 深度模态贡献有限；测试集 15.5% JPG 是有利因素。
- 短板类（各占 8.3% 权重）：ball 0.29、boat 0.30、sign 0.35、bicycle 0.37。

## 实验结论
- **E1 YOLOE-11s（O365 预训练）阴性**：第 20 轮中止，本地 mAP 0.247 vs 基线 0.482（51%），box/cls/dfl loss 高 40–90%。487/520 张量成功迁移但收敛明显更慢，方向关闭。目录 `runs/rgbdt/E1-yoloe-s-aborted20`。
- **E2 统一相对深度编码**：训练与基线全程同步，best 0.7723 vs 0.7686；泛化差异只能看线上。

## 云端状态
- n1770 已于 03:37 关机，数据保留约 7 天（至 ~12/7）。新增产物：`runs/rgbdt/E2-depthrel`、`runs/detect/{fulls-best, fulls-flipfuse, E2-depthrel-*}`、`runs/fuse/F*`、`runs/diag/`。
- 本地改动已同步云端：`train_aug.py`（partial_load）、`ultralytics/data/multimodal.py`（MMD_DEPTH_ENCODING 开关）、`wbf_fuse.py`、`diag_label_noise.py`、`diag_subset_val.py`、`diag_train_pred.sh`、`run_e.sh`、`run_e2.sh`、`run_phase0.sh`。原文件备份在云端 `bak_1130/`。

## 下一步（待线上分数回填后定）
1. WBF 若 ≥ +0.005 → 下次开机直接做 **种子集成**：最优配置再训 2 个 seed（各 2.5h），WBF 3–5 模型。
2. 主模型改进首选 **稀有类过采样**（E3）：ball/tricycle 3×、boat/uav 2×、sign/bicycle 1.5×，单变量对照 0.553。
3. 若 E2 线上 ≥ 0.556 → 后续所有训练切到 relative 编码；否则维持 legacy。
4. 不做：标签清洗（噪声太小）、分辨率提升、TTA、conf/iou 网格、YOLOE、m 容量。
