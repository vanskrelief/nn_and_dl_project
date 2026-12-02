# 阶段 F 方案：从 0.571 继续往上

> 状态：方案已定稿、脚本已本地自测通过，**尚未开机**。等拍板后一次开机产出全部包、测完关机。

## 一、本轮 8 个包的分数解读

| 包 | 内容 | 线上 | 结论 |
|---|---|---|---|
| F2_wbf2 | B3-flipfuse + fulls-flipfuse 两模型 WBF | **0.571** | 新高；WBF 两强成员 +0.011 |
| F1_wbf3 | + M1-m-flipfuse（0.535） | 0.569 | 弱成员稀释 −0.002 |
| F3_wbf4 | + C3-cm20-flipfuse（0.540） | 0.568 | 弱成员稀释 −0.003 |
| F4_wbf6base | 六基模型（无翻转） | 0.567 | 成员多 ≠ 更好 |
| fulls_flipfuse | 0.553 模型 + 翻转融合 | 0.558 | 翻转融合稳定 +0.005 |
| E2-depthrel-best | 统一相对深度编码 | 0.545 | **阴性 −0.008**，维持 legacy |
| E2-depthrel-flipfuse | 同上 + 翻转 | 0.547 | 同上 |
| E2-depthrel-ep50 | 第 50 轮 | 0.514 | 后期更好，与基线一致 |

三条可操作的结论：
1. **WBF 是当前最大杠杆，但只吃“强且相近”的成员。** 两个 0.55x 的模型 +0.011；加 0.53x 的成员倒扣。下一步集成的方向是“更多 0.55x 级成员”，而不是把现有弱模型塞进去。
2. **单模型天花板仍在 0.553–0.560。** 基线 recipe（s、1024、COCO 初始化、100 轮）已经把容量、分辨率、TTA、深度编码几条路都试到头了，剩余单模型空间要靠**数据分布（稀有类）**和**权重平均**这类未试过的手段。
3. **深度模态贡献有限**（JPG 78% 无效深度反而分最高）。这反而提示：RGB-only / IR-only 单模态检测器可能不弱，而且与 7 通道模型**误差不相关**——这正是 WBF 论文里增益最大的异构成员。

## 二、调研依据（本轮新增）

| 主题 | 结论 | 来源 |
|---|---|---|
| WBF 阈值与权重 | IoU 阈值 0.55 近最优；支持按模型给非线性权重；异构模型增益最大 | Solovyev et al., *Weighted Boxes Fusion*, arXiv 1910.13302 |
| 多尺度 WBF | Kaggle 地理空间检测第 4 名：多架构 × {1024,1280,1440,1600} 多尺度推理后 WBF | Kaggle DualityAI/LunateAI writeup (2026-01) |
| 长尾重采样 | LVIS 评测：RFS 稳定显著优于均匀采样与 CAS；IRFS 在 RFS 之上稀有类再 +50%（相对）；YOLOv11 + E-IRFS 在 RGBT 无人机数据 mAP50-95 +13% | arXiv 2102.01066；2305.08069；2503.21893 |
| 单模态检测器后期集成 | ProbEn：单模态检测器与融合模型做后期集成，KAIST/FLIR 上相对提升 >13% | Chen et al., *Multimodal Object Detection via Probabilistic Ensembling*, ECCV 2022 (arXiv 2104.02904) |
| 权重平均 | SWA Object Detection：低 LR 再训 12 轮后平均检查点，COCO +1.0 AP，零推理开销 | arXiv 2012.12645 |

## 三、Stage F 实验（单变量，对照全部指向 0.571 / 0.553）

| 编号 | 内容 | 唯一变量 | 时长 | 预期 |
|---|---|---|---|---|
| **F0** | 两个最强模型在 1280 推理（orig+翻转），做 4 成员多尺度 WBF、2 成员 1280 WBF（对照）、M1 权重 0.5 的加权 WBF（对照：弱成员降权能否挽回）、IoU 0.6 的 F2 变体 | 纯推理，无训练 | 35 min | 多尺度 +0.000~+0.004；加权对照决定后面怎么接纳单模态成员 |
| **E3** | 稀有类重复因子采样（t=0.10：tricycle ×3.1、boat ×1.8、ball ×1.6、uav ×1.2，共 127 张图重复，列表 ×1.08） | 采样列表 | 2.6 h | 单模型 −0.005~+0.010；阳性则成为新基线 recipe |
| **S1 / S2** | 与 0.553/0.552 完全同配置，只换 seed（S1：mixup 0，seed 1；S2：mixup 0.2，seed 2） | seed | 2.6 h ×2 | 各自 0.545–0.560；4 强成员 WBF +0.002~+0.006 |
| **P-rgb / P-ir** | 3 通道单模态 YOLO11s，**完整 COCO 迁移（含 stem）**，仅 12 类头随机 | 输入模态 | 2.5 h ×2 | 单模态 0.47–0.53；作为异构成员 WBF −0.002~+0.008 |
| **SWA** | 从 full-1024-s 的 last.pt 低 LR（2e-4 恒定、无 mosaic、无 warmup）再训 10 轮，每轮存档，平均第 3–10 轮 | 权重平均 | 0.5 h | 单模型 0~+0.006 |
| **F5** | 全部 flipfuse 成员的最终集成（种子 4/3 成员；单模态加权/等权；六成员大杂烩；SWA 三成员） | — | CPU 10 min | 目标 0.575–0.582 |

一次开机总时长 ≈ **14 h**（≈ ¥27，累计约 ¥103）。精简选项：去掉 S2 省 2.6 h、去掉 P-ir 再省 2.5 h（但 ProbEn 的证据主要来自热成像单模态，不建议去）。

## 四、出包清单（19 个；A = 必测，B = 对照）

| 包名 | 来源 | 优先级 | 用途 |
|---|---|---|---|
| results_F0_ms4 | B3-ff@1024 + fulls-ff@1024 + B3-ff@1280 + fulls-ff@1280 | A | 多尺度 WBF 主包 |
| results_F0_ms2 | B3-ff@1280 + fulls-ff@1280 | B | 1280 单独是否变弱 |
| results_F0_w3half | B3-ff + fulls-ff + M1-ff（权重 1,1,0.5） | B | 弱成员降权假设 |
| results_F0_wbf2_iou6 | F2 换 IoU 0.6 | B | 阈值灵敏度 |
| results_E3-rfs-best / -flipfuse | RFS 模型 | A | 阳性 → 新 recipe |
| results_S1-flipfuse | seed 1 | A | 种子强度 |
| results_S2-flipfuse | seed 2 | A | 种子强度 |
| results_P-rgb-best / -flipfuse | RGB-only | A | 单模态强度 + 成员 |
| results_P-ir-best / -flipfuse | IR-only | A | 单模态强度 + 成员 |
| results_fulls-swa-flipfuse | SWA 模型 | A | 权重平均 |
| results_F5_seeds4 | B3-ff + fulls-ff + S1-ff + S2-ff | A | 种子集成主包 |
| results_F5_seeds3 | B3-ff + fulls-ff + S1-ff | B | 成员数梯度 |
| results_F5_modal4w | B3-ff + fulls-ff + P-rgb-ff + P-ir-ff（1,1,0.7,0.7） | A | 单模态加权集成 |
| results_F5_modal4u | 同上等权 | B | 权重对照 |
| results_F5_all6 | B3, fulls, S1, S2, P-rgb, P-ir（1,1,1,1,0.7,0.7） | A | 大杂烩 |
| results_F5_swa3 | B3-ff + fulls-ff + fulls-swa-ff | B | SWA 作成员 |

## 五、分数回来后的决策树

- **E3 ≥ 0.556**（≥ fulls 0.553）→ RFS 进基线 recipe；下次开机把 S1/S2 配方重训成 RFS 版（2 个），并训 RFS+seed 3。
- **E3 < 0.553** → RFS 关闭；稀有类改用 IRFS（按实例数加权）或放弃。
- **P-rgb / P-ir 任一 ≥ 0.50 且 F5_modal4w > 0.571** → 下次开机补训 RGB-only seed 1 / IR-only seed 1，走“7 通道 ×3 + 单模态 ×4”的异构集成。
- **F5_modal4w ≤ 0.571** → 单模态方向关闭（ProbEn 的前提在这份数据上不成立）。
- **F0_w3half ≥ 0.571** → 弱成员降权有效，后续所有集成按“线上分 − 0.50”给权重。
- **F5_seeds4 ≥ 0.574** → 种子集成是最稳的路径，继续加 seed 直到边际 < 0.001。
- **SWA ≥ 0.560** → 所有种子训练都追加 10 轮 SWA（每次 +0.5 h）。

## 六、已准备好的脚本（本地已自测，云端同步即可跑）

| 文件 | 改动 |
|---|---|
| `train_aug.py` | 新增 `--seed / --mosaic / --lr0 / --lrf / --warmup-epochs / --resume-from`；默认值 = 原 recipe，老命令行为不变 |
| `train_single.py`（新） | 3 通道单模态训练入口；`--ir` 关闭色相/饱和度抖动 |
| `setup_single_modality.py`（新） | 在云端建 `data/single/{rgb,ir}/{images,labels}` 软链 + train/val 列表 + yaml |
| `make_rfs_list.py`（新） | 生成 `splits/rfs_train_t010.txt` 与 `full_2000_rfs_t010.yaml`（本地实跑：2151 条、127 张重复、最大 ×4） |
| `swa_average.py`（新） | 平均多轮 EMA 检查点 → `swa.pt`（合成检查点测试通过） |
| `infer_pack.py` | 新增 `--src`（IR 模型用 `data/Test1000/infrared`） |
| `flip_fuse_pack.py` | 新增 `--modality`（默认 visible，行为不变） |
| `run_stage_f.sh`（新） | 全流程编排，`F0_DONE / E3_DONE / S1_DONE / S2_DONE / P_DONE / SWA_DONE / F_ALL_DONE` 分段标记 |
| `selftest_stage_f.py`（新） | 本地自测（--help、RFS 列表、布局 dry-run、SWA 平均），已全部通过 |

开机后的监督指令（阶段 F）：

```bash
tail -f /data/MMD_baseline/stage_f.log
```

训练进度（与 0.553 基线同步对比）：

```bash
cd /data/MMD_baseline; n=$(tail -n +2 runs/rgbdt/E3-rfs/results.csv | wc -l); \
paste <(cut -d, -f1,9 runs/rgbdt/E3-rfs/results.csv | tail -n +2) <(cut -d, -f9 runs/rgbdt/full-1024-s/results.csv | tail -n +2) | head -n $n | tail -5
```
