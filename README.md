# nn_and_dl_project — 多模态（RGB / 红外 / 深度）目标检测 · YOLO 线

赛题：面向城市场景的视觉多模态目标检测（训练 2000 组三模态图像，测试 1000 组，12 类，指标 mAP@50-95）。
本仓库是 **YOLO 线**的实验脚本与阶段报告，基于官方 baseline [MMD_baseline@120b08d](https://github.com/Hongyao-Chen/MMD_baseline)（YOLO11 三模态融合版）。
**当前线上最高 mAP@50-95 = 0.578**（B3 与 fulls 两模型 × {1024,1280} 两尺度 × 翻转融合，WBF IoU 0.50）。总结见 [`reports/实验总结_2026-12-02.md`](reports/实验总结_2026-12-02.md)。
ultralytics 内部仅 `data/multimodal.py` 加了一个默认关闭的深度编码开关（[`patches/`](patches/)），其余改动均为根目录下的独立脚本。D-FINE 线由队友维护，不在本仓库。

> 阶段报告（线上分数全表、结论、数据诊断、下一步）：[`reports/`](reports/)

## 目录结构

```
yolo_line/
  train_aug.py            参数化训练入口（模型 yaml / 预训练权重 / mixup / close_mosaic / batch 等可配）
  train_rect.py           rect 训练入口
  train_full_1024.py      早期全量 1024 训练入口（已被 train_aug.py 覆盖）
  infer_pack.py           推理 + 打包 results.zip（1000 个同名 txt，含校验）
  flip_fuse_pack.py       保守水平翻转融合 + 打包（Stage C0，线上 +0.006~0.008）
  probe_vram2.py          显存探针（任意模型/尺寸/batch，40 步后停止并打印峰值）
  check_yoloe_compat.py   YOLOE-11 权重与本 yaml 的逐层兼容性检查（CPU 即可）
  verify_pretrain.py      预训练权重部分加载核验
  make_stratified_split.py 分层划分训练/验证集
  wbf_fuse.py             多组 labels 的 Weighted Box Fusion + 打包（两强成员 +0.011，多尺度 +0.005）
  swa_average.py          逐轮 checkpoint 权重平均（自动探测 epoch 命名约定，取 ema 权重）
  make_rfs_list.py        稀有类重采样训练列表（线上阴性）
  make_pseudo_split.py    测试集伪标签切分 / yaml 生成（线上阴性）
  train_single.py         单模态（RGB / IR）训练入口
  setup_single_modality.py 单模态数据布局（目录须命名为 visible + labels 软链）
  diag_*.py / diag_*.sh   数据与标签诊断（标签噪声对撞、子集评估、训练集预测）
  class_stats.py / check_rect.py / diagnose_groups.py  类别统计、rect 检查、分组评估
  verify_zips.py          批量校验 results_*.zip（1000 条目、5 列、单图 ≤100 框、md5）
  selftest_stage_f.py     Stage F 脚本自检
  summarize.py            汇总 results.csv
  run_*.sh                各阶段编排脚本（训练 → 推理 → 翻转融合 → WBF），见下表
  datasets/               数据集 yaml 与图片列表（路径为云端 /data/MMD_baseline，按需修改）
reports/                  阶段汇报（E / F / G 方案与记录、总结）
patches/                  相对官方 baseline 的 ultralytics 内部改动（git apply 即可）
```

## 环境

- Python 3.10，PyTorch 2.3.0 + CUDA 12.1，RTX 4090 24GB
- 必须保持 `numpy==1.26.4`、`opencv-python-headless==4.10.0.84`（与 baseline 的 multimodal 读取器匹配）
- 其余依赖随官方 MMD_baseline（ultralytics 为仓库内置版本）

## 数据布局

```
MMD_baseline/
  data/Train2000/{visible,infrared,depth,labels}/   # 2000 组，文件名同名对齐
  data/Test1000/{visible,infrared,depth}/           # 1000 组，无标签
  yolo11s.pt / yolo11m.pt / yoloe-11s-seg.pt        # 预训练权重放根目录
```

## 复现流程

```bash
# 1. 训练（B3 配置：s 模型，方形 1024，mixup 0.20，100 轮）
python train_aug.py --run-name B3-mixup20 --data ultralytics/cfg/datasets/splits/full_2000.yaml \
    --mixup 0.20 --epochs 100 --imgsz 1024 --batch 8 --save-period 50

# 2. 推理出包（conf 0.25，NMS IoU 0.7，无 TTA）
python infer_pack.py --weights runs/rgbdt/B3-mixup20/weights/best.pt --out-name B3-best --imgsz 1024 --conf 0.25

# 3. 保守翻转融合出包
python flip_fuse_pack.py --weights runs/rgbdt/B3-mixup20/weights/best.pt \
    --out-name B3-flipfuse --imgsz 1024 --conf 0.25 --fuse-iou 0.75

# 输出：runs/detect/<out-name>/results.zip（提交前重命名为 results.zip）
```

模型 yaml 用 `--model rgbdt-fusion-yolo11s.yaml`（或 `yolo11m.yaml`）：ultralytics 按文件名末尾的 n/s/m/l/x 从 `rgbdt-fusion-yolo11.yaml` 的 `scales` 选档，无需另建文件。

## 阶段编排脚本

| 脚本 | 阶段 | 唯一变化 | 线上 best |
|---|---|---|---|
| `run_stage_a.sh` | A：1700/300 干净验证 | base / mixup / cutmix / multiscale | 0.524 / 0.530 / 0.503 / 0.515 |
| `run_stage_b_train.sh` | B：全量 2000 | mixup 0.10 / 0.15 / 0.20 | 0.535 / 0.535 / **0.552** |
| `run_c0.sh` | C0：推理侧 | 翻转融合 / conf / NMS IoU | **0.560** / 0.546–0.552 / 0.553 |
| `run_c1.sh` | C1 | rect 1024×576 | 0.532 |
| `run_c2.sh` | C2 | rect 1280×720 / 1920×1088 | 0.534 / 0.537 |
| `run_c3.sh` | C3 | close_mosaic 10→20 | 0.534（flipfuse 0.540） |
| `run_m.sh` | M1 | 模型 s→m（yolo11m.pt） | 0.533（flipfuse 0.535） |
| `run_phase0.sh` / `run_e.sh` | Phase 0 / E | 标签噪声诊断、首批 WBF；YOLOE 预训练（E1，20 轮中止）；统一深度编码（E2） | WBF 两强 **0.571**；E2 0.545 |
| `run_stage_f.sh` 等 4 个 | F | 稀有类重采样 / seed / 单模态 / SWA / 多尺度 WBF / 成员集成 | ms4 **0.576**，其余 ≤ 0.574 |
| `run_stage_g.sh` / `run_stage_g_tail3.sh` | G | 推理尺度曲线、conf、WBF IoU；伪标签（G1a）；150 轮（L1） | ms4_iou50 **0.578**；G1a 0.530、L1 0.539 |

基线：全量 s 模型 1024 方形 100 轮、无 mixup → **0.553**（flipfuse 0.558）。训练侧所有单变量改动均未超过它；增益全部来自推理侧。

## 复现当前最优（0.578）

```bash
# 两模型 × 两尺度 × 翻转融合，再 WBF（IoU 0.50）
for w in B3-mixup20 full-1024-s; do for s in 1024 1280; do
  python flip_fuse_pack.py --weights runs/rgbdt/$w/weights/best.pt --out-name $w-ff-$s --imgsz $s --conf 0.25 --fuse-iou 0.75
done; done
python wbf_fuse.py --inputs runs/detect/B3-mixup20-ff-1024/labels runs/detect/full-1024-s-ff-1024/labels \
                            runs/detect/B3-mixup20-ff-1280/labels runs/detect/full-1024-s-ff-1280/labels \
                    --iou 0.50 --out runs/fuse/FINAL/results.zip
```

## 监控训练

```bash
tail -f /data/MMD_baseline/<stage>.log
# 轮数 / mAP
tail -n +2 runs/rgbdt/<run>/results.csv | wc -l
cut -d',' -f1,8,9 runs/rgbdt/<run>/results.csv     # epoch, mAP50, mAP50-95
```
