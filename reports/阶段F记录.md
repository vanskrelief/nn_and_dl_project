# 阶段 F 记录（2026-12-01）

## 1. 概览

| 项 | 值 |
|---|---|
| 节点 | n1770（4090-24GB，¥1.90/h） |
| 开机 / 关机 | 12/01 00:28 开机 → **12:43 手动关机**（控制台由助手操控，无需用户授权；定时关机 15:30 作为保底，关机后自动清除） |
| 累计费用 | ¥100.70（含 11/27–11/30 历次） |
| 产物 | **19 个提交包**（项目根 `results_<name>.zip`，共 4.2 MB，md5 与云端一致，`verify_zips.py` 全部通过：1000 条目、0 非法字段、单图 ≤100 框） |
| 数据保留 | 云端 `/data` 保留至约 12/7 |

## 2. 本地结果（Train2000 训练 / Val600 验证，mAP@50-95）

| 实验 | 轮数 | best / 末轮 | vs 基线 0.7686 | 产出包 |
|---|---|---|---|---|
| E3-rfs（稀有类重采样 t=0.10） | 100 | **0.7821** | **+0.0135** | E3-rfs-best、E3-rfs-flipfuse |
| S1（seed 1，mixup 0） | 100 | 0.7670 | −0.002 | S1-flipfuse |
| S2（seed 2，mixup 0.2） | 100 | 0.7448 | −0.024 | S2-flipfuse |
| P-rgb（RGB 3 通道单模态） | 100 | 0.7680 | −0.001 | P-rgb-best、P-rgb-flipfuse |
| P-ir（IR 3 通道单模态） | 100 | 0.6228 | −0.146 | P-ir-best、P-ir-flipfuse |
| SWA（full-1024-s 低 LR 10 轮，平均第 3–10 轮） | 10 | 0.772（平均后验证） | +0.003 | fulls-swa-flipfuse |
| F0 多尺度 WBF（纯推理） | — | — | — | F0_ms4（5744 框）、F0_ms2（5310）、F0_w3half（5513）、F0_wbf2_iou6（5289） |
| F5 集成（翻转融合成员 WBF） | — | — | — | F5_seeds4（5764）、F5_seeds3（5487）、F5_modal4w（6613）、F5_modal4u（6614）、F5_all6（7000）、F5_swa3（5255） |

要点：
- **RGB 单模态 ≈ 7 通道基线**（0.7680 vs 0.7686），IR 单模态弱（0.62）——当前融合层几乎没有利用 IR/深度，这与 E2「深度编码统一」阴性一致。
- E3-rfs 是本轮唯一本地显著正向（+0.0135），且 tricycle/boat/ball 等稀有类 val 框数很少（10/40/25），本地增益的置信度有限，需线上验证。
- SWA 平均后 0.772 略高于基线，但单模型天花板历史在 0.553–0.560，预期增益 ≤ +0.005。

## 3. 建议测试顺序（19 包）

1. **主测**：E3-rfs-flipfuse、F5_swa3、F5_seeds4、F5_modal4w
2. 对照：E3-rfs-best（无翻转）、F5_seeds3（S2 替 S1）、F5_modal4u（不加权）
3. 多尺度：F0_ms4、F0_ms2、F0_w3half、F0_wbf2_iou6
4. 弱成员参考：P-rgb-flipfuse、P-ir-flipfuse、S1-flipfuse、S2-flipfuse、P-rgb-best、P-ir-best、fulls-swa-flipfuse

决策树：
- 若 E3-rfs-flipfuse > fulls-flipfuse(0.558) → 下一轮把 RFS 作为新基线训练所有成员。
- 若 F5_swa3 > F2_wbf2(0.571) → SWA 成员保留，并入最终集成。
- 若 F5_modal4w > F5_seeds4 → 单模态成员提供异构增益，下一轮做 ProbEn 式加权。
- 若多尺度 F0_ms4 > 0.571 → 多尺度推理进入最终方案（纯推理零训练成本）。

## 4. 踩坑记录（4 个 bug，均已修复）

| # | 现象 | 根因 | 修复 |
|---|---|---|---|
| 1 | 07:30 链在 `setup_single_modality.py` 断言失败，GPU 空转 17 min | 用图片文件名探测 labels 目录（那里只有 .txt）；更根本的是本 baseline 把 `img2label_paths` 改成把 **`/visible/`** 替换为 `/labels/`（标准是 `/images/`） | 单模态布局图片目录必须命名为 `visible`（rgb→Train2000/visible，ir→Train2000/infrared）+ `labels` 软链；setup 脚本改为 import 真实 `img2label_paths` 做自检 |
| 2 | 09:23 SWA 第 1 轮 mAP 从 0.77 掉到 0.56，10 轮只回到 0.60 | ultralytics `optimizer=auto` 在迭代数 <10000 时**无视 `lr0`**，改用 AdamW @ 0.002×5/(4+nc)=6.25e-4，且 `warmup_epochs=0` | `train_aug.py` 新增 `--optimizer`，显式 `AdamW + lr0 2e-5 + lrf 1.0`；重训后 10 轮稳定 0.766–0.773 |
| 3 | 10:07 `swa_average.py` 找不到 `epoch10.pt` 退出，F5 未跑 | 逐轮 checkpoint 是 0 起始（`epoch0..epoch9.pt`），脚本按 results.csv 的 1 起始去找 | 按最后一个 csv 轮次探测命名约定（`epoch{n}.pt` 存在 → 1 起始，否则 `epoch{n-1}.pt` → 0 起始） |
| 4 | 修 #3 后 `AttributeError: 'NoneType' ... load_state_dict` | 逐轮 checkpoint 的 `ckpt['model']` 为 None，权重只在 `ckpt['ema']` | 取 `ema`（缺省回退 `model`）求平均，写回 `ema`（float）+ `model`（half 深拷贝），清空 optimizer/best_fitness/updates |

其他：
- `ssh 'cd ... && setsid nohup ... & disown; sleep ...'` 会挂住 ssh 会话（远端进程不受影响，TaskStop 本地任务即可）；正确写法是单命令 `cd ...; setsid nohup bash run_x.sh >> log 2>&1 < /dev/null & disown`。
- S1/S2 结束时的 `_pin_memory_loop ... ConnectionResetError` 为 dataloader 收尾竞态，无害；cudnn "Plan failed" 警告无害。
- `f_monitor.ps1` 以 `alive` 计数判断，推理/打包阶段 alive=1，两次采样 alive=0 即退出；本轮共重启 3 次。

## 5. 脚本变更（本地与云端 md5 一致）

- `train_aug.py`：新增 `--optimizer`（默认不传，旧实验可复现）。
- `swa_average.py`：命名约定自动探测 + `ema`/`model` 双写。
- `run_stage_f.sh`（首次编排）、`run_stage_f_resume.sh`（P→SWA→F5 续跑）、`run_stage_f_swa.sh`（SWA v2 重训）、`run_stage_f_tail.sh`（平均→打包→F5）。
- 云端保留：`runs/rgbdt/{E3-rfs,S1-seed1-mix0,S2-seed2-mix20,P-rgb,P-ir,fulls-swa,fulls-swa-autoadamW}`，`runs/detect/*`，`runs/fuse/*`，日志 `stage_f.log`。

## 6. 时间线（北京时间 12/01）

00:28 开机 → 00:47 F0_DONE → 02:59 E3_DONE → 05:02 S1_DONE → 07:25 S2_DONE → 07:30 bug#1 中断 → 07:47 续跑 P-rgb → 08:33 P-rgb 完成 → 08:35 P-ir → 09:21 P_DONE → 09:23 SWA v1（bug#2，09:36 结束即失效）→ 09:51 SWA v2 → 10:03 完成 → 10:07 bug#3 → 10:14 平均成功 → 10:16 翻转融合 → **10:22 F_ALL_DONE** → 12:40 下载校验 → **12:43 关机**。
