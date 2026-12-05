# RUNBOOK —— 在另一台机器（`E:\02_PaperData\...`）上跑 R20 核验包

本文件是**操作手册**：照抄命令即可。默认路径按"数据在 `E:\02_PaperData\...`"那台机器写；
本机（数据在 `G:\...`）不需要设任何环境变量，探测会自动命中。

---

## 1. 前置检查（30 秒）

```powershell
# 1) 仓库根
cd E:\08-PythonProject\20251114_MLLM_UAV_RS_Generalization_Evaluation
dir 06_protocol_sensitivity\r19_00_common.py     # 必须存在，本包 import 它
dir 07_uavdt_four_condition\r20_00_common.py     # 本包

# 2) 解释器（必须是有 numpy 的那个）
$py = "C:\Users\lwj28\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
& $py -c "import numpy; print(numpy.__version__)"

# 3) 自检：打印六条路径，退出码 0 才算过
& $py 07_uavdt_four_condition\r20_00_common.py
```

自检输出里要看到：

```
DATA      E:\02_PaperData\20251102_MLLMGeneralizationEvaluation
FEAT_DET  E:\02_PaperData\20251102_MLLMGeneralizationEvaluation\00_Result\cache\00_Step1_VFM_detection_extraction_features
COCO      <...>\OriginData_COCO_format
OUT       <repo>\07_uavdt_four_condition_out
```

任一路径为 `<missing>`，按下节设环境变量。

---

## 2. 环境变量（只在探测失败时设）

```powershell
$env:R19_DATA     = "E:\02_PaperData\20251102_MLLMGeneralizationEvaluation"
$env:R19_FEAT_DET = "$env:R19_DATA\00_Result\cache\00_Step1_VFM_detection_extraction_features"
$env:R19_COCO     = "E:\01_DeepLearningData\01_ObjectDetection\UAV_Object_Detection_Data\OriginData_COCO_format"
$env:R20_OUT      = "E:\08-PythonProject\20251114_MLLM_UAV_RS_Generalization_Evaluation\07_uavdt_four_condition_out"
```

- `R19_COCO` 目录下应能看到 `UAVDT_COCO`、`VisDrone2019-DET-COCO`、`NWPU_VHR_10_COCO`
  各自带 `annotations/instances_{train,val}.json`。看不到就先定位它——**没有 COCO 就
  没有采集序列键，`series` 条件会全部报 `series_unavailable`**。
- `R19_FEAT_CLS` / `R19_TABLES` 只有 `r20_04` 需要，一般不用设。
- 这些是**进程级**变量：新开一个 PowerShell 窗口就要重设，或写进 `$PROFILE`。

---

## 3. 逐步执行（推荐顺序：先快后慢）

### 3.1 元数据审计（~10 s）

```powershell
& $py 07_uavdt_four_condition\r20_01_uavdt_retention.py --part audit
```
产出 `T1_retention_audit.csv`、`T1_retention_perclass_example.csv`。
预期尾部：`判据：6/6 PASS`。

### 3.2 三张归档汇总表（~2 s）

```powershell
& $py 07_uavdt_four_condition\r20_02_scene_grouped_table.py
& $py 07_uavdt_four_condition\r20_03_readout_token_audit.py
& $py 07_uavdt_four_condition\r20_04_effective_counts.py
```
预期：`r20_02` 4/4 PASS、`r20_03` 11/11 PASS、`r20_04` 5/6 且退出码 0
（`external_finetune(S27)` 必然 `missing`——本机没有 S27 的 CSV；缺数据不计为判据失败）。

### 3.3 单模型冒烟（~5 min，必做）

```powershell
& $py 07_uavdt_four_condition\r20_01_uavdt_retention.py --part score `
      --models DINOv3-ViT-Base-lvd1689m --draws 20 --draws-equal 5
```
先确认三件事，再跑全量：
1. `none` 行 R@1 = **0.9956**、`series` 行 R@1 = **0.4744**（本机 2026-11-20 实测）。
   注意：`06_protocol_sensitivity_out/T1_series_paired.csv` 里同模型是 `0.9944 / 0.4833`
   —— 那份归档的子样本与本机不同（见 README 第 5 节）。**以本次为准**，
   并且 14 个模型跑完后 14 模型均值必须回到 `0.8510 / 0.3967`。
2. `T3_class_match_check.csv` 的 `max_abs_diff_per_class_counts` = 0；
3. `share_query_with_positive_after` = 1.000、`n_query_zero_pos_after` = 0。

### 3.4 全量 14 模型（实测 50–85 min，后台跑）

```powershell
# 后台跑并落日志；不写 nohup/&，用 Start-Process 之外的方式最稳的是直接前台跑，
# 或用 Windows 任务计划。最简单：开一个专用窗口，别关。
& $py 07_uavdt_four_condition\run_all.py --stage score --draws 20 --draws-equal 5 `
      2>&1 | Tee-Object -FilePath 07_uavdt_four_condition_out\score_log.txt
```

中途断了就续跑（已完成的模型会跳过）：

```powershell
& $py 07_uavdt_four_condition\r20_01_uavdt_retention.py --part score --resume
```

跑完后重建汇总/表/判据（不算任何检索，秒级）：

```powershell
& $py 07_uavdt_four_condition\r20_01_uavdt_retention.py --report-only
# 再生成一份自解释的报告（每个数字都从 CSV 读，不手抄）
& $py 07_uavdt_four_condition\r20_05_report.py
```

### 3.5 口径诊断（30 s，出问题先跑这个）

```powershell
& $py 07_uavdt_four_condition\r20_diag_ngal_unit.py
```
它会打印三种口径的 `n_gallery_after` 与采集序列数，用来回答
"表 10 的 142,600 与 CSV 里的 143,257.66 为什么不同"（前者是全量验证查询、
后者是 900 查询子样本），并验证 `order` 不影响查询子样本。

### 3.6 一次跑完全部

```powershell
& $py 07_uavdt_four_condition\run_all.py --stage all --draws 20 --draws-equal 5
```

---

## 4. 预期耗时（本机实测，CPU，无 GPU）

| 阶段 | 耗时（本机实测，CPU） | 备注 |
|---|---|---|
| `r20_00` 自检 | <1 s | |
| `r20_01 --part audit` | ~10 s | 三次 `load_side(meta_only)`，含 148k/344k 文件扫描 |
| `r20_02` | <1 s | 只读 48 行 CSV |
| `r20_03` | <1 s | 静态 AST + 读归档 |
| `r20_04` | <1 s | 只读 6 个 CSV |
| `r20_01 --part score`（单模型，**20+5 draws**） | **233–340 s** | 900 查询 × 148,814 候选 × 25 draws |
| `r20_01 --part score`（14 模型，**20+5 draws**） | **3399.9 s = 56.7 min** | 交付主表用的就是这一档 |
| `r20_01 --part score`（单模型，**5 draws**） | **62–74 s** | 默认档，与论文正文 "five draws" 一致 |
| `r20_01 --part score`（14 模型，**5 draws**） | ≈ 15 min | 见 `_draws5/` 对照 |

耗时结构与调参：
- **`--draws` 只影响两个随机对照条件**；`none` / `series` / mAP / chance 与 draws 无关
  （不消费随机数），所以论文正文的 0.851032 / 0.396667 / Δ−0.4544 在任何 draws 下逐位相同。
- 一个 block-draw 实测约 **0.6 s**（`argsort` 1.2 s + `_cond_stats` 0.8 s 是一次性的每 block
  成本，不是每次 draw 的成本）；25 draws × 15 blocks ≈ 4 分钟/模型。
- 抽样噪声：单模型单次抽样 R@1 的 sd 中位数 0.0061、均值 0.0122（弱模型达 0.039）；
  14 模型均值的标准误 5 draws 时 0.00145、20 draws 时 0.00073。**不要把某个强模型的
  0.0017 当成总体数字**（那是 DINOv3-ViT-Base 的单模型值）。
- `--block` 默认 64：内存紧就降到 32（结果不变，只影响峰值内存）。
- `--device cpu` 是默认值，**不要改成 cuda**：本包要求逐位可复现，CPU 一条路径最省事。

---

## 5. 常见失败与处置

| 症状 | 原因 | 处置 |
|---|---|---|
| `No module named 'numpy'` | 用错解释器（系统 python 而非 envs/default） | 用绝对路径 `& $py ...` 调；`& $py -c "import numpy"` 自检 |
| `[R20][FATAL] 找不到复用模块目录` | `07_uavdt_four_condition/` 没和 `06_protocol_sensitivity/` 并列 | 把两个目录放回同一仓库根下 |
| `[MISSING] COCO 目录未识别到 ...` | `R19_COCO` 没设或指错层 | 指到含 `UAVDT_COCO/annotations/instances_val.json` 的那一层 |
| `series 全部报 series_unavailable` | 序列键验收闸没过（join_rate < 0.99） | 先跑 `python r19_00_common.py --scan`，核对 COCO 与裁剪文件名是否同一版本 |
| `--part score` 报 `读不到特征或序列键不可用` | 该数据集/模型没有 `val_data` 或 `train_data` 特征目录 | 看 `FEAT_DET\<dataset>\<model>\` 是否存在 |
| 单模型 R@1 与 0.9944/0.4833 差很多 | 特征缓存或裁剪文件名集合变了（`T1_feature_row_mismatch.csv` 会有记录） | 不要继续跑全量；先确认特征版本，把差异写进 response letter |
| `MemoryError` | gallery 特征太大（1024 维 × 148k ≈ 600 MB/模型） | 关掉其它进程；`--block 32`；逐个 `--models` 跑 |
| `r20_04` 报 `external_finetune(S27) missing` | 本机没有 S27 的微调 CSV | **预期行为**，不是 bug；见 README 的 AUTHOR_INPUT_NEEDED |
| 输出目录被写到 `06_protocol_sensitivity_out` | `R20_OUT` 没生效或改过 `C.set_out` | 检查 `r20_00_common.py` 的 `OUT` 打印；r19 归档表只能读不能写 |

---

## 6. 交付前必看的三条数

```powershell
# 1) 四条件主表
Get-Content 07_uavdt_four_condition_out\T2_summary.csv
# 2) 按类匹配是否真的匹配（应全 0）
Get-Content 07_uavdt_four_condition_out\T3_class_match_check.csv
# 3) 场景分组六行（τ 应 0.90-1.00，HelloRS32 Δmin≈-14.2）
Get-Content 07_uavdt_four_condition_out\T4_scene_grouped_perdataset.csv
```

把这三张表连同 `T5_readout_audit.csv`、`T6_effective_counts.csv` 一起归档；
**CSV 是证据，报告里的每个数字都要能在 CSV 里指到**。
