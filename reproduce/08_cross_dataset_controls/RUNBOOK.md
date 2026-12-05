# RUNBOOK —— 在另一台机器（`E:\02_PaperData\...`）上跑 R21

照抄命令即可。R21 依赖 R20 的目录与产物（逐序列分解直接读 R20 的 `cells/`），
所以**三个目录必须同时在场**：

```
<repo>\06_protocol_sensitivity\      # 数据探测 + 序列键 + 打分函数（只读）
<repo>\07_uavdt_four_condition\      # R20 代码（被 import）+ 07_uavdt_four_condition_out\cells\*.npz（被读）
<repo>\08_cross_dataset_controls\      # 本包
```

---

## 1. 前置检查（30 秒）

```powershell
cd E:\08-PythonProject\20251114_MLLM_UAV_RS_Generalization_Evaluation
dir 07_uavdt_four_condition\r20_00_common.py     # 必须存在
dir 07_uavdt_four_condition_out\cells             # 逐序列分解要用；空则 r21_02 只跑不了
dir 06_protocol_sensitivity\T1_series_paired.csv  # 不存在也能跑，只是判据拿不到归档对账值

$py = "C:\Users\lwj28\.workbuddy\binaries\python\envs\default\Scripts\python.exe"
& $py -c "import numpy; print(numpy.__version__)"
& $py 08_cross_dataset_controls\r21_00_common.py   # 退出码 0 才算过
```

自检里要看到 `R20 cells ... （14 个模型）`；若是 `0 个模型`，先跑 R20 的
`r20_01_uavdt_retention.py --part score`，否则任务 2 没有输入。

---

## 2. 环境变量

```powershell
$env:R19_DATA     = "E:\02_PaperData\20251102_MLLMGeneralizationEvaluation"
$env:R19_FEAT_DET = "$env:R19_DATA\00_Result\cache\00_Step1_VFM_detection_extraction_features"
$env:R19_COCO     = "E:\01_DeepLearningData\01_ObjectDetection\UAV_Object_Detection_Data\OriginData_COCO_format"
$env:R20_OUT      = "E:\08-PythonProject\20251114_MLLM_UAV_RS_Generalization_Evaluation\07_uavdt_four_condition_out"
$env:R21_OUT      = "E:\08-PythonProject\20251114_MLLM_UAV_RS_Generalization_Evaluation\08_cross_dataset_controls_out"
```

`R19_COCO` 下要能看到 `VisDrone2019-DET-COCO\annotations\instances_{train,val}.json`。
**没有 COCO 就没有采集序列键**：VisDrone 的 `series` 条件会全部退化成
`series_unavailable`，任务 1 直接作废。

---

## 3. 逐步执行（先快后慢）

### 3.1 快阶段（约 5 s：逐序列 + 七组 + 报告骨架）

```powershell
& $py 08_cross_dataset_controls\run_all.py --stage fast
```
预期：`r21_02` 11/11 PASS（46 序列、四分位 0.000/0.147/0.387/0.515/0.698、
等权 top-1/3/5/10 = 4.4/12.7/20.5/38.8%）；`r21_03` 5/5 PASS（7 组覆盖）。

### 3.2 VisDrone 元信息（约 10 s）

```powershell
& $py 08_cross_dataset_controls\r21_01_visdrone_three_condition.py --part meta
```
预期打印：库 344,737、类 11、查询 2,983、库内序列 208、查询内序列 75。
（若查询数不是 2,983，说明 `--max-per-class` 或 val 切分版本变了，先查这个。）

### 3.3 VisDrone 三条件（慢；本机实测见第 4 节）

先冒烟一个模型：

```powershell
& $py 08_cross_dataset_controls\r21_01_visdrone_three_condition.py --part score `
      --models DINOv3-ViT-Base-lvd1689m --draws 5
```
确认两件事再全量：
1. `none` R@1 在 **0.37–0.38** 附近（归档里该模型是 0.3768）、`series` 略低；
2. `T1_vsd_three_condition.csv` 里 `rand_class_matched` 与 `none` 差 ≤0.005。

全量（14 模型）与降级（6 模型）：

```powershell
# 14 模型
& $py 08_cross_dataset_controls\r21_01_visdrone_three_condition.py --part both --draws 5 `
      2>&1 | Tee-Object -FilePath 08_cross_dataset_controls_out\_vsd_log.txt

# 机时不够：6 个代表（报告里必须标注是子集口径）
& $py 08_cross_dataset_controls\r21_01_visdrone_three_condition.py --part both --draws 5 --subset6
```

中断续跑：

```powershell
& $py 08_cross_dataset_controls\r21_01_visdrone_three_condition.py --part both --resume
```

### 3.4 报告

```powershell
& $py 08_cross_dataset_controls\r21_04_report.py
# 把实测耗时与模型数写进报告（可选）
& $py 08_cross_dataset_controls\r21_04_report.py --n-models-vsd "6（子集档）" --elapsed-vsd "xxxx s"
```

### 3.5 一次跑完

```powershell
& $py 08_cross_dataset_controls\run_all.py --stage all            # 默认 14 模型
& $py 08_cross_dataset_controls\run_all.py --stage all --subset6  # 降级档
```

---

## 4. 耗时（本机实测，CPU，无 GPU）

| 阶段 | 耗时 | 备注 |
|---|---|---|
| `r21_00` 自检 | <1 s | |
| `r21_02` 逐序列 | **<1 s** | 只读 14 个 npz（每个 ~40 KB） |
| `r21_03` 组台账 | **<1 s** | 只读 48 行 CSV |
| `r21_01 --part meta` | ~10 s | 两次 mmap `load_side` |
| `r21_01 --part score`（单模型，VisDrone，5 draws） | **7.2 min（实测 433.6 s）** | 2,983 查询 × 344,737 候选 |
| `r21_01 --part score`（6 模型） | **~43 min** | 降级档 |
| `r21_01 --part score`（14 模型） | **~100 min** | 全量档（6 模型跑完可 `--resume` 续跑剩下 8 个） |

为什么比 UAVDT 慢这么多（UAVDT 14 模型 5 draws 只要 16 min）：

* 查询数 2,983 vs 900（**3.3×**）；
* 库 344,737 vs 148,814（**2.3×**）；
* 两者相乘，`argsort` 与 `_cond_stats` 的数据量约 **7.7×**；
* 另外 VisDrone 是 11 类，`_rand_keep` 的复合键排序也更贵。

调参：`--draws` 只影响 `rand_class_matched`（`none`/`series`/mAP/chance 与 draws 无关，
见 R20 README 的 draws 口径一节）；`--block 32` 可降峰值内存但更慢。

---

## 5. 常见失败

| 症状 | 原因 | 处置 |
|---|---|---|
| `module 'r21_00_common' has no attribute 'require_data'` | 用了旧版 r21_00（别名缺失） | 确认 `r21_00_common.py` 里有 `require_data = R.require_data` |
| `[MISSING] VisDrone 特征/COCO 未就位` | `R19_FEAT_DET` / `R19_COCO` 没设对 | 按第 2 节设；确认 `FEAT_DET\VisDrone...\<model>\{train,val}_data\` 存在 |
| `series 全部 series_unavailable` | 序列键未过 join 验收闸 | 先跑 `python 06_protocol_sensitivity\r19_00_common.py --scan` 核对 COCO 版本 |
| `n_query` 不是 2,983 | val 切分或 `--max-per-class` 变了 | 核对 `T1_vsd_meta.csv`，与归档的 2,983 对比 |
| `MemoryError` | 11 类 344,737 候选、1024 维特征约 1.4 GB | 关掉其它进程；`--block 32`；逐模型 `--models` 跑 |
| `r21_02` 报没有 cells | 没跑过 R20 的 score 阶段 | 先跑 `07_uavdt_four_condition\r20_01_uavdt_retention.py --part score` |
| `r21_03` 报缺 T5 | r19 的归档不在 | 从归档仓库拷 `06_protocol_sensitivity_out\T5_scene_grouped.csv` |
| 逐序列四分位对不上专家值 | 排序方向反了 | `dR1 = none − series`，**正数 = 屏蔽后变差**；先查符号再报 |

---

## 6. 交付前必看

```powershell
Get-Content 08_cross_dataset_controls_out\T1_vsd_summary.csv        # 三条件均值 + 配对差 + CI
Get-Content 08_cross_dataset_controls_out\T2_per_series_summary.csv # 四分位 + 两种占比口径
Get-Content 08_cross_dataset_controls_out\T3_group_inventory.csv    # 九组逐行
Get-Content 08_cross_dataset_controls_out\T3_split_consistency.csv  # subsample / 测试集规模
```

CSV 是证据，报告里的每个数字都要能在 CSV 里指到；`R21_report.md` 由
`r21_04_report.py` 生成，不手抄。
