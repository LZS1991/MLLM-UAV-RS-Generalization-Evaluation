# 本机复现 runbook（Windows / PowerShell）

机器：`D:\01_PythonProject\20251114_MLLM_UAV_RS_Generalization_Evaluation`
数据：`E:\02_PaperData\20251102_MLLMGeneralizationEvaluation`
COCO：`E:\02_PaperData\20251102_MLLMGeneralizationEvaluation\OriginData_COCO_format`

按顺序执行，每步都有判据。打 ★ 的是必须跑的，其余按需。

---

## 0. 一次性准备

```powershell
cd D:\01_PythonProject\20251114_MLLM_UAV_RS_Generalization_Evaluation
conda activate Torch_2_5_1_CU124_CP312
$env:PYTHONIOENCODING="utf-8"
$env:R19_COCO="E:\02_PaperData\20251102_MLLMGeneralizationEvaluation\OriginData_COCO_format"
```

若论文表格目录也在这台机器上（只影响第 7 步）：

```powershell
$env:R19_TABLES="<…>\08_Manuscript_latex_ISPRS\supporting_materials\tables"
```

**其实不用设**：代码包自带 `06_protocol_sensitivity\paper_tables\`（三个 CSV，共 35 KB），
`_probe_tables()` 按相对本文件的位置优先取它。只有删掉了那个目录、或想改用论文的完整
表格目录时，才需要上面那行。

---

## 1. ★ 路径与公式自检（2 秒）

```powershell
python 06_protocol_sensitivity\r19_00_common.py
```

**判据**：`DATA / FEAT_DET / FEAT_CLS / COCO / OUT` 五行都有值；末尾打印
`COCO 下识别到 4 个带标注的数据集目录`；chance 自检里 `exact` 与 `MC` 接近、
`legacy` 明显偏低（说明用的是精确式）。

---

## 2. ★ 规模核对，不计算指标（约 40 秒）

```powershell
python 06_protocol_sensitivity\r19_01_series_masked.py --quick --dry-run `
  --datasets UAVDT_COCO_cropped_objects_224 VisDrone2019-DET-COCO_cropped_objects_224 NWPU_VHR-10_cropped_objects_224
```

**判据**：三个 join 闸门为 `valid=True code=ok`（RSOD / DOTA / TGRS 应为 False，三种不同 code）；
规模为 UAVDT 900 查询 / 148,814 候选、VisDrone 2,983 / 344,737、NWPU 775 / 3,121。
若 UAVDT 的查询数是 31,347，说明 `--quick` 没生效。

---

## 3. ★ 主结果：序列屏蔽检索（约 40 分钟）

```powershell
python 06_protocol_sensitivity\r19_01_series_masked.py --quick --device cuda `
  --datasets UAVDT_COCO_cropped_objects_224 VisDrone2019-DET-COCO_cropped_objects_224 NWPU_VHR-10_cropped_objects_224 `
  --rand-draws 5 --n-boot 1000
```

**判据**（对应论文表 10）：

| 数据集 | R@1 前 → 后 | mAP 前 → 后 | 保留正样本的查询比例 |
|---|---|---|---|
| UAVDT | 0.851 → 0.397（Δ = −0.45 ± 0.02） | 0.350 → 0.340 | 1.000 |
| VisDrone2019-DET | 0.252 → 0.248 | 0.128 → 0.128 | 1.000 |
| NWPU-VHR-10 | 0.883 → 0.883（必须完全相等） | 0.638 → 0.638 | 1.000 |

另外两条：`mAP_randdrop ≈ mAP_before`（候选规模解释不了落差，UAVDT 上约 0.349 对 0.350）；
`dR1_unitweighted` 与 `dR1` 不同量，CI 只对应后者，不要混。

**候选规模一列的口径**：`n_gallery_after` 在 CSV 里是**被评估查询的均值**，会随查询抽样变动
（同一数据集换种子可差 400 左右）；论文表 10 印的是**全量验证查询**上的均值（UAVDT 142,600、
VisDrone 344,692），这一列与种子无关，不必拿 CSV 逐位对。

**默认种子 20261117**，与论文同源。换种子会让 R@1 动 0.002 左右、区间端点动 0.01 左右。

产物：`T1_series_main.csv`、`T1_series_paired.csv`、`T1_series_join_audit.csv`、`tab_series_main.tex`。

---

## 4. ★ 场景分组与跨数据集迁移（CPU，首次约 30 分钟）

```powershell
python 06_protocol_sensitivity\r19_05_scene_grouped.py --reuse-hash
```

**判据**（对应论文表 13 与 SM S37）：
近重复多图组占比 AID 0.057 / HelloRS32 0.245 / MLRSNet 0.238 / Million-AID 0.057 / NWPU 0.080 / UCMerced 0.107；
七组均值损失 0.35–2.36 pp，Sup(Aer) 是唯一上升组（+0.46）；
六个迁移对损失 2.1–43.8 pp。

首次没有哈希缓存时去掉 `--reuse-hash`，会多花约 12 分钟解 17.5 万张图；之后一直加这个参数。

---

## 5. 读出验收清单（需 torch，10–25 分钟）

跑之前先修 3 行（否则报 `No module named 'libraries'`）。打开
`06_protocol_sensitivity\r19_02_readout_manifest.py`，找到 `def load_extractor():`，
在函数体第一行插入 `import sys`，并在 `return None` 之后插入两行：

```python
    if C.REPO not in sys.path:
        sys.path.insert(0, C.REPO)
```

`r19_06_crop_task_link.py` 里有同名函数，同样处理（它的 tag 是 `"ext19c"`）。

```powershell
python 06_protocol_sensitivity\r19_02_readout_manifest.py --device cuda --per-class 1
```

**判据**：`T2_readout_manifest.csv` 32 行，8 个实测列不再是 `n/a`。
若仍为 `n/a`，说明权重没加载成功，**不要**把它们当已知值写进正文。

---

## 6. 裁剪几何 → 任务分数的链路（需 torch，2–4 小时，可选）

```powershell
python 06_protocol_sensitivity\r19_06_crop_task_link.py --device cuda --per-class 100 --resume
```

**判据**：`T6_crop_task.csv` 有 4 个条件（base / tight / shrink / shrink_edge）× 2 个数据集 × 8 个模型。
这条链路是论文里的探索性证据，不跑也不影响表 10 与表 13。

---

## 7. 方差分解与关联稳健性（各 2.5 分钟 / 30 秒）

表格已在包内 `06_protocol_sensitivity\paper_tables\`，直接跑：

```powershell
python 06_protocol_sensitivity\r19_03_variance_specs.py --lofo
python 06_protocol_sensitivity\r19_04_assoc_robust.py
```

**判据**：`T3_variance_specs.csv` 的 family 份额 S1 = 0.218 / 0.302，S2（+GFM）= 0.823 / 0.864，
S3（+SatMAEPP）= 0.215 / 0.288，S4（全家族）= 0.807 / 0.849；
`T4_assoc_main.csv` 里 `d2_raw × kNN5 = +0.5429`、`over_d × kNN5 = +0.6243`、
`R1 × NMI = −0.3702`。

---

## 8. 一键版（把 1/3/4/5/6 串起来）

```powershell
python 06_protocol_sensitivity\run_all.py --stage gpu --device cuda --quick
```

默认**任一步失败会继续**，末尾汇总里逐条列 OK / FAIL；想失败即停加 `--stop-on-error`。
只跑某几步：`--only r19_00 r19_01`（前缀匹配）。

---

## 9. 收尾核对

```powershell
# 主表里三行是否齐、列数是否 27
Import-Csv 06_protocol_sensitivity_out\T1_series_main.csv | Format-Table dataset,grouping_unit,R1_before,R1_after,mAP_before,mAP_after

# join 审计：12 行，三个 ok、三个不可用
Import-Csv 06_protocol_sensitivity_out\T1_series_join_audit.csv | Format-Table dataset,split,join_rate,count_match,series_key_valid

# 场景分组：七行
Import-Csv 06_protocol_sensitivity_out\T5_scene_grouped_bygroup.csv | Format-Table
```

---

## 附：常见失败与处置

| 现象 | 原因 | 处置 |
|---|---|---|
| `COCO <missing>` | 路径没定位到 | `python 06_protocol_sensitivity\r19_00_common.py --scan`，或设 `$env:R19_COCO` |
| `series_unavailable` 占满全表 | COCO 没生效 | 同上；`r19_01` 缺 COCO 会直接退出（返回码 2），不会白跑 |
| `No module named 'libraries'` | 加载提取脚本时 `sys.path` 缺仓库根 | 见第 5 步的 3 行补丁 |
| `TABLES <missing>` | 论文表格目录不在本机 | 只影响第 7 步，其余照跑 |
| CUDA OOM | 该脚本基本是 numpy 矩阵乘，与显存关系不大；真 OOM 是加载权重 | 换 `--device cpu` 或降 `--per-class` |
| 中途断了 | 长跑可能被打断 | `r19_01` / `r19_06` 都支持 `--resume` |

## 附：产物与论文的对应

| 产物 | 论文位置 |
|---|---|
| `T1_series_main.csv` | 表 10（序列屏蔽检索） |
| `T1_series_join_audit.csv` | §3.8.3 的序列键验收句 |
| `T5_overlap_groups.csv` | 表 13 上半（近重复审计） |
| `T5_scene_grouped.csv` / `_bygroup.csv` | 表 13 下半 + SM S37 |
| `T5_transfer.csv` | 表 13 下半（迁移） |
| `T3_variance_specs.csv` | SM S18b 四规格 |
| `T4_assoc_main.csv` | 表 14（几何-效用关联） |
| `T2_readout_manifest.csv` | SM S35（读出清单） |
| `T6_crop_task.csv` | 探索性链路（正文未引） |
