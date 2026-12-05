# R21 核验包：VisDrone 三条件复现 / UAVDT 逐序列分解 / 七组台账

对应 20261121 的专家意见。三件事，都是"用已有产物回答一个具体的质疑"，不重新提特征、
不改方法：

1. **VisDrone 三条件复现**：UAVDT 上"按采集序列屏蔽后 R@1 从 0.851 掉到 0.397"是全文
   最强的主张，但它是不是只在 UAVDT 成立？VisDrone 同样有采集序列语义，但**同序列候选
   占比只有 0.048**（UAVDT 是 1.000）——天然对照。
2. **UAVDT 逐序列分解**：45 pp 是"所有序列都掉一半"还是"少数序列掉光"？
3. **七组 vs 九组台账**：把"摘要七组、引言九组"这件事做成可引用的表，并核对随机划分与
   分组划分是否同一 subsample / 同一重复次数 / 同一权重。

**不改 r19、不改 r20、不改论文 tex。** 输出全部写 `08_cross_dataset_controls_out/`，
每个数字都能回溯到一个 CSV。

---

## 0. 环境

| 项 | 值 |
|---|---|
| Python | `C:\Users\lwj28\.workbuddy\binaries\python\envs\default\Scripts\python.exe`（3.13，numpy 2.5） |
| 依赖 | **只有 numpy + 标准库**（不需要 torch / GPU / transformers） |
| 复用 | `07_uavdt_four_condition/r20_00_common.py`、`r20_01_uavdt_retention.py`（`score_model` 直接调用）、`r20_05_report.py`（排版工具）；它们再复用 `06_protocol_sensitivity/` |
| 输出 | `08_cross_dataset_controls_out/`（`R21_OUT` 可覆盖）；逐序列分解读 `07_uavdt_four_condition_out/`（`R20_OUT` 可覆盖） |

```bash
python r21_00_common.py          # 打印路径 + 复用模块位置 + r20 cells 数量，退出码 0
```

---

## 1. 脚本

### `r21_01_visdrone_three_condition.py`：VisDrone 三条件（慢）
- 数据集 `VisDrone2019-DET-COCO_cropped_objects_224`；条件 `none` / `series` /
  `rand_class_matched`（逐查询逐类精确保留），`--draws 5`，**不跑 equal-size**。
- 算法路径直接调用 `r20_01.score_model(model, dataset, args)`，与 UAVDT 逐行相同，
  只有 dataset 参数不同——这是"跨数据集可比"的前提。
- `--part {score,judge,meta,both}`：`meta` 只写 `T1_vsd_meta.csv`（库大小、类别数、
  序列数，mmap，秒级）。
- `--subset6`：机时不足时只跑 6 个代表（`DINOv3-ViT-Base`、`RSP-VitAEv2-S`、
  `SelectiveMAE-ViT-Base-4M`、`timm-eva02-large`、`google-vit-base`、
  `Sentinel2_SwinB_MI`），**报告里必须标注是子集口径**。
- `--resume` 支持中断续跑（每模型落盘的 CSV 会被读回，逐查询数组存
  `cells/T1_vsd_<model>.npz`，所以 `--report-only` 能 0.3 s 重建汇总与 CI）。
- 产物：`T1_vsd_three_condition.csv`（逐模型）、`T1_vsd_summary.csv`（条件均值 +
  配对差 + 按 208 个采集序列重抽的 95% CI）、`T1_vsd_meta.csv`、`tab_vsd_three_condition.tex`。

### `r21_02_per_series.py`：UAVDT 逐序列分解（秒级）
- 只读 `07_uavdt_four_condition_out/cells/T2_*.npz`（14 个模型的逐查询数组），**不重算检索**。
- `dR1 = none − series`，正数 = 屏蔽后变差；先对 14 个模型逐查询平均，再按序列聚合。
- **贡献占比给两种口径**（这是本脚本的关键）：
  - `share_equal_weight = |mean_dR1| / Σ|mean_dR1|`——每序列一票，回答"哪些序列的
    **每查询**掉得最狠"；
  - `share_query_weighted = |ΣdR1_q| / Σ|ΣdR1_q|`——按查询数加权，回答"总下降量
    从哪儿来"。
  两者差很多（序列查询数 1–111），论文必须写明用哪一个。
- 产物：`T2_per_series.csv`（46 行）、`T2_per_series_summary.csv`、`tab_uavdt_per_series.tex`。

### `r21_03_group_inventory.py`：七组台账 + subsample 核对（秒级）
- 只读 `06_protocol_sensitivity_out/T5_scene_grouped.csv`（48 行）与
  `r19_00_common.GROUP`（32 个 checkpoint 的官方分组）。
- 产物：`T3_group_inventory.csv`（九组逐行：32 个里有几个、本实验用了几个、谁、
  未覆盖的理由）、`T3_scene_grouped_checkpoints.csv`、`T3_split_consistency.csv`
  （6 数据集 × 8 模型的 `n_images/n_groups/n_repeats/n_tr_*/n_te_*` 是否一致）、
  `tab_group_inventory.tex`。

### `r21_04_report.py` / `run_all.py`
- 报告由 CSV 生成，不手抄数字。
- `python run_all.py --stage {fast,vsd,report,all}`，任一步失败继续并汇总 OK/FAIL。

---

## 2. 符号约定（写论文时最容易错的一处）

| 出处 | 列名 | 定义 | 解读 |
|---|---|---|---|
| R20 `T2_summary.csv` | `dR1_vs_none_mean` | series − none | **负 = 屏蔽后变差** |
| R21 `T2_per_series*`、`T1_vsd_affected_subgroup.csv` | `mean_dR1` | none − series | **正 = 屏蔽后变差** |

同一件事的两种写法：UAVDT 的 −0.4544（R20）= +0.4544（R21 逐序列）。
**引用时不要把两套符号混在一段话里。**

---

## 3. 判据

| 分析 | 判据 | 期望 | 出处 |
|---|---|---|---|
| VisDrone `none` | R@1 | 0.252 ± 0.02 | 归档 `T1_series_paired.csv` |
| VisDrone `none` | mAP | 0.128 ± 0.01 | 同上 |
| VisDrone `series` | R@1 | 0.248 ± 0.02 | 同上 |
| VisDrone chance | mAP | ≈0.100（逐查询精确期望，**不是** 1/n_classes） | 同上 |
| VisDrone `series − none` | R@1 配对差 | \|·\| ≤ 0.01（UAVDT 是 −0.4544） | 跨数据集对照 |
| VisDrone `rand_cm − none` | R@1 | ≤ 0.005 | 按类等量删减应≈无效应 |
| VisDrone 受影响子群 | 有同序列候选的查询占比 | 实测值（≈0.05） | `T1_vsd_meta.csv` |
| VisDrone 受影响子群 | 子群内 ΔR@1 | 明显大于总体均值 | 证明效应被稀释而非不存在 |
| 逐序列 | 序列数 / 四分位 | 46；0.000 / 0.147 / 0.387 / 0.515 / 0.698 | 专家手算 |
| 逐序列 | 等权 top-1/3/5/10 | 4.4% / 12.7% / 20.5% / 38.8% | 专家手算 |
| 七组 | 覆盖组数 | 7（未覆盖 2 组全是缺陷加载器产物） | 专家意见 |
| subsample | 6 数据集内一致 | yes | 专家意见 |

---

## 4. 本机实测结果

### 3.1 VisDrone 三条件（`T1_vsd_summary.csv`）

见 `R21_report.md` 第 1 节（**由脚本生成，本文件不复述数字**，以避免两处不一致）。
数据规模（`T1_vsd_meta.csv`）：库 344,737 个候选 / 11 个类 / 208 个库内序列；
查询 2,983 条 / 75 个查询内序列。

### 3.2 UAVDT 逐序列（`T2_per_series_summary.csv`）

46 个序列，整体 `mean_dR1 = +0.4544`；逐序列均值 min 0.000、q1 0.147、
median 0.387、q3 0.515、max 0.698；**41 个序列差值为正、5 个恰为 0、0 个为负**。
等权 top-1/3/5/10 = **4.4% / 12.7% / 20.5% / 38.8%**（与专家手算逐位一致）；
查询加权口径则是 1.5% / 6.6% / 18.4% / 51.6%。等权 top-10 只占 38.7% 的查询。

**结论写法**：不是"所有序列均匀掉一半"，而是"多数序列掉 15–52%（四分位区间），
少数序列接近掉光（max 0.698）"，并且**两种占比口径必须同时给**，否则"集中"与
"均匀"两种叙述都能从同一份数据里读出来。

### 3.3 七组台账（`T3_group_inventory.csv`）

全量面板 9 个 paradigm×domain 组；场景分组实验的 8 个 checkpoint 覆盖 **7 组**：
`SS-Disc(N)`×1、`SS-Disc(RS)`×2、`MIM(N)`×1、`MIM(RS)`×1、`Sup(N)`×1、`Sup(RS)`×1、
`Sup(Aer)`×1。未覆盖的 2 组是 `MIM(RS-GFM)`（GFM_SwinB）与 `Sup(RS-MTP)`
（MTP_ViT_B/L_RVSA），三者都是缺陷加载器产物。

⇒ **"七组"与"九组"都对，差别在分母**：九组 = 全量面板的分组体系；
七组 = 场景分组实验实际覆盖的组数。正文只要把这两句话各放在对应位置，
并把"8 个 checkpoint 覆盖 7 组"写成一句，就不会再被读成矛盾。

### 3.4 随机 vs 分组：同一 subsample？（`T3_split_consistency.csv`）

六个数据集内，8 个 checkpoint 的 `n_images`、`n_groups`、`n_repeats`、`n_tr_random`、
`n_te_random`、`n_tr_group`、`n_te_group` **逐值相同** ⇒ 同一 subsample、同一重复次数
（5 次）、同一汇总权重成立。

**但两套划分的测试集规模不必相等**：AID / HelloRS32 / NWPU-RESISC45 / UCMerced 两侧相同；
`MLRSNetDataset` 分组侧少 3 张（32748 vs 32751）、`Million_AID` 少 1 张（3000 vs 3001）。
⇒ 这两个数据集上的 ΔTop-1 是**近似配对**，表注必须写明；不能说"同一测试集上的配对比较"。

---

## 5. AUTHOR_INPUT_NEEDED

1. **VisDrone 是否 14 模型**：`--subset6` 是降级档；若 `T1_vsd_summary.csv` 的
   `n_models` < 14，该表是子集口径，不能与 UAVDT 的 14 模型均值并列比较。
2. 其余缺口沿用 R20 台账（S27 微调 CSV、S13.4/S14b 的 SM 原表），
   见 `07_uavdt_four_condition_out/R20_report.md` 第 6 节。

---

## 6. 防泄漏与统计口径（本包自查）

- 重抽样单位 = **采集序列**（VisDrone 208 个、UAVDT 46 个），CI 一律"先按单位聚合再重抽"，
  不把单帧/单切片当独立样本。
- 三条件共用同一批查询与同一份排序，逐查询配对；不做独立样本假设。
- `chance mAP` 逐查询重算（候选数、同类正样本数都随掩码变），不沿用未屏蔽时的 chance。
- 随机对照**逐类精确保留数量**（`_rand_keep(mode='exact')`），VisDrone 上由
  `T1_vsd_three_condition.csv` 的 `rand_cm` 与 `none` 之差核对（应≈0）。
- 不覆盖 r19 / r20 的产物：r20 目录只读。
- 不编造：缺文件写 `n/a` / `AUTHOR_INPUT_NEEDED`，不按"应该是多少"填。
