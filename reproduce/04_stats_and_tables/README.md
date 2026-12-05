# 04_stats_and_tables：代码包

针对 2026-11-15 外部审稿意见的计算部分。全部零参数即可运行，不做任何交互。

```
python check_paths.py             # ★ 换机器先跑这个：逐个报输入找到没有
python run_all.py                 # 全跑（缺输入的步骤自动跳过）
python run_all.py --list          # 看步骤表
python run_all.py --steps 2 3 4 8 # 只跑指定步骤
python run_all.py --from 3        # 从第 3 步起
python run_all.py --skip 1 7      # 跳过需要原始特征的步骤
python run_all.py --apply         # 第 9 步同时覆盖稿件表格（写后回读校验）
```

Python 3.10+，依赖 `numpy scipy pandas`（`sklearn` 非必需）。无 GPU 要求。

## 换机器：路径不用改代码

脚本按「环境变量 → 盘符候选 → 数据根」的顺序**逐文件**探测，某个目录没有就换下一个。
默认已经认 `<数据根>/00_Result/tables` 这个位置，所以把 `supporting_materials/tables` 整体放到
`E:\02_PaperData\20251102_MLLMGeneralizationEvaluation\00_Result\tables` 即可，
**不需要设置任何变量**。

四个可选环境变量，只在默认探测失败时才需要：

| 变量 | 指向 | 说明 |
|---|---|---|
| `R15_TABLES` | 放 `S13.1_clustering_metrics.csv` 等表 | 表格目录，见下方「表格位置」 |
| `R15_PREV` | 放 `R01_…`–`R32_…` 派生产物 | 即 `03_pipeline_rebuild_out` |
| `R15_DATA_ROOT` | 含 `00_Result/cache` 的根 | 原始特征 |
| `R15_OUT` | 输出目录 | 默认 `../04_stats_and_tables_out` |
| `R15_BASE_DIR` | `03_pipeline_rebuild` 目录 | 仅当它不在同级时 |
| `R21_MSCRIPTS` | 稿件目录（含 `manuscript_ISPRS.tex`） | 稿件不在 F 盘默认位置时 |

命令行设置示例：`set R15_TABLES=E:\02_PaperData\...\00_Result\tables`
（bash: `export R15_TABLES=...`）。

### 表格位置（2026-11-16 起）

表格已从 `08_Manuscript_latex_ISPRS/supporting_materials/tables` 移到
`<数据根>\00_Result\tables`，例如
`E://02_PaperData//20251102_MLLMGeneralizationEvaluation//00_Result//tables`。
脚本按下面的顺序**逐文件**探测，命中即止，不需要设环境变量：

1. `R15_TABLES` / `R21_TABLES`（环境变量，优先级最高）
2. `E:` `D:` `G:` `F:` `C:` 各盘的 `02_PaperData/20251102_MLLMGeneralizationEvaluation/00_Result/tables`
3. `08_Manuscript_latex_ISPRS/supporting_materials/tables`（F 盘旧位置，向后兼容）
4. 代码同级 `tables/`、`supporting_materials/tables/`

**稿件目录与表格目录已解耦**：`C.PAPER` 不再由表格路径反推，而是单独探测
（`R21_MSCRIPTS` → F 盘默认位置 → 代码同级）。所以表格在数据盘、稿件在写作盘也能同时工作。

⚠ 投稿时 `supporting_materials/tables/` 必须仍然有这些 CSV：SM 里每个 “Complete data file”
都写着 `\path{tables/...}`，打包时缺文件会变成空指针。数据盘那份是工作副本，稿件侧那份是交付副本。

## 缺输入时的行为

不再抛 traceback。每个脚本在 `main()` 入口检查输入，缺了就打印 `[SKIP]`、列出到底找过哪些目录、
该设哪个变量，然后 **exit 0**；`run_all` 汇总为 `skipped (input not on this machine)`，
明细写进 `04_stats_and_tables_out/_skipped.txt`。只有真正写坏才 exit 1。

`run_all.py` 启动时会自动跑一次 `check_paths.py`，所以路径问题第一步就能看到。


## 两类输入

| 类别 | 位置（自动探测，任一命中即可） | 谁需要它 |
|---|---|---|
| **derived** | `../03_pipeline_rebuild_out/`、`<数据根>/00_Result/03_pipeline_rebuild_out/`、`R15_PREV` | s2 s3 s4 s8 s9 —— 纯统计，任何机器都能跑 |
| **table** | `08_Manuscript_latex_ISPRS/supporting_materials/tables/`、`<数据根>/00_Result/tables/`、`R15_TABLES` | s2 s3 s4 s5 s8 s9 |
| **raw** | `<数据根>/00_Result/cache/*_features*/` | s1 s7（图像级）、s0（发布台账） |
| **crops** | 同上 `00_Step1_VFM_detection_extraction_features/` | s5 s6（目标裁剪特征） |

数据根本身也是探测的：`G: / E: / D: / F: / C:` 下的 `02_PaperData/20251102_MLLMGeneralizationEvaluation`，
先看有没有 `00_Result/cache`，没有就退一步取第一个存在的目录。

派生层与表格层只读 CSV，几百 KB；因此**统计结论可以在没有 21 GB 特征缓存的机器上复现**。


## 步骤与产物

| 步 | 脚本 | 产物 | 对应审稿意见 |
|---|---|---|---|
| 0 | `s0_release.py` | `R00_release_manifest.csv` / `R00_release_status.md` / `R00_release_sha1.json` | 一（唯一 corrected release） |
| 1 | `s1_frechet_robust.py` | `R01_frechet_pairs_scheme{A,B,C}.csv` / `R01_frechet_model_summary.csv` / `R01_frechet_robustness.{json,md}` | 五（标准化与等样本量稳健性） |
| 2 | `s2_geometry.py` | `R02_geometry_per_model.csv` / `R02_geometry_group.csv` / `R02_normalised_frechet.{json,md}` | 一、五（归一化距离排名矛盾） |
| 3 | `s3_stats.py` | `R03_variance_components.csv` / `R03_typeii_shares.csv` / `R03_spearman_familyblock.csv` / `R03_path.csv` / `R03_stats.md` | 二（重复测量、份额排序、路径单位） |
| 4 | `s4_association.py` | `R04_model_level_table.csv` / `R04_association.csv` / `R04_association.md` | 四（模型级关联表） |
| 5 | `s5_object_retrieval.py` | `R05_class_frequency_baseline*.csv` / `R05_retrieval_excess*.csv` / `R05_source_overlap_audit.csv` / `R05_object_level.md` | 六（随机基线、同源影像） |
| 6 | `s6_grouped_split.py` | `R06_grouping_metadata_audit.csv` / `R06_grouped_split.csv` / `R06_grouped_split.md` | 六（空间/来源分组） |
| 7 | `s7_cka.py` | `R07_cka_definition.csv` / `R07_cka_definition.md` | 五（CKA 中心化口径、跨数据集 CKA 撤销） |
| 8 | `s8_audit.py` | `R08_value_audit.csv` / `R08_value_audit.md` | 八（印刷值与发布不一致处逐一列出） |
| 9 | `s9_apply_tables.py` | `apply/S13.1_*` / `apply/S13.2_*` / `apply/S13_change_log.csv` | 一（S13 表同步） |

## 已在本机核验的事实

- `s1` 的矩估计实现**逐位复现**归档对级距离：GFM-SwinB 的 AID×UCMerced 得 199.6974（归档 199.6973），DINOv3-B 同对得 352.8599（归档 352.8599）。方案 A 与归档同口径，方案 B/C 才可与之比较。
- `s7` 实测两种中心化算子差异极大（行内中心化把一切拉到 0.96–0.99），且 AID 上 Sentinel2 SI×MI = 0.0308，与稿件 0.030 吻合，**证明已发表矩阵是 `H_N X` 口径**。z-score 与原特征最大差 0.10（AID，Sentinel2 对），旧 SM 注写的 0.07 需改。
- `s5` 的类别频率随机基线：UAVDT 0.894、RSOD 0.555、DOTA 0.413、VisDrone 0.225、NWPU-VHR-10 0.127、TGRS-HRRSD 0.078（Recall@1）。同源影像占比 UAVDT 0.906、VisDrone 0.790、DOTA 0.620、RSOD 0.443。⇒ 「检索分数非零」不能作为可分性证据。
- `s8` 审计 153 个印刷值：143 复现（含 24 个落在实现噪声带内），2 处必须改，6 处因目标裁剪特征早于权重修正而无法在本机认定。

## 九个缺失格

本机 `_repaired` 缓存只有 9/18 个修正格：GFM 6 格齐全，MTP-B 缺 HelloRS32 / Million_AID / MLRSNet / NWPU-RESISC45，MTP-L 缺 AID / HelloRS32 / Million_AID / MLRSNet / NWPU-RESISC45。

因此在**有完整缓存的机器**上重跑 `s0`、`s1`、`s7`，`R00_release_status.md` 的 `corrected cells absent` 才会降到 0。`s2`–`s4`、`s8`、`s9` 不受影响，因为它们的输入是 `03_pipeline_rebuild_out/` 的逐格产物。

## 仍未解决的 GPU 部分

三步需要重新抽特征，本包不含权重加载代码（避免与既有抽取脚本产生第二套实现）：

1. **目标裁剪特征**（GFM / MTP-B 早于修正）→ 影响表 9 的距离比与检索，以及 s5 `--rescore`、s6 分组 k-NN。
2. **多层特征**（逐层曲线）→ 影响 S14b 与正文 §5.4。
3. **CKA 全矩阵**→ 本机缺 9 格，S12 的 32×32 矩阵需在有完整缓存的机器上重跑 `03_pipeline_rebuild/step3_cka.py`。

抽取脚本沿用 `01_extraction_audit/B_reextract.py`（图像级）与 `00_Step1_VFM_detection_extraction_features.py`（目标级）。**重抽前先备份目标目录：多层特征与目标特征都是原地覆盖。**

## 产物去路

- `R08_value_audit.md` 是验收件：`DIFF` 必须为 0 才可投稿。
- `apply/` 下的两个 CSV 直接覆盖 `supporting_materials/tables/`（`s9 --apply` 已做，备份后缀 `.bak_20261115_pre_release`；写入后按 sha1 回读校验，不一致即报错）。
- `R03_stats.md`、`R04_association.md`、`R05_object_level.md` 是稿件改写时的数值来源。

## 常见报错的对应关系

| 报错 | 原因 | 处理 |
|---|---|---|
| `missing derived inputs: paper/S13.1_...` | 表格目录被写死在旧机器的 F 盘 | 已修：逐文件探测 + `<数据根>/00_Result/tables` 候选。跑 `check_paths.py` 确认 |
| `FileNotFoundError: ...\tables\S13.1_clustering_metrics.csv` | s9 读不到上一版表 | 已修：上一版表缺失时照常重建，只把 ARI 标准差写成 `n/a` |
| `s9 --apply` 报 applied 但文件没变 | 目标目录不可写或写入被拦截 | 已修：写入后按 sha1 回读校验，不一致时报 `APPLY FAILED` 并给出源文件路径 |
| `03_pipeline_rebuild/common.py` 缺失 | 只拷了 04_stats_and_tables | 把 `03_pipeline_rebuild/` 拷到同级，或设 `R15_BASE_DIR` |
| `no data root found` | 原始特征不在本机 | 已修：不再中止，s0/s1/s7 跳过，其余照跑 |
| 某模型 `MISSING` | 该格特征缺失 | s1 会跳过整个模型并记录；`R00_release_status.md` 逐格列出 |
| s1 在 `mC = mean_by_model(rows_c, "d2")` 处 KeyError | 方案 C 的列名是 `d2_mean` 不是 `d2` | 已修；且 s1 现在默认**复用**已写出的三个 per-pair CSV，1 秒出汇总，`--force` 才重算 |

