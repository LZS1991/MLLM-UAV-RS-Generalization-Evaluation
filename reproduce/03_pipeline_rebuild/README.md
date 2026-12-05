# 03_pipeline_rebuild：修正后特征的全流程重算

把三个权重加载有缺陷的检查点（`GFM_SwinB`、`MTP_ViT_B_RVSA`、`MTP_ViT_L_RVSA`）
修复重抽之后的结果，重算到稿件引用的每一张表和每一个统计量上，并输出一份
「重算值 vs 稿件印刷值」的逐项对照，供直接替换。

**所有路径自动派生，不需要手工填任何参数。** 不带参数直接跑即可。

---

## 一、先跑自检

```powershell
python 03_pipeline_rebuild\common.py
```

逐项打印 OK / MISS：

```
  [OK  ] OUT          D:\...\03_pipeline_rebuild_out
  [OK  ] DATASET_DIR  D:/02_PaperData/20251102_MLLMGeneralizationEvaluation
  [OK  ] ARCHIVE      .../cache/00_Step1_VFM_classification_extraction_features
  [OK  ] REPAIRED     .../cache/00_Step1_VFM_classification_extraction_features_repaired
  [OK  ] repaired cells: 18 / 18
```

- 路径来源依次为：环境变量 → 仓库自带 `utils/config.py` → 同路径在
  G: / E: / D: / F: / C: 上的同名位置。换机器一般不用配。
- 若 `repaired cells` 少于 18，或 `REPAIRED` 为 MISS，先补抽特征：
  `python 01_extraction_audit\B_reextract.py --resume`
- 自检返回码 2 表示有缺失，此时 `run_all.py` 会拒绝启动（用 `--force` 可强制）。

需要覆盖路径时只设环境变量，不要改代码：

```powershell
$env:R13_OUT          = "D:\somewhere\03_pipeline_rebuild_out"
$env:R13_DATASET_DIR  = "D:\02_PaperData\20251102_MLLMGeneralizationEvaluation"
$env:R13_ARCHIVE      = "...\cache\00_Step1_VFM_classification_extraction_features"
$env:R13_REPAIRED     = "...\cache\00_Step1_VFM_classification_extraction_features_repaired"
```

---

## 二、一键跑完

```powershell
python 03_pipeline_rebuild\run_all.py
```

| 用法 | 说明 |
|---|---|
| `run_all.py` | 九步全跑 |
| `run_all.py --dry` | 只打印将执行的命令 |
| `run_all.py --steps 1 2 3` | 只跑这几步（也支持 `--steps 1-3`） |
| `run_all.py --from 3` | 从第 3 步起 |
| `run_all.py --skip 3 6` | 跳过指定步 |
| `run_all.py --force` | 忽略自检门禁 |

每步输出同时写 `03_pipeline_rebuild_out\logs\stepN.log`，逐行透传，不刷屏。
前面某步失败会停下并指出日志位置。

也可以单步跑，参数全部可省：

```powershell
python 03_pipeline_rebuild\step1_pca_frechet.py
python 03_pipeline_rebuild\step3_cka.py --datasets AID
python 03_pipeline_rebuild\step4_clustering_knn.py
```

---

## 三、九步做什么

| 步 | 脚本 | 职责 | 产物 |
|---|---|---|---|
| 0 | `step0_prepare_features.py` | 清点特征 + 建「修复优先」统一目录 | `R00_features_manifest.csv`、`R00_unified_manifest.csv` |
| 1 | `step1_pca_frechet.py` | PCA 几何 + 15 对 Fréchet（均值项/协方差项分开） | `R01`–`R06` |
| 2 | `step2_sep.py` | LC / H_spec / SD、K 扫描、置换与去 DC 检查 | `R07`–`R09` |
| 3 | `step3_cka.py` | 32×32×6 CKA 全矩阵、9×9 块均值 | `R10`–`R13` |
| 4 | `step4_clustering_knn.py` | 聚类 NMI/ARI/silhouette、k-NN（含分组切分） | `R14`–`R18` |
| 5 | `step5_layerwise.py` | 逐层 R3 / k-NN / NMI | `R19`–`R20` |
| 6 | `step6_object_level.py` | 目标级距离比/检索（调官方脚本）+ 类别匹配随机基线 | `R21`–`R23b` |
| 7 | `step7_statistics.py` | Spearman / Cohen's d / 方差分量 / MI / Wilcoxon / 路径 | `R24`–`R30` |
| 8 | `step8_aggregate_report.py` | 可覆盖表 + 稿件值逐项判定 | `R31`、`R32`、`apply\` |

`step0` 只做清点与门禁，**不复制特征**。若确实需要给官方脚本准备一个
「修复版盖在归档上」的扁平目录，加 `--build-unified`（同盘建硬链接，
跨盘只能复制，约 21 GB），默认不开。

`step0` 的门禁是硬失败：三个重抽模型只要有一个 cell 回退到归档特征，
就直接报错退出（返回码 2），不会静默用旧值继续。

---

## 四、验收看 `R32_diff_vs_manuscript.md`

脚本把当前稿件 Table 5、Table 10 和正文锚点的印刷值硬编码在里面，跑完逐行判定：

- `OK` —— 稿件不用动
- `DIFF` —— 必须替换，左列是稿件值，右列是重算值
- `MISSING` —— 该步输入缺失或没跑

`apply\feature_space_metrics_summary_per_model.csv` 与
`apply\feature_space_metrics_summary_per_dataset.csv` 可直接覆盖
`08_Manuscript_latex_ISPRS\supporting_materials\tables\` 下的同名文件。

---

## 五、分组切分（审稿意见要求的新实验）

`step4` 加 `--group-manifest` 即可。清单是 UTF-8 CSV，三列：

```
dataset,path,group
VisDrone2019-DET,val/0000123.jpg,tile_07
```

`path` 相对该数据集文件夹，`group` 为地理块 / 架次 / 源影像 id。
给了清单就额外跑 `GroupShuffleSplit`，写 `R18_knn_grouped.csv`；
与 `R15_knn.csv` 的差就是随机切分相对分组切分的乐观幅度。
没有清单时该步跳过并在日志里记明，稿件按「只描述随机切分下的可分性」表述。

---

## 六、口径与已知偏差

1. **SEP 不可复现的根因**：归档 `10_Step1_sep_spectral_analysis.py` 用未设种子的
   `np.random.choice` 抽 1000 样本，所以同一模型两次跑会在第三位小数上不同。
   本包固定 `--seed 0` 并写进输出列。
2. **k-NN**：完全复刻官方实现（cosine、温度 0.07、5×0.3 分层切分、
   `random_state=42`、k∈{1,5,10,20}）。同机复跑应逐位一致。
   已用 `02_metric_recompute_out\R01_knn_official_repaired.csv` 交叉验证：
   GFM 53.645、MTP 组 92.217。
3. **聚类**：k-means 用 torch `randperm` 初始化、5 个种子；silhouette 在
   n>20000 时按种子抽样。归档用 GPU 实现，故 silhouette 允许末位差异，
   NMI/ARI 应吻合到第三位。
4. **Fréchet**：已双向验证——归档特征 2087.1613（与归档表逐位一致），
   修复特征 278.0177（与稿件 278.0 一致）。
5. **CKA**：全样本不抽样。MLRSNet（109k×768）单对数十秒，
   496×6 对预计数小时；`--subsample 30000` 可加速但需在 SM 注明。
6. **逐层**：k-NN 近邻数默认 5，与稿件不一致时用 `--knn-k` 覆盖。
   修复版多层特征缺失时会显式警告，不会静默用旧值。

---

## 七、回传

只需回传整个 `03_pipeline_rebuild_out\`（含 `logs\`、`apply\`），
外加口头的 `R32` 结论。收到后按 `DIFF` 行改数值，`apply\` 两张表覆盖即可。
