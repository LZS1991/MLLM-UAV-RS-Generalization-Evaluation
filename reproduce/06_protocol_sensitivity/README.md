# 06_protocol_sensitivity 补跑代码包

给一篇**已定稿**的遥感冻结特征评测论文做的补跑集合。目标是让审稿人提的三类问题
（查询集合是否固定 / 机会水平是否按屏蔽后候选库重算 / 不确定性是否按采集单位估计）
在**另一台机器上可以一条命令复现**。

本目录只新增脚本，不改动 `05_source_context_readout/`、`models/`、`libraries/`、`utils/`
和论文目录下的任何文件。所有结果只写到 `../06_protocol_sensitivity_out/`。

---

## 0. 一句话上手

**换机器后第一次跑，先做这一步**（否则数据路径一错，跑三小时全是 `series_unavailable`）：

```bash
python r19_00_common.py --scan     # 扫出 COCO 标注根与论文表格目录，直接打印要设的环境变量
```

然后：

```bash
# 只依赖 numpy/scipy/scikit-learn/pandas/Pillow 的部分（本机已验证跑通）
python run_all.py --stage cpu

# 需要 torch + 权重的部分
python run_all.py --stage gpu --device cuda

# 先看规模与耗时估计，不算指标
python r19_01_series_masked.py --dry-run
```

`run_all.py` 按依赖顺序调用下面的脚本。**默认任一步失败会继续跑其余步骤**，末尾汇总里
能看到哪些 OK、哪些 FAIL；想一失败就停，加 `--stop-on-error`。

---

## 1. 环境变量

所有路径都能用环境变量覆盖，换机器只需设环境变量，不改代码。

| 变量 | 含义 | 本机实测值 |
|---|---|---|
| `R19_DATA` | 含 `*_cropped_objects_224` 与六个分类数据集的数据根 | `G:/02_PaperData/20251102_MLLMGeneralizationEvaluation` |
| `R19_FEAT_DET` | 目标裁剪特征缓存根（`<dataset>/<model>/<split>/<class>_feat.npy`） | `<R19_DATA>/00_Result/cache/00_Step1_VFM_detection_extraction_features` |
| `R19_FEAT_CLS` | 图像级特征缓存根（`<model>_<dataset>_feat.npy` 平铺；`_repaired` 优先） | `<R19_DATA>/00_Result/cache/00_Step1_VFM_classification_extraction_features_repaired` |
| `R19_COCO` | 原始 COCO 格式标注根（`<ds>/annotations/instances_{train,val}.json`） | `G:/01_DeepLearningData/01_ObjectDetection/UAV_Object_Detection_Data/OriginData_COCO_format` |
| `R19_OUT` | 结果目录 | `<repo>/06_protocol_sensitivity_out` |
| `R19_TABLES` | 论文表格目录（r19_03 / r19_04 需要）。**默认用随包的 `06_protocol_sensitivity/paper_tables/`，无需设置** | `<包>/paper_tables`（内含三个 CSV） |

自检：

```bash
python r19_00_common.py     # 打印 PATHS，并核对 chance 公式
```

它还会打印 `E[AP]` 的三列对照（精确式 / 20 000 次 Monte Carlo / 旧式）。
三列应当只在旧式上明显偏低——见第 6 节。

---

## 2. 脚本清单、运行命令与耗时

耗时是在本机（Windows，纯 CPU，无 GPU）实测或按实测排序开销外推的量级。
`r19_01` 的耗时由"每查询一次 argsort"主导，与 gallery 大小近似成正比。

| 脚本 | 依赖 | 典型命令 | 本机实测耗时 | 目标机器（有 CUDA） |
|---|---|---|---|---|
| `r19_00_common.py` | numpy | `python r19_00_common.py` | 2 s | 1 s |
| `r19_01_series_masked.py` | numpy（可选 torch 加速矩阵乘） | `python r19_01_series_masked.py --quick --resume` | **实测（300 查询/类）**：NWPU 0.3 s、RSOD 7 s、TGRS 13 s、UAVDT 100 s、DOTA 96 s、**VisDrone 9.5 min** → 约 12 min/模型；6 模型 × 6 数据集 ≈ 75 min | 同左（矩阵乘在 GPU，排序仍在 CPU） |
| `r19_02_readout_manifest.py` | **torch + 权重** | `python r19_02_readout_manifest.py --device cuda` | 仅 `--dry-run`（0.3 s） | 64 图 × 32 checkpoint，约 10–25 min |
| `r19_03_variance_specs.py` | numpy/scipy | `python r19_03_variance_specs.py --lofo` | 20 s（含 LOFO 约 3 min） | 同左 |
| `r19_04_assoc_robust.py` | numpy/scipy | `python r19_04_assoc_robust.py` | 2 min（5000 次 family-block bootstrap） | 同左 |
| `r19_05_scene_grouped.py` | numpy/Pillow/sklearn | `python r19_05_scene_grouped.py --reuse-hash` | 首次哈希 17.5 万图约 12 min，之后 0；k-NN 约 15 min | 同左 |
| `r19_06_crop_task_link.py` | **torch + 权重** | `python r19_06_crop_task_link.py --device cuda` | 仅 `--dry-run`（20 s/数据集） | 2 数据集 × 4 条件 × 8 模型，约 2–4 h |

`--quick` 把 `r19_01` 的查询上限设为每类 300 张、模型限定为 14 个代表 checkpoint
（与 `05_source_context_readout/r01` 的既有跑法一致，便于对账）。

**默认种子是 `20261117`，不是常见的 2026xxxx 新种子。** 论文表 `tab:series` 的
0.851 → 0.397、dR1 = −0.4544 与 46 个重抽样单元都是在这个种子下的类别平衡子样本上得到的。
换成别的种子，点估计会动 0.002–0.003、区间端点会动 0.01 左右——数值上不算错，但与论文
不再逐位一致。复现论文请保持默认；只想验证流程可随意换。

---

## 3. 产物清单

全部落在 `$R19_OUT`。

### 正文主表（r19_01）

| 文件 | 内容 |
|---|---|
| `T1_series_main.csv` | 每数据集一行、模型间算术平均的序列屏蔽主表（24 列，字段名固定） |
| `T1_series_paired.csv` | 逐 `(model, dataset, scope, condition)` 明细；`scope ∈ {paired, all}` |
| `T1_series_group.csv` | 九组在三条件下的均值 + 排序是否变化（含逆序对数与对调的组合） |
| `T1_series_paired_summary.csv` | 模型级 `dR1` / `dmAP` 的 median / IQR |
| `tab_series_main.tex` | booktabs 表，`\input` 即用 |
| `R19_01_report.md` | 口径、样本量、判读、局限 |

### 其它

| 文件 | 内容 |
|---|---|
| `T2_readout_manifest.csv`、`T2_propagation.csv`、`tab_readout.tex`、`R19_02_report.md` | 32 个 checkpoint 的读出验收清单 |
| `T3_variance_specs.csv`、`T3_variance_lofo.csv`、`T3_variance_diag.csv`、`tab_variance_specs.tex`、`R19_03_report.md` | 四规格方差分解 |
| `T4_assoc_main.csv`、`T4_assoc_familyblock.csv`、`T4_assoc_loco.csv`、`T4_assoc_perdataset.csv`、`T4_mlrsnet_exclusion.csv`、`tab_assoc_main.tex`、`R19_04_report.md` | 几何–效用关联稳健性 |
| `T5_overlap_groups.csv`、`T5_scene_grouped.csv`、`T5_transfer.csv`、`T5_class_alignment.csv`、`tab_scene_grouped.tex`、`R19_05_report.md`、`R19_hash_<dataset>.npz` | 近重复分组 + 跨数据集迁移 |
| `T6_crop_task.csv`、`T6_crop_paired.csv`、`tab_crop_task.tex`、`R19_06_report.md` | 裁剪几何 → 任务分数 |

CSV 统一 `utf-8-sig` + CRLF，浮点 6 位。表格类 CSV 字段名与任务书完全一致，
下游按名取值即可。无法计算的情形一律写字符串 `n/a`，绝不填 0 或猜测值。

`.tex` 约定：**完整 `table` 浮动体**（`\begin{table}[t] … \end{table}`），
只依赖 `booktabs`（`\toprule/\midrule/\bottomrule`），表注用 `\scriptsize` 段落，
不用 `threeparttable` / `siunitx` / `tabularx`。文档导言区只需
`\usepackage{booktabs}`。已在 TeX Live 2025 上实测 `\input` 五个表并成功编译。

---

## 4. 哪些论文数字需要回填

**本包不产出最终稿，只产出可核对的数字。** 下表说明每个数字从哪来、回填到哪。

### 状态一览（截至本轮）

**已回填（正文/摘要已采用，数值已核对一致）**

| 数字 | 正文位置 | 来源 |
|---|---|---|
| R@1 UAVDT 0.851→0.397（−45.4 pp）、mAP 0.350→0.340 | 摘要、贡献 2、§3.8.3、`tab:series` | `r01` 归档表；口径 = 每类 ≤300 查询的类别平衡子样本 |
| 序列重叠 1.000 UAVDT / 0.048 VisDrone / 0.000 NWPU | §3.8.3 | `T1_series_main.csv` + `T1_series_join_audit.csv` |
| 三数据集序列键不可用 | §3.8.3、`tab:series` 表注 | `T1_series_join_audit.csv`（`join_fails` / 版本 / 格式三种原因分列） |
| family 份额 22→81 (R1)、30→85 (R3)，GFM 单独导致 | §3.8、S18b | `T3_variance_specs.csv` + `T3_variance_lofo.csv` |
| ρ=+0.543 (p=0.0013) 与归一化后 ρ=+0.624 (p=1.3e-4) | 摘要、贡献 4、正文 | `T4_assoc_main.csv` 的 `d2_raw` 与 `d2_Frechet`（over_d） |
| 随机删减对照（几乎不掉分） | §4 机制段 | `T1_series_main.csv` 的 `mAP_randdrop` |

**待回填 / 尚未被正文使用**

| 数字 | 来源 | 状态 |
|---|---|---|
| `dR1_ci_lo/hi`、`dmAP_ci_lo/hi`（查询等权 CI） | `T1_series_main.csv` | 待回填；正文 696 行 `%% R19-TODO` 等这一列 |
| `dR1_unitweighted`、`dmAP_unitweighted` | 同上 | 新增列，作对照用，正文是否引用待定 |
| 场景来源不相交：`share_in_multi_group`、`delta_pp`、`T5_scene_grouped_bygroup.csv` | `T5_*` | 待回填（正文已框定为上界，数值待引） |
| 跨域迁移 `transfer_top1` / `within_top1` / `delta_pp` / Kendall τ | `T5_transfer.csv` | 待回填 |
| `deterministic`、`mask_ratio_at_eval`、`n_tokens_*` | `T2_readout_manifest.csv` | 待实测（本机无 torch，现全为 `n/a`） |
| 裁剪四条件的 dR3↔dmAP | `T6_*`（未生成） | 待实测（需 torch） |

| CSV 字段 | 论文位置 | 现状 / 回填要点 |
|---|---|---|
| `T1_series_main.csv` → `R1_before` / `R1_after` / `dR1` | 正文表 `tab:series`；摘要中"45.4 个百分点" | **摘要的 45.4 pp 对应 UAVDT 在 `--quick`（每类 300 查询、类别均衡）口径下的 `dR1`**。回填时必须同时写明：查询上限 300/类、类别被均衡（UAVDT 自然分布是 car 占 94.7%）、模型间平均、`d` 定义为 `series - none`。若改用全量查询，UAVDT 的 `R1_before` 会升到约 0.93，`dR1` 随之改变。 |
| `T1_series_main.csv` → `mAP_before` / `mAP_after` / `dmAP` | 正文表 `tab:series` | 注意 UAVDT 上 `dmAP` 很小（约 -0.016）而 `dR1` 极大：mAP 被大量同类候选摊平，机会水平高达 0.333。正文若只报 `dR1` 会被质疑，建议两列并排。 |
| `T1_series_main.csv` → `chance_mAP_before/after`、`excess_mAP_before/after` | 正文与 SM 的机会水平表 | **与 `05_source_context_readout` 的 `base_mAP` 不可直接互换**，见第 6 节。旧值保留在 `T1_series_paired.csv` 的 `chance_mAP_legacy` 列，用于对账。 |
| `T1_series_main.csv` → `dR1_ci_lo/hi`、`dmAP_ci_lo/hi`、`n_resample_units` | 正文误差棒 / SM 统计小节 | 单位是**采集序列**（VisDrone 视频前缀、UAVDT 序列号）；NWPU 退化为源影像 id。`n_resample_units < 5` 时该行是 `n/a`。**注意两个口径**：表里的 `dR1` 是查询等权（与 S13.4 可比），CI 的统计量是单位等权（能重抽的只有采集单位）。单位内查询数不等时两者会分离，`R19_01_report.md` 第 4 节同时给出两个点估计。正文若引 CI 就引单位等权那一列。 |
| `T1_series_main.csv` → `grouping_unit = series_unavailable` 的行 | 正文表 `tab:series` 的空缺行 | DOTA-v2.0、TGRS-HRRSD、RSOD 三个数据集的序列/同源键不可信（理由见 `r19_00_common.NO_IMAGE_MAP`），一律报 `n/a`，`none` 基线仍可用。**不能**把它们的"屏蔽后分数"读成"没有泄漏"。 |
| `T1_series_main.csv` → `R1_randdrop` / `mAP_randdrop` | SM 对照表 | 等量、类别构成匹配的随机删减对照。`series` 与 `randdrop` 之差才是序列泄漏的净效应。 |
| `T1_series_group.csv` | 正文"组排序是否变化"那句 | `same_order` / `n_inversions` / `swapped` 三列直接决定这句话能不能写。 |
| `T2_readout_manifest.csv` → `mask_ratio_at_eval` | 方法小节"读出" | MAE 系在 `eval()` 下仍随机遮蔽的比例。大于 0 就必须在方法里写明，并说明特征是否多次平均。 |
| `T2_readout_manifest.csv` → `deterministic` / `repeat_cos_min` | SM 可复现性小节 | 非确定的 checkpoint 必须固定种子或多次平均；否则单次特征不可复现。 |
| `T3_variance_specs.csv` → `share_family` | 正文"家族解释了 X% 方差" | **强依赖规格**：R1 的 family 份额在 S1（13 个多成员家族）是 0.218，在 S4（全 15 家族）是 0.807。正文写 0.807 就必须同时给出 S1，否则等于把一个规格选择当结论。 |
| `T3_variance_specs.csv` → `var_dataset` | 正文方差分解表 | 分母口径是 **6 个数据集等权**（`var(gamma)=Σγ²/(D-1)`）。这是分析选择，不是数据属性；`T3_variance_diag.csv` 的 `var_dataset_obsweighted` 是按观测数加权的对照值。 |
| `T3_variance_diag.csv` → `at_boundary` / `cond_XtViX` / `converged` | SM 稳健性 | `at_boundary=True` 的格子只能读成"在 0 附近"。 |
| `T4_assoc_main.csv` → `rho` / `q_bh` | 正文表 9 及"几何–效用关联"段落 | BH 在 scene 块（m=12）与 object 块（m=6）**分别**做。`d2_Frechet` 有三个尺度（`raw` / `over_d` / `pca32`），只有在 `frechet_normalized` 列写明用了哪个，rho 才有意义。 |
| `T4_assoc_familyblock.csv` → `rho_ci_lo/hi`、`sign_consistency` | 正文误差棒 | 按家族整块重抽；32 个模型 ≠ 32 个独立样本。 |
| `T4_assoc_loco.csv` → `max_abs_shift` | SM 单点敏感性 | 单点能拉动 rho > 0.15 的格子不能作为正文主张。 |
| `T4_assoc_perdataset.csv` | 正文"在几个数据集上同号" | **口径限制**：任务分数只有模型级均值，这是"模型级任务分数 × 逐数据集几何"，不是"逐数据集的关联"。正文必须写清。 |
| `T5_overlap_groups.csv` → `share_in_multi_group` | 正文场景级泄漏的上界 | < 0.05 时不要调阈值。这本身是结论："这些基准不存在可检出的近重复泄漏"。 |
| `T5_scene_grouped.csv` → `random_split_top1` / `group_split_top1` / `delta_pp` | 正文表 `tab:scene_grouped` | 训练集已按类下采样到与随机划分同规模，`delta_pp` 不含"训练量变少"这一因素。 |
| `T5_transfer.csv` → `transfer_top1` / `within_top1` / `delta_pp` | 正文跨数据集迁移表 | 只用**类名字面交集**；`n_common_classes` 因 pair 而异，跨 pair 的 `delta_pp` 不可横向比较。 |
| `T6_crop_task.csv` / `T6_crop_paired.csv` → `dR3` / `dmAP` / `same_sign` | 正文"几何能否代理效用" | `shrink_edge - shrink` 上 dmAP 的移动是背景内容的直接证据；`same_sign` 的同向比例决定 R3 能否当代理变量。 |

---

## 5. 常见报错与处置

### `COCO <missing>`：**换机器后最常见，也最致命**

`r19_00_common.py` 探测不到 COCO 标注根。后果不是「少一列」，而是 `r19_01` 的 series / source 条件**全部**变成 `series_unavailable`，UAVDT 那条 45.4 个百分点的主结果直接消失；`r19_05` Part B 与 `r19_06` 也跑不了。所以 `r19_01` 现在遇到这种情况会**直接退出（返回码 2）**，除非显式加 `--allow-no-coco`。

先让脚本自己找（只从名字带 paper/data/project/论文 等关键词的一级目录往下走，深度上限 6，秒级；找不到会自动转全盘受限深度扫描）：

```bash
python r19_00_common.py --scan
```

它会打印形如

```
  PowerShell : $env:R19_COCO='E:\02_PaperData\20251102_MLLMGeneralizationEvaluation\OriginData_COCO_format'
  bash       : export R19_COCO='E:/02_PaperData/20251102_MLLMGeneralizationEvaluation/OriginData_COCO_format'
```

**本项目实际布局是 COCO 与特征缓存在同一个 PaperData 目录下**，即
`<R19_DATA>/OriginData_COCO_format`。`_probe_coco()` 现在**优先**在这一层找，
所以数据整包拷过来时不必设任何环境变量；设了也会被识别。把 `R19_COCO` 指到
`OriginData_COCO_format` 的**上一层**（也就是数据根）也能用，`_unwrap_coco()` 会自动下沉。

需要的是 `<R19_COCO>/<dataset>/annotations/instances_train.json` 与 `instances_val.json`。
不需要原始检测影像，只要 `images` 数组里的 `file_name`。若这台机器上根本没有这批 COCO 标注，
就必须从原机器拷过来：`VisDrone2019-DET-COCO` 53 MB、`UAVDT_COCO` 28 MB、`RSOD-COCO` 1.0 MB、
`NWPU_VHR_10_COCO` 0.7 MB，合计约 83 MB（只需 `annotations/`，不要影像）。
DOTA 与 TGRS 不用拷——前者发布的是 v1.5 标注、后者是 VOC 格式，脚本本来就把它们判为键不可用。

### `TABLES <missing>`：只影响 r19_03 / r19_04

**正常情况下不会出现**：代码包自带 `06_protocol_sensitivity/paper_tables/`，里面是 r19_03 / r19_04
唯一需要的三个输入表，`_probe_tables()` 按**相对本文件**的位置优先取它，不依赖盘符与环境变量：

```
06_protocol_sensitivity/paper_tables/
  S10_Frechet_cross_dataset.csv                     6.4 KB
  S20.5_model_level_table.csv                       3.7 KB
  feature_space_metrics_summary_per_dataset.csv    25 KB
```

三个文件缺一个就会退回扫描并报 `TABLES <missing>`。补法：把 `r19_tables_min.zip` 解压进
`paper_tables/`（三个 CSV 平铺，不要再套一层 `tables/`），或用 `--tables <dir>` / `R19_TABLES`
指到别的完整目录（必须是那三个文件所在的那一层，不是它的上一层）。

要跑更全的表格分析时，也可以整目录指向论文的 `supporting_materials/tables`（1.9 MB / 59 个文件）。

### `ModuleNotFoundError: No module named 'libraries'`

`r19_02` / `r19_06` 需要**按文件路径**加载仓库根下的
`00_Step1_VFM_classification_extraction_features.py`，而该脚本在**模块级**执行
`from libraries.RSP.rsp_model import init_rsp_model`。若直接 `exec_module`，
`sys.path[0]` 是 `06_protocol_sensitivity/`，`libraries` 不可见，于是报这个错。

`r19_00_common.load_repo_module()` 已经显式把**仓库根**（`06_protocol_sensitivity` 的上一级）
插进 `sys.path` 并在加载期间切到该目录，正常情况下不会再出现。若仍报错，只有两种原因：

1. `06_protocol_sensitivity/` 不是放在仓库根下（例如被单独拷到了别处）——
   把它放回 `<repo>/06_protocol_sensitivity/`；
2. 仓库根下确实没有 `libraries/` 目录——从原工程补齐。

补一句 `--dry-run` 可以先跑通流程（不加载权重），但它**不会**填出任何实测列。

### `no torch`

`r19_02` / `r19_06` 会打印 `本机无 torch`。两者都支持 `--dry-run`，
只输出预期配置与规模，实测列写 `n/a`。**`n/a` 不是 0，不能当已知值写进正文。**

### 行序错位（指标对不上论文）

原始提取脚本用的是 `os.listdir` 的**未排序**顺序：

* `00_Step1_VFM_classification_extraction_features.py`：类名 `sorted`，类内不排序；
* `00_Step1_VFM_detection_extraction_features.py` L234：完全不排序。

如果用 `sorted()` 重建标签，`.npy` 的行与文件名就会错位，指标会莫名其妙地偏低。
本包默认复刻 `listdir` 顺序。排查时对比：

```bash
python r19_01_series_masked.py --order sorted   # 诊断用
python r19_01_series_masked.py --order listdir  # 正式（默认）
```

**判据**：`r19_01` 在 `--order listdir`、全量查询、`none` 条件下，应逐位复现
`S13.4_retrieval_evaluation.csv`。本机已实测：NWPU-VHR-10 的
`DINOv3-ViT-Base-lvd1689m` = R@1 0.9961 / mAP 0.8922，
`Aerial_SwinB_MI` = 0.7135 / 0.2588，`google-vit-base` = 0.9845 / 0.8103，
与论文表完全一致。若你的机器上对不上，先查 `--order`。

**本机的实测结论**：在这台机器的 NTFS 上，`os.listdir` 的顺序**恰好等于**
`sorted` 顺序（UAVDT 的 3 个类目录、NWPU 的 10 个类目录逐一比对，全部一致）。
所以 `--order` 在本机不改变任何结果，它是一道**保险**而不是必须设置的参数。
换机器（尤其 Linux / 网络盘 / 重新拷贝过的目录）时顺序可能不同，
那时才需要它。判断依据仍然是上面那条：能否逐位复现 S13.4。

### 显存不足 / 内存不足

* `r19_01`：`--block`（默认 64）控制一次进内存的相似度矩阵 `block × n_gallery`。
  DOTA 的 gallery 有 268 627 个裁剪，`--block 64` 时单块约 68 MB（float32）。
  显存/内存不够就降到 16。排序在 CPU 上做，所以 GPU 只省矩阵乘。
* `r19_05`：`--max-per-class 100`（默认 200）。MLRSNet 有 109 161 张图，
  全量 k-NN 不可行（76k×33k×768 ≈ 1.9e12 flops）。
* `r19_06`：`--per-class` / `--gallery-per-class`。
* `r19_02`：`--per-class 1`（默认 1，共 64 张图）。

### `--resume` 只对 `r19_01` 有意义

`r19_01` 把已完成的 `(model, dataset)` 记进 `$R19_OUT/T1_series_paired.csv`
与 `$R19_OUT/cells/T1_<dataset>.npz`，`--resume` 会跳过它们。
其它脚本天生幂等，重跑覆盖同名产物。`r19_05` 的图像哈希缓存在
`R19_hash_<dataset>.npz`，默认 `--reuse-hash` 会复用。

---

## 6. 一处关键口径：chance mAP

`05_source_context_readout/r00_common.py` 里

```python
expected_AP(N, r) = (r + 1) / (N + 1)
```

**这不是随机排序下 AP 的期望。** 随机排序下 AP 的精确期望是

```
E[AP] = ( H_N + (r-1)/(N-1) · (N - H_N) ) / N ,   H_N = Σ_{t=1..N} 1/t
```

推导：`AP = (1/r) Σ_t 1[t relevant] · R_t / t`，其中 `R_t` 是前 `t` 位里的同类数；
给定第 `t` 位相关，`R_t - 1 ~ Hypergeom(N-1, r-1, t-1)`，故
`E[R_t | t relevant] = 1 + (t-1)(r-1)/(N-1)`，对 `t` 求和即得。
`r = 1` 时退化为 `H_N / N`，`r = N` 时退化为 1，两端都对。

数值差别不是小数：

| N | r | 精确 `E[AP]` | 旧式 `(r+1)/(N+1)` | 旧式偏低 |
|---|---|---|---|---|
| 100 | 1 | 0.0519 | 0.0198 | 2.6× |
| 100 | 5 | 0.0902 | 0.0594 | 1.5× |
| 1000 | 10 | 0.0164 | 0.0110 | 1.5× |
| 20 | 1 | 0.1799 | 0.0952 | 1.9× |

稀有类（`r` 小）上偏低最多，而稀有类正是 UAV 检测数据集的主要构成。
旧式把机会水平压低 ⇒ `excess_mAP = mAP − chance_mAP` 被抬高 ⇒
"超出随机的部分"被高估。`r19_00_common.py` 一律用精确式，
旧式只作为 `chance_mAP_legacy` 列保留对账。

`R@1` 的旧式是对的（`1 − C(N−r,1)/C(N,1) = r/N`），不需要改。

---

## 7. 统计口径速查

| 项 | 本包的做法 | 为什么 |
|---|---|---|
| 误差棒的 `n` | 采集序列 / 源影像 id，不是 tile、patch、crop、frame | 同序列的相邻帧高度相关，按帧重抽会把 CI 做窄 |
| bootstrap | 先按单位聚合，再对单位做 1000 次百分位重抽 | 同上 |
| 机会水平 | 每个查询用自己的有效候选库 `(N, r)` 重算 | 屏蔽改变了候选库，用统一基线会混淆"屏蔽效应"与"机会水平变化" |
| 查询集合 | 主表用固定 `Q*`（屏蔽后仍有同类正样本），另报全查询口径 | 条件在屏蔽后的变量上会引入选择效应，两个口径都要给 |
| 家族级推断 | family-block bootstrap（15 个块）；LOCO 报单点影响 | 32 个 checkpoint 不等于 32 个独立样本 |
| 多重比较 | scene 块与 object 块分别 BH | 两族假设，合并校正过度保守 |
| 方差分解 | 四种规格（S1/S2/S3/S4）+ LOFO | 两个单成员家族会让 `u_f` 与 `v_m` 混淆，份额可任意漂移 |
| 分组划分 | 按组 70/30，且训练集按类下采样到与随机划分同规模 | 否则 `ΔTop-1` 混入"训练量变少" |
| 效率主张 | 本包**不产出任何效率数据** | 参数量 / FLOPs / 延迟必须在目标硬件实测，不能用桌面 GPU 换算 |

---

## 8. 还没做的部分（AUTHOR_INPUT_NEEDED）

1. **逐数据集的 Fréchet。** `S10_Frechet_cross_dataset.csv` 只有 32 模型 × 15 配对，
   `r19_03` 用"该数据集参与的 5 个配对的均值"代替，这是派生量。
   严格版需要原始图像级特征重算逐数据集平方 Fréchet。
2. **共享主成分空间里的 Fréchet。** `r19_04` 的 `pca32` 只是按 `32/d_feat` 线性缩放，
   不是真正的子空间对齐（Procrustes / CCA）。`supporting_materials/tables` 里
   只有 PCA 结果的**路径列**，没有得分矩阵，做不了。
3. **剔除 MLRSNet 后的关联复算。** 任务分数（NMI / kNN / mAP）只有模型级均值，
   没有逐数据集值，`T4_mlrsnet_exclusion.csv` 只有几何侧能算。
4. **真正的窗口扩大实验**（`r19_06` 的 `tight` 只上采样已有像素）。
   需要原始检测影像，两台机器上都只有 224 裁剪。
5. **`r19_02` 的全部实测列**：`mask_ratio_at_eval`、`n_tokens_*`、`deterministic`、
   `repeat_cos_min`。编写环境无 torch，CSV 里现在是 `n/a`。
6. **`r19_01` 的 DOTA / VisDrone 全量结果**：单模型约 33 min（DOTA）与 18 min
   （VisDrone），29 个模型全量约 28 h。建议 `--quick`。
7. **效率口径**（参数量 / FLOPs / 延迟 / 显存 / 功耗）：本包不涉及。
8. **RSOD 的序列/同源键**：验证集只有约七成裁剪能回溯到源影像，回溯成功的也会塌到
   四个类别前缀上，键不可信，故按 `series_unavailable` 报 `n/a`。要拿到可用的键，
   必须重新导出 RSOD 的裁剪文件名（在文件名里保留原始影像名）后重抽特征。

---

## 9. 目录结构

```
06_protocol_sensitivity/
├── README.md                      本文件
├── run_all.py                     统一调度（--stage cpu|gpu|all）
├── r19_00_common.py               共享底座（路径、行序、chance 精确式、tex 写出）
├── r19_01_series_masked.py        序列屏蔽检索主表
├── r19_02_readout_manifest.py     读出验收清单（需 torch）
├── r19_03_variance_specs.py       方差分解四规格
├── r19_04_assoc_robust.py         几何–效用关联稳健性
├── r19_05_scene_grouped.py        近重复分组 + 跨域迁移
└── r19_06_crop_task_link.py       裁剪几何 → 任务分数（需 torch）
```

产物在 `../06_protocol_sensitivity_out/`。
