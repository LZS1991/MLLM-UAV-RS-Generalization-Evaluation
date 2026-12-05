# R20 核验包：论文数值的可复现性核验（ISPRS P&RS 投稿）

本包**只做核验，不产出新方法结论**。目标是把论文里最容易被审稿人质疑的四个数字
来源逐条摊开：①"按采集序列屏蔽后 R@1 从 0.851 掉到 0.397"；②场景分组切分下
Top-1 的变化；③"CLS 与 patch-mean 读出"的 token 归属；④各分析到底用了多少个
checkpoint。

**不修改任何论文 tex 文件，不修改 `06_protocol_sensitivity/` 的代码。** 所有输出写到
`07_uavdt_four_condition_out/`，每个数字都能回溯到本包生成的一个 CSV。

---

## 0. 环境与依赖

| 项 | 值 |
|---|---|
| Python | `C:\Users\lwj28\.workbuddy\binaries\python\envs\default\Scripts\python.exe`（3.13，numpy 2.5） |
| 依赖 | **只有 numpy + 标准库**。不需要 torch、不需要 GPU、不需要 transformers |
| 复用模块 | `../06_protocol_sensitivity/r19_00_common.py`、`r19_01_series_masked.py`（import，不复制逻辑） |
| 数据根 | `G:\02_PaperData\20251102_MLLMGeneralizationEvaluation`（另一台机器为 `E:\02_PaperData\...`） |
| 输出根 | `../07_uavdt_four_condition_out/`（可用 `R20_OUT` 覆盖） |

路径探测全部复用 r19：`DATA / FEAT_DET / FEAT_CLS / COCO / TABLES`。
自检：

```bash
python r20_00_common.py          # 打印六条路径 + r19 模块位置，退出码 0
```

---

## 1. 脚本清单与现实口径

### `r20_00_common.py`：公共层
- 把 `../06_protocol_sensitivity` 插进 `sys.path`，`import r19_00_common as C`、`import r19_01_series_masked as S`；
  缺目录或 import 失败 → 明确报错 + `exit(2)`（绝不静默降级）。
- `C.set_out()` 把 `OUT` 切到 `07_uavdt_four_condition_out`（`R20_OUT` 可覆盖），
  **避免覆盖 r19 已被论文引用的归档表**。
- 新增工具：`boot_ci_units(values, units, n_boot, seed)`（按重抽样单位聚合后再重抽的
  百分位区间——**不做查询级重抽**）、`write_csv/write_tex/read_csv` 薄封装、
  `check/result_block`（统一 PASS/FAIL 输出）。
- 常量：`MODELS14`（论文的 14 个代表 checkpoint，逐字对齐 r19 的 `QUICK_MODELS`）、
  `PAPER`（论文基准值，仅用于对账，不参与任何数值填充）。

### `r20_01_uavdt_retention.py`：核心，正样本保留率 + 四条件检索

**audit（纯元数据，实测 ~10 s）**
- 输入：`FEAT_DET/<dataset>/<model>/{train_data,val_data}` 的特征形状（mmap，不载入）
  与 `DATA/<dataset>/<split>/<class>/*.jpg` 的文件名、COCO `images`/`annotations`。
- 逐查询计算：屏蔽前/后候选总数、同类正样本数、屏蔽后零正样本查询数、
  参与屏蔽的独立序列数。
- 关键恒等式（无矩阵运算）：`pos_after(q) = |class(q)| − |{g : class(g)=class(q) ∧
  series(g)=series(q)}|`，用 `Counter` 统计 `(unit, class)` 组合，O(N_g)。
- **`n_gallery_after` 给两列**：900 查询子样本均值（与 r19 的 T1 口径一致）与
  **全量验证查询均值**（论文表 10 的口径）。两者不是一回事，混用会差几十到几百。

**score（需特征，CPU 排序，14 模型 × 20 draws ≈ 50–70 min）**
四个条件，同一批查询、同一份排序（`argsort` 只做一次），只换 keep 掩码：

| 条件 | 掩码 | 用途 |
|---|---|---|
| `none` | 全库 | 上界 |
| `series` | 去掉与查询同采集序列的全部候选 | 论文的核心结论 |
| `rand_class_matched` | 逐查询逐类**精确保留与 series 相同数量**后均匀随机挑（20 draws） | 论文的公平对照 |
| `rand_equal_size` | 只保证**总量**相同、不看类别（5 draws） | 对照的对照：证明"只控总量"不够 |

- 三者都复用 r19：`S.load_side`（读侧 + 屏蔽键）、`S._gram`（块内相似度）、
  `S._cond_stats`（给定全序与掩码算逐查询 R@k/mAP）、`S._rand_keep(mode='exact')`。
  **本包没有重写这些逻辑。**
- `rand_class_matched` 为什么必须按类：屏蔽删掉的不只是数量，还有类内结构
  （同一段视频里同类目标特别多）。若只对总量做随机删减，删掉的量一样但类内分布
  不变，R@1 会虚高——这正是 `rand_equal_size` 与 `rand_class_matched` 的差别所在。

输出：
| 文件 | 内容 |
|---|---|
| `T1_retention_audit.csv` | 三个目标级数据集的屏蔽前后统计（约定列 + 追加列） |
| `T1_retention_perclass_example.csv` | 逐类剩余数示例（说明"按类匹配"要匹配什么） |
| `T2_paired_models.csv` | `model,condition,n_query,R1,R5,mAP,chance_R1,chance_mAP,draw_sd_R1`（+`draw_sd_mAP`,`n_gallery_after_mean`） |
| `T2_summary.csv` | 每条件 14 模型均值/±SD + series 与 rand_class_matched 的配对差 95% 区间 |
| `T3_class_match_check.csv` | 逐模型 `max_abs_diff_per_class_counts`（应恒为 0） |
| `tab_uavdt_paired.tex` | 可直接 `\input` 的 booktabs 表 |

判据（脚本自己打印 PASS/FAIL）：`none` R@1=0.851、mAP=0.350；`series` R@1=0.397、
mAP=0.340；chance mAP 0.333385→0.332445；`share_query_with_positive_after`=1.000；
`n_query_zero_pos_after`=0；`max_abs_diff_per_class_counts`=0；
`rand_class_matched` R@1≈0.848 且比 `series` 高 ≥0.35。

#### draws 口径：默认 5，`--draws 20` 是高精度档

`--draws` **只影响 `rand_class_matched` 与 `rand_equal_size` 两个对照条件**：
`none` / `series` / mAP / chance 与 draws 完全无关（它们不消费随机数），
所以论文正文的 0.851032 / 0.396667 / Δ−0.4544 在任何 draws 下都逐位相同。

抽样噪声（从 20 draws 的 `draw_sd_R1` 逐查询方差估出，14 模型）：

| 量 | 值 |
|---|---|
| 单模型单次抽样的 R@1 标准差（14 模型**均值**） | 0.0122 |
| 同上（**中位数**） | 0.0061 |
| 同上（范围） | 0.0013 – 0.0385 |
| 14 模型均值在 **5 draws** 下的标准误 | **0.00145** |
| 14 模型均值在 **20 draws** 下的标准误 | **0.00073** |
| 5 与 20 draws 两次估计的期望差 | ≈ 0.0016 |

> 注意：常被引用的 `0.0017` 是 **DINOv3-ViT-Base 单个模型**的 `draw_sd_R1`
> （强模型几乎不会被随机删掉同类候选，噪声自然小），**不能当总体数字**。
> 弱模型（RSP-RN-50 / Sentinel2_SwinB_MI）的 sd 达 0.032–0.039，是 20 倍差距。
> 因此"5 draws 够不够"取决于结论落在哪个模型上；对本节结论（45 pp 的差）
> 5 draws 足够，对 `rand_class_matched` 与 `none` 的 0.25 pp 级差异则建议 20 draws。

默认值取 **5**（与论文正文 "five independent draws" 一致）；`--draws 20` 保留为
高精度档，机时约 4 倍。本包交付的主表（`07_uavdt_four_condition_out/T2_*.csv`）用
**20 draws** 生成，5 draws 的对照结果另存 `_draws5/`（见 `R20_report.md` 第 10 节）。

### `r20_02_scene_grouped_table.py`：场景级分组切分（秒级）
- 输入：`06_protocol_sensitivity_out/T5_scene_grouped.csv`（48 行 = 6 数据集 × 8 checkpoint）
  与 `T5_overlap_groups.csv`（取 `largest_group` 与全量图数）。缺文件时 `--recompute`
  调 `r19_05_scene_grouped.py --reuse-hash`。
- 输出 `T4_scene_grouped_perdataset.csv`（6 行）+ `tab_scene_grouped.tex`。
- `delta_pp` = **分组 − 随机**（负值 = 随机划分虚高）。`kendall_tau` 给的是两种划分下
  checkpoint 排序的一致性——它回答"SOTA 排序会不会因为换划分而变"。
- 注意 `n_images_evaluated` 是**实际评估的子样本**（r19_05 默认每类 200 张），
  不是数据集全量；全量另给 `n_images_full` 一列。

### `r20_03_readout_token_audit.py`：读出路径静态审计（秒级，不加载权重）
- **结构层**：`ast` 解析 `libraries/MTP/vit_rvsa_mtp.py`，检查 `RVSA_MTP.__init__`
  是否定义 `self.cls_token`、`pos_embed` 形状是否含 `+1`、`forward_features` 是否
  `cat` 了 CLS。
- **声明层**：从 `01_extraction_audit/common.py` 抽取**每个 family** 的
  `Loaded(..., n_prefix=, has_cls=)`（括号配平扫描 + 归属函数/分支判定，附行号）。
- **实测层**：`revision_out/E_readout_sensitivity.csv` 的 k-NN Top-1。
- 输出 `T5_readout_audit.csv`（每模型一行，AID 数值）、`T5_readout_audit_by_dataset.csv`
  （两数据集）、`T5_family_prefix_declarations.csv`（family 级声明）。
- `interpretation` 机器可判：`global_token` / `first_patch_token` / `pooled_only`，
  判定规则写在 `interpret()` 里，优先级 结构层 > 实测层（cls 比 patch_mean 低 10 个
  点以上就判"cls 位其实是 patch"）> 声明层。

### `r20_04_effective_counts.py`：有效样本量台账（秒级）
- 六项分析各自纳入多少 checkpoint，逐个写出被排除的是谁、为什么。
- 只读归档 CSV，**不重算指标**；文件不在本机写 `missing` 并标 `AUTHOR_INPUT_NEEDED`。
- 输出 `T6_effective_counts.csv`。

### `run_all.py`
```bash
python run_all.py --stage all                    # audit -> tables -> score
python run_all.py --stage tables
python run_all.py --stage score --models DINOv3-ViT-Base-lvd1689m --draws 20
```
任一步失败继续，最后汇总 OK/FAIL。`--skip-score` 可跳过慢阶段。

### `r20_05_report.py`：由 CSV 生成 `R20_report.md`（秒级）
报告里的每个数字都由脚本从同目录 CSV 读出，**不手抄**：手抄会让"报告里的数"与
"CSV 里的数"脱钩，而本包存在的意义就是数字可回溯。

### `r20_diag_ngal_unit.py`：口径诊断（秒级）
回答两个必然会被问到的问题：①`n_gallery_after` 到底是 142,600 还是 143,257.66
（前者 = 全量验证查询，后者 = 900 子样本）；②`order='listdir'/'sorted'` 会不会改变
查询子样本（结论：不会）。

---

## 2. 与论文哪张表/哪句话对应

| 论文位置 | 本包产物 | 判据 |
|---|---|---|
| 摘要 / 贡献 2 / §3.8.3 / 表 6（UAVDT R@1 0.851→0.397） | `T2_summary.csv`、`T2_paired_models.csv`、`tab_uavdt_paired.tex` | `r20_01` 的判据段 |
| 表 6 的"屏蔽后剩余正样本 >0 占比 1.000" | `T1_retention_audit.csv` | `share_query_with_positive_after`=1.000、`n_query_zero_pos_after`=0 |
| "随机删减对照后效应仍存在" | `T3_class_match_check.csv` + `T2_summary.csv` 的 `rand_class_matched` 行 | 逐类计数差=0 且 rand_cm R@1≈0.848 |
| 表 7（重叠审计，R20 后拆为表 7 + 表 8） | `T4_scene_grouped_perdataset.csv`、`tab_scene_grouped.tex` | 6 行、τ∈[0.90,1.00]、HelloRS32 Δmin≈−14.2 |
| §4.1.3 读出池化 | `T5_readout_audit.csv` | MTP-ViT-B = `first_patch_token`，63.11/93.02/92.98 |
| §方法 / SM 的"32 / 29 / 21 / 14 / 8 个 checkpoint" | `T6_effective_counts.csv` | 与论文自述一致，不一致打 MISMATCH |

---

## 3. 防泄漏与统计口径（本包自身的自查）

- **重抽样单位**：UAVDT/VisDrone 用采集序列，其余用源影像。CI 一律
  `boot_ci_units`（先按单位聚合再重抽），**没有**把单帧/单切片当独立样本。
- **配对**：四个条件共用同一批查询与同一份排序，逐查询配对差再平均，不做独立样本假设。
- **机会水平**：逐查询重算（候选数、正样本数都随掩码变），不沿用未屏蔽时的 chance。
- **随机对照**：按类精确保留数量（`exact`），并逐模型证明计数差为 0。
- **不覆盖证据**：输出目录与 r19 分离；r19 的归档表只读不写。
- **不编造**：缺文件一律 `missing` / `AUTHOR_INPUT_NEEDED`，不按"应该是多少"填。

---

## 4. 本机实测结果（2026-11-20，seed=20261117，14 checkpoint × 20 draws）

四条件，同一批 900 查询、同一份排序：

| Condition | R@1 | mAP | chance mAP | ΔR@1 vs none | ΔR@1 95% CI（按采集序列重抽 1000 次） |
|---|---|---|---|---|---|
| None（全库） | **0.851032** | 0.350425 | 0.333385 | — | — |
| Sequence-masked | **0.396667** | 0.340021 | 0.332444 | **−0.454365** | [−0.5078, −0.3846] |
| Random, class-matched | 0.848528 | 0.348989 | 0.332444 | −0.002504 | [−0.0038, −0.0013] |
| Random, size-matched | 0.850302 | 0.350435 | 0.333388 | −0.000730 | — |

**8/8 判据 PASS**，其中 `none` R@1 = 0.851032、`series` R@1 = 0.396667、
chance mAP = 0.333385/0.332444 与论文**逐位吻合**（论文 0.851032 / 0.396667 /
0.333385 / 0.332445）。全量 score 阶段实测 **3399.9 s = 56.7 min**（CPU，14 checkpoint）。
按类匹配的逐类计数偏差：14 个 checkpoint 全部为 **0**。

结论层面最重要的一行是 `rand_equal_size`：候选数一模一样（142,849），
但随机删的时候 R@1 只掉 0.07 pp，按采集序列删的时候掉 45 个百分点。
**下降不是"候选变少"造成的，是"删掉了谁"造成的。**

**5 draws 复核（论文正文口径）**：另跑一遍 `--draws 5 --draws-equal 0`（14 模型，
957.4 s = 16.0 min，结果在 `_draws5/`）：`none` / `series` / mAP / chance **逐位相同**
（它们不消费随机数），只有随机对照变：`rand_class_matched` R@1 = **0.848619**
（20 draws 为 0.848528，Δ = **+0.000091**）、mAP 0.348998（Δ +0.000009）、
ΔR@1 = −0.002413 [−0.003594, −0.001338]。逐模型 |Δ| 中位 0.00025、最大 0.0035。
⇒ **写 "five independent draws" 时引 5 draws 那组数，两档在 3 位小数上一致，但不能混用。**

---

## 5. 与论文/r19 归档的对账（必须写进 response letter）

1. **论文正文的四个数在本机可复现**（见上表）。`n_gallery_after` 的两个口径都能对上：
   论文表 10 的 **142,600** = 全量验证查询均值（实测 142,600.09，差 +0.09）；
   VisDrone 344,692（实测 344,691.65）、NWPU 3,121（实测 3,121.00）。
2. **`06_protocol_sensitivity_out/T1_series_main.csv` 与论文不一致，属过期中间产物**：
   它记 14 模型均值 R@1 = 0.84873、`n_resample_units = 48`、
   `n_gallery_after = 143,257.66`；本次为 0.851032 / 46 / 142,849.28。
   逐模型 `none` R@1 的 |本次 − 归档| 中位数 0.0044、最大 0.0333（逐模型明细见
   `R20_report.md` 7.1 节）。用 r19 自己的脚本以完全相同参数在本机重跑，得到的
   是本次这一列 ⇒ 差异来自**查询子样本**（另一份数据副本或另一次特征提取产出的
   行集合），不是代码。**建议**：正文与 SM 的逐模型表改用本包
   `T2_paired_models.csv`，并把 `T1_series_main.csv` 标为过期。
3. **UAVDT val 侧规模曾变过**：当前 `val_data` 共 31,347 个裁剪（bus 734 / car 29,688 /
   truck 925），而 `05_source_context_readout_out/R01_retrieval_conditions.csv` 记
   `n_query = 3884`；裁剪文件 mtime 为 2026-05-16（未再改动）。这是第 2 条最可能的成因。
4. **不要引用归档的 R@1 0.84873**：它既不是论文的数，也不是本机能复现的数。

---

## 6. AUTHOR_INPUT_NEEDED（本机缺、需作者提供）

1. **S27 外部微调 CSV**：本机既无 `paper_tables/S27*.csv`，也无
   `results/10_Step5_External_Validity/finetune_results.json`。论文自述"10 个进入、
   有效 8 个"，但**具体哪两个被剔除**无法在本机核对。
2. **S13.4 / S14b 的 SM 原表**：本机没有这两个文件，`r20_04` 用归档
   `03_pipeline_rebuild_out/R22_retrieval.csv`（32→29）与
   `R20_layerwise_vit.csv`（21）复算，结论一致但来源是"归档表"而非"SM 表"。
3. **另一台机器上的 r19 重跑结果**：用来确认第 6 节第 2 条是数据副本差异还是环境差异。
