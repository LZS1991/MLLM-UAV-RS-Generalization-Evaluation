# 02_metric_recompute：聚合量重算（回答评审第 1/2/3/4 条）

> 与 `01_extraction_audit` 的分工：那套解决「特征抽取对不对」，这套解决「论文里的聚合量对不对」。
> 本套只替换受重抽影响的 3 个模型（GFM_SwinB、MTP_ViT_B/L_RVSA）的 18 个 cell，
> 其余 29 个沿用归档值，保证与既有表格可对账。

---

## 一、环境

只需 NumPy / SciPy / scikit-learn / pandas，**不需要 GPU，也不需要 torch**。
（k-NN 那一步会 import 官方脚本，官方脚本会 import torch；若没有 torch，跳过 r01 即可，
其余五步不受影响。）

```bash
python 02_metric_recompute/run_all.py            # 全部六步，约 2.5 小时
python 02_metric_recompute/run_all.py --dry       # 只打印将执行的命令
python 02_metric_recompute/run_all.py --steps r04 r05   # 只跑纯表格的两步
```

### 路径（v3：TABLES 由 RESULT_DIR 派生）

`r00_common.py` 全部从仓库自带的 `utils/config.py` 取，无需手工配置：

| 项 | 取值 |
|---|---|
| `DATASET_DIR` | `Config().DATASET_DIR` |
| `ARCHIVE` | `Config().vfm_feature_cache_dir_cls` |
| `REPAIRED` | 上一项 + `_repaired` |
| `TABLES` | **`<RESULT_DIR>/tables`**（固定义，例：`E:/02_PaperData/.../00_Result/tables`） |
| `OUT` | `<仓库>/02_metric_recompute_out` |

`OUT` 可用环境变量 `R12_OUT` 改；若 `TABLES` 想换位置，用 `R12_TABLES` 覆盖。
两者是仅有的可选项，其余不需要设。

自检（会逐项打印 OK/MISS，并把缺的表格名点出来）：

```bash
python 02_metric_recompute/r00_common.py
```

各步还会检查自己需要的表格是否齐全（缺哪个报哪个，rc=2）：

| 步 | 需要的表 |
|---|---|
| r02 | `S12_CKA_Matrix_AID.csv`、`feature_space_metrics_summary_per_model.csv` |
| r04 | `S5_model_params.csv`、`feature_space_metrics_summary_per_dataset.csv` |
| r05 | `S31_mediation_merged_data.csv` |
| r06 | `feature_space_metrics_summary_per_dataset.csv`、`S13.2_kNN_metrics_summary.csv`、`S5_model_params.csv` |

> 诊断信息一律用 ASCII：Windows 控制台默认 GBK，中文会打成乱码。

### 进度怎么看（v4）

`run_all.py` 现在**逐行透传子进程输出**（同时写日志），每个大步骤内部都有带计数、
用时与剩余估计的行：

```
[1/6] r01  r01_official_knn.py   已用 0 分钟
  [ 1/18] GFM_SwinB | AID                     k5=37.65  elapsed 00:41  ETA 03:52
  [ 2/18] GFM_SwinB | HelloRS32               k5=75.33  elapsed 00:52  ETA 04:06
  ...
  → rc=0  13 分钟  日志 20261112_090000_r01.log
```

各步的进度粒度：

| 步 | 进度单位 | 行数 |
|---|---|---|
| r01 | 模型 × 数据集 | 18 |
| r02 | 数据集 × 模型（每个 31 对） | 18 |
| r03 | ①共享参数 模型×数据集 ②逐模型 15 对 | 192 + 32 |
| r04 | 指标（R1/R3/H_var） | 3 |
| r05 | 指标（4 项 × 2 范式） | 8 |
| r06 | 阶段式打印 | — |

r03 的「读取 模型 | 数据集 ... dim=1024」是正常读盘提示，**MLRSNet 单文件 448 MB，
每个模型在该数据集上约需 10–15 秒**，看到它停在这一行不必担心。

缺特征文件时会打 `SKIP` 并继续，不会整体中断（本机验证：缺 4 个文件仍完成）。
若要中途估算总时长，看任一行的 `ETA`；它是按已完成项的平均耗时外推的，前期会跳。

---

## 二、逐步命令

### r01　官方 k-NN 重跑（必须做，P0）

```bash
python 02_metric_recompute/r01_official_knn.py
```

3 模型 × 6 数据集，用**官方脚本的实现**跑重抽特征。
起因：`01_extraction_audit` 里的 k-NN 是本地重写的，同一批归档特征上比官方低 0.665 点
（范围 −1.31…+0.08，GFM 上最大 −2.25）。新旧混用会让组间 1 点级排序失真。

产出 `R01_knn_official_repaired.csv`、`R01_knn_delta_official.csv`。

### r02　CKA 更新（P0）

```bash
python 02_metric_recompute/r02_cka_update.py
```

只算涉及三个模型的配对（3 × 32 × 6 ≈ 576 个单元），拼回完整 32×32 矩阵与 9×9 组块。
开头的自校验会复算 DINOv3-B↔L（AID），与归档矩阵偏差应 <0.01；
若超出，用 `--cka-n` 调整子样本量。

产出 `R02_cka_pairs.csv`、`R02_cka_matrix_<DS>.csv`、`R02_cka_group_<DS>.csv`。

### r03　Fréchet 主方案切换（P0，回答第 2 条）

```bash
python 02_metric_recompute/r03_frechet_unified.py
```

**主方案决定**：以「六数据集共享一套标准化变换」的 Fréchet 作为主分析（`frechet_unified`），
逐对标准化降为敏感性（`frechet_pair`）。理由：主文 Sec. III-D 自己承认逐对距离不在共同度量空间。

两套方案由同一组原始矩解析推得，不重复读盘：

```
z = (x - m)/s   ⇒   E[z] = (μ - m)/s ,  Cov(z) = Σ ⊘ (s ⊗ s)
```

阈值沿用主文固定值 `R̄₃ = 0.28`、`d² = 670`，并扫 5×5 = 25 组做稳健性
（`R̄₃ ∈ {0.25,0.28,0.30,0.35,0.40}`、`d² ∈ {400,500,750,1000,1500}`）。

产出 `R03_frechet_pairs.csv`、`R03_frechet_model.csv`、`R03_quadrant_changes.csv`。
**`R03_quadrant_changes.csv` 就是要重画 Fig. 5、重填 `tab:diag_anchors` 的清单。**

### r04　家族 ICC 与 Type-II（P0，回答第 1 条）

```bash
python 02_metric_recompute/r04_icc_typeii.py
```

REML 拟合单随机截距（本机无 statsmodels，一维搜索自实现）：

```
Y_md = β0 + β_paradigm + β_domain + β_dataset + u_f(m) + ε_md
ICC = σ²_u/(σ²_u+σ²)
```

按主文规定剔除单成员家族（GFM、SatMAEPP），n = 180、13 族。

**本机实测（已跑，供你核对）：**

| 指标 | ICC 无条件 | ICC 条件 | σ²_u | σ² |
|---|---|---|---|---|
| R1 | 0.281 | 0.452 | 0.00073 | 0.00089 |
| R3 | 0.388 | 0.490 | 0.00204 | 0.00212 |
| H_var | 0.920 | 0.639 | 0.03186 | 0.01803 |

⚠ **与主文 5.7 报的 0.82–0.87 对不上**。这正是审稿人的原话——「需要明确主文到底引用哪种 ICC、
哪种模型和哪种估计量」。本脚本把两类定义都输出，请据 S18b 原表确认哪一列才是主文引用值；
确认后把 `R04_icc.csv` 里的对应列填入 S18b 并补 S18c。

Type-II 另有一个强信号：把 family 作为固定因子与时，**paradigm 与 domain 的 partial SS 归零**
（family 嵌套于 paradigm，二者完全共线）。这与 S18b 报的 paradigm 2–23% 不相容，
说明原表的两套规格不是「family + paradigm 同时入模」。这一点必须先厘清，否则
「family 占最大份额」这句话无法判定真伪。

产出 `R04_family_map.csv`（15 族映射，请与 S18b 核对）、`R04_icc.csv`、`R04_typeii.csv`。

### r05　Path-a 改成主文口径（P0，回答第 3 条 S31）

```bash
python 02_metric_recompute/r05_path_a.py
python 02_metric_recompute/r05_path_a.py --include-rmean   # 同时给旧口径对照
```

主文 Sec. IV-E 规定关联分析用 `R1, R3, H_var, d²_Fréchet` 四项、`R_mean` 排除；
但 SM 表 S31a 的四项是 `r1, R3, H_var, R_mean`，并拿 MIM→R_mean（a=−2.144, p=0.066）
当「最接近阈值」的那条。本步按主文口径重算 8 条，CR1 三明治 SE、按家族聚类。
Frëchet 缺列时自动取 `R03_frechet_model.csv` 的 `frechet_unified`。

产出 `R05_path_a.csv`、`R05_path_a_note.txt`。

### r06　拼装三张正文表（P0）

```bash
python 02_metric_recompute/r06_build_tables.py
```

依赖 r01 的输出。给出 9 组新值、32 模型名次、以及 `tab:pca` / `tab:cluster` 的可替换 LaTeX 行。

产出 `R06_model_metrics.csv`、`R06_group_metrics.csv`、`R06_latex_pca.tex`、
`R06_latex_cluster.tex`、`R06_rank_check.csv`。

---

## 三、跑完先看哪几张

| 文件 | 回答哪条评审意见 |
|---|---|
| `R04_icc.csv` | 第 1 条：家族是否主导 |
| `R03_quadrant_changes.csv` | 第 2 条：四象限是否随标准化方案改变 |
| `R05_path_a.csv` | 第 3 条：S31 口径 |
| `R06_group_metrics.csv` | 第 4 条：GFM/MTP 在九组里的位置 |
| `R01_knn_delta_official.csv` | 第 4 条：k-NN 位移的同标尺值 |

## 四、已知的口径风险

1. **r04 的 ICC 与 S18b 不符**（见上）。在确认前，不要用本脚本的数去覆盖 S18b。
2. **Type-II 的 paradigm 份额归零**属共线性所致，不能直接当成「paradigm 无效应」的证据；
   它说明的是「family 入模后 paradigm 无可分离的独立份额」。
3. **r03 的 Fréchet 用全量计算**（与主文一致）。MLRSNet 单文件 109k×1024，
   32 个模型全跑约 1 小时；急用时 `--cap 20000` 抽样，但需在 SM 注明与主分析不一致。
4. **k-NN 的官方实现**依赖仓库根的 `07_Step2_01_K-NN_...py`；该脚本会 import torch。
   若目标机没有 torch，把 r01 留到有 torch 的机器上跑，其余五步可先出。
