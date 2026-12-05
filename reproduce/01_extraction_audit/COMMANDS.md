# A–E 逐步命令

> 路径在 `utils/config.py` 里按 `os.name` 配置：Windows 当前指向 `E:/02_PaperData/…` 与
> `E:/98_MLLMModels/…`（`G:/` 的旧值以注释保留），Linux 指向 `/home/lzs2851/…`。
> 换机器时改这两行即可，不需要设环境变量；本目录下的命令全部在 `reproduce/` 这一层执行
> （脚本用 `REPO` 指向该层，用 `PROJECT_ROOT` 指向仓库根）。
>
> 唯一要确认的是解释器：必须是装了 torch 的那个。若 `python` 默认不带 torch，
> 把命令里的 `python` 换成实际解释器全路径即可。

---

## A　加载缺陷取证（约 1–2 分钟，不需要 GPU）

```bash
python 01_extraction_audit/A_audit_loaders.py
```

只打印审计结论，不抽特征。会加载 GFM 与两个 MTP 的权重做值级核对。

期望输出的关键两行：

```
[现有构建] Swin-Tiny ... 本地参数 190  键名命中 188  形状不符 188  **真正赋值 0**
last_vit_b_...pth  修复前：逐值相同 8/245（3.3%）
                   补调 init_weights() 后：逐值相同 245/245（100.0%）
```

只跑 GFM 那一段（省去加载两个 MTP 大权重）：

```bash
python 01_extraction_audit/A_audit_loaders.py --quick
```

---

## B　重抽特征（最耗时，全量约 2 小时）

18 个组合 = 3 模型 × 6 数据集，共 526,689 次前向。特征写到
`..._repaired/`，**不动归档**。

### 全量一次跑完

```bash
python 01_extraction_audit/B_reextract.py --models GFM_SwinB MTP_ViT_B_RVSA MTP_ViT_L_RVSA --datasets AID HelloRS32 UCMerced_LandUse Million_AID MLRSNetDataset NWPU-RESISC45 --resume
```

### 按数据集分批（推荐，中断后只需重跑出问题的那一条）

```bash
python 01_extraction_audit/B_reextract.py --models GFM_SwinB MTP_ViT_B_RVSA MTP_ViT_L_RVSA --datasets UCMerced_LandUse --resume
python 01_extraction_audit/B_reextract.py --models GFM_SwinB MTP_ViT_B_RVSA MTP_ViT_L_RVSA --datasets AID --resume
python 01_extraction_audit/B_reextract.py --models GFM_SwinB MTP_ViT_B_RVSA MTP_ViT_L_RVSA --datasets Million_AID --resume
python 01_extraction_audit/B_reextract.py --models GFM_SwinB MTP_ViT_B_RVSA MTP_ViT_L_RVSA --datasets HelloRS32 --resume
python 01_extraction_audit/B_reextract.py --models GFM_SwinB MTP_ViT_B_RVSA MTP_ViT_L_RVSA --datasets NWPU-RESISC45 --resume
python 01_extraction_audit/B_reextract.py --models GFM_SwinB MTP_ViT_B_RVSA MTP_ViT_L_RVSA --datasets MLRSNetDataset --resume
```

`--resume` 会跳过目标目录里已存在且行数正确的文件，所以顺序可以随意，
重复执行也不会重算。

各数据集规模与单模型耗时（实测 GFM 247 / MTP-B 112 / MTP-L 51 张每秒）：

| 数据集 | 张数 | 三类合计约 |
|---|---|---|
| UCMerced_LandUse | 2,100 | 1 分钟 |
| AID | 10,000 | 4 分钟 |
| Million_AID | 10,000 | 4 分钟 |
| HelloRS32 | 12,802 | 5 分钟 |
| NWPU-RESISC45 | 31,500 | 13 分钟 |
| MLRSNetDataset | 109,161 | 45 分钟 |

产出：`revision_out/B_reextract.csv`（每个组合的形状与 sha1）。

---

## C　指标体检（约 30 分钟）

把新特征算成论文口径（R1 / R3 / H_var / k-NN），并跟归档旧值并排。
`--determinism` 额外做「重新加载模型再抽一次」的对比 —— 这是唯一能发现
「权重没真正载入」的检查，建议保留。

```bash
python 01_extraction_audit/C_check_metrics.py --models GFM_SwinB MTP_ViT_B_RVSA MTP_ViT_L_RVSA --datasets AID HelloRS32 UCMerced_LandUse Million_AID MLRSNetDataset NWPU-RESISC45 --determinism
```

产出四张表：

| 文件 | 内容 |
|---|---|
| `revision_out/C_metrics_delta.csv` | 18 行，旧值 / 新值 / 位移 |
| `revision_out/C_metrics_new.csv` | 新特征全部指标 |
| `revision_out/C_metrics_archive.csv` | 归档旧特征，作对照 |
| `revision_out/C_determinism.csv` | 前向与重载两项，必须全 `OK` |

只看某个数据集（秒级，只想快速核数时用）：

```bash
python 01_extraction_audit/C_check_metrics.py --models GFM_SwinB MTP_ViT_B_RVSA MTP_ViT_L_RVSA --datasets UCMerced_LandUse
```

---

## D　前处理敏感性（约 1 小时）

5 模型 × 2 数据集 × 4 变体（`ours` / `bicubic` / `unit` / `official`）。

```bash
python 01_extraction_audit/D_preproc_sensitivity.py --models DINOv3-ViT-Large-lvd1689m GFM_SwinB MTP_ViT_B_RVSA facebook-convnext-large RSP-RN-50 --datasets AID HelloRS32 --out revision_out/D_preproc_sensitivity.csv
```

跑前建议先做两步自检（都不需要 GPU，各 10 秒）：

```bash
python 01_extraction_audit/D_preproc_sensitivity.py --selftest
python 01_extraction_audit/D_preproc_sensitivity.py --dry-load
```

`--selftest` 用归档特征复算 R1/R3，两项都要 `PASS`；
`--dry-load` 五个模型都要 `OK`、失败数 0。

---

## E　读出敏感性（约 40 分钟）

三种读出（`cls` / `patch_mean` / `all_mean`）从同一次前向取出，比 D 便宜。

```bash
python 01_extraction_audit/E_readout_sensitivity.py --models DINOv3-ViT-Large-lvd1689m DINOv3-ViT-Base-lvd1689m MTP_ViT_B_RVSA microsoft-beit-base facebook-convnext-large --datasets AID HelloRS32 --out revision_out/E_readout_sensitivity.csv
```

同样先自检：

```bash
python 01_extraction_audit/E_readout_sensitivity.py --selftest
python 01_extraction_audit/E_readout_sensitivity.py --dry-load
```

---

## 汇总

| 步 | 耗时 | 需要 GPU | 产出 |
|---|---|---|---|
| A | 1–2 分钟 | 否 | 屏幕输出（留证） |
| B | 约 2 小时 | 是 | `_repaired/*.npy`、`B_reextract.csv` |
| C | 约 30 分钟 | 是（仅 `--determinism` 部分） | `C_metrics_*.csv`、`C_determinism.csv` |
| D | 约 1 小时 | 是 | `D_preproc_sensitivity.csv` |
| E | 约 40 分钟 | 是 | `E_readout_sensitivity.csv` |

**串行跑，不要并行**：D 和 E 都要抽特征，并行只会争显存。

### 覆盖归档（不可逆，等 C 的数值确认后再做）

```bash
python 01_extraction_audit/B_reextract.py --models GFM_SwinB MTP_ViT_B_RVSA MTP_ViT_L_RVSA --datasets AID HelloRS32 UCMerced_LandUse Million_AID MLRSNetDataset NWPU-RESISC45 --overwrite --resume
```

旧文件会自动备份为 `*.bak_trainmode`，可回滚。

### 需要回传的文件

只要 CSV，**不要传特征文件**（约 1.5 GB）：

- `revision_out/B_reextract.csv`
- `revision_out/C_metrics_delta.csv`
- `revision_out/C_determinism.csv`
- `revision_out/D_preproc_sensitivity.csv`
- `revision_out/E_readout_sensitivity.csv`

---

## 常见问题

**`ModuleNotFoundError: No module named 'torch'`**
`python` 不是装了 torch 的那个。换解释器，例如
`/home/xxx/anaconda3/envs/torch/bin/python 01_extraction_audit/B_reextract.py ...`。

**`No module named 'util'`**
脚本已在开头把 `libraries/SelectiveMAE` 与 `models` 加入 `sys.path`。
若仍报，说明当前工作目录不是项目根，`cd` 到含 `01_extraction_audit/` 的那一层再跑。

**`[FATAL] 以下路径不存在`**
`utils/config.py` 的路径与本机不符。三个可能：盘符不同（Windows 已配 `G:/`）、
用户名不同（Linux 已配 `/home/lzs2851`）、或数据实际放在别处。
按报错里列出的那一项去 `utils/config.py` 改对应一行即可。

**B 跑到一半断了**
重跑同一条命令，`--resume` 会跳过已完成且行数正确的文件。

**C 报 `SUSPECT`**
某模型重新加载后特征变了，即权重没真正载入或前向带随机性。
先跑 A 看值级核对，`逐值相同` 比例低于 95% 的就是问题模型。

**`Position interpolate from 28x28 to 14x14`**
正常输出。MTP-L 的 ckpt 在 28×28 网格上训练，这里按 224 输入插值到 14×14，
脚本已处理，不是错误。

**`B_reextract.csv` 里的 sha1 和另一台机器对不上**
正常。不同 GPU 的卷积/矩阵乘会选不同 kernel，浮点末位不同，而 sha1 是按字节算的，
末位一变就全变。**跨机器比较要看指标，不要看 sha1**：
同一条特征在两台机器上 R3 / H_var / k-NN 会一致到小数点后 3–4 位，sha1 则必然不同。
判断「是不是同一批特征」只用同机重跑的 sha1（同机应当完全一致）。

**D / E 报 `object has no attribute 'forward_features'`**
ConvNeXt 走的是 HF 的 `output_hidden_states`，没有 `forward_features`。
`common.py` 的 `tokens()` 已把 `"convnext"` 与 `"transformers"` 合并到同一分支
（2026-11-11 修正）。若仍报，说明 `common.py` 是旧版，拷新版覆盖即可。
