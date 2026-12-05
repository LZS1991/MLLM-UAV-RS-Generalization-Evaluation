# 01_extraction_audit：返修补充实验

> 对应稿件：`08_Manuscript_latex_ISPRS/manuscript_ISPRS.tex`
> 目录内共 1 个共享底座 + 5 个按顺序执行的脚本 + 3 个入口文件。
> 2026-11-11 整理：原 15 个脚本中有 7 份重复的 `load_model` 拷贝，
> GFM 的加载缺陷就藏在每一份里。现全部收敛到 `common.py`。

## 想直接照着敲命令？

看 **`COMMANDS.md`** —— 逐步的完整命令行，含 Windows CMD / PowerShell /
Linux bash 三种写法，以及换机器时的五个路径环境变量。

不想逐步敲、想一条命令跑完 A→E：用 `run_all.bat`（Windows）或
`run_all.sh`（Linux），先改文件顶部的路径，再 `run_all.bat --check` 自检。

---

## 一、先看这张表

| 步骤 | 脚本 | 作用 | 需要 GPU | 状态 |
|---|---|---|---|---|
| ① | `A_audit_loaders.py` | 取证：证明归档特征不可用 | 否 | 已完成，留作证据 |
| ② | `B_reextract.py` | 重抽 GFM + 两个 MTP | 是 | **待执行** |
| ③ | `C_check_metrics.py` | 指标体检 + 加载完整性抽检 | 是 | 随②之后 |
| ④ | `D_preproc_sensitivity.py` | 前处理敏感性 | 是 | **需重跑**（旧结果污染） |
| ⑤ | `E_readout_sensitivity.py` | 读出敏感性 | 是 | **需重跑**（旧结果重复且冲突） |
| — | `common.py` | 加载器（已修复）+ 指标 + CSV 读写 | — | 不要单独运行 |

执行顺序就是 A → B → C → D → E。**D 和 E 依赖 B 的正确加载器**，
所以必须先跑完 B。

---

## 二、四个加载缺陷（A 的输出）

归档特征不能复现，原因全部出在「模型 → 权重」这一步。

| # | 模型 | 缺陷 | 严重度 |
|---|---|---|---|
| 1 | GFM_SwinB | ckpt 是 Swin-Base（128 宽 / [2,2,18,2] / 窗口 6 / 输入 192 / 带 `encoder.` 前缀），代码按 Swin-Tiny 构建（96 / [2,2,6,2] / 窗口 7 / 输入 224）。`strict=False` 下**逐值相同 0/190** | P0 |
| 2 | MTP_ViT_B | `RVSA_MTP.__init__` 只做随机初始化 + `self.pretrained = pretrained`，**从不调用自身的 `init_weights()`**，而 ckpt 加载就写在那里面。**逐值相同 8/245**，且每次构造都重新随机 | P0 |
| 3 | MTP_ViT_L | 同上，**逐值相同 20/509** | P0 |
| 4 | MTP 两个 | `drop_path_rate=0.3` 且未 `.eval()`，归档特征是 train 模式单次采样 | P0 |
| 5 | facebook-vit-mae | HF ViTMAE 前向无条件随机遮挡，`eval()` 不关 | P1（未修，用 `--mae-repeats` 降噪） |

第 2、3 条是 2026-11-11 新发现的，比原以为的「train 模式」严重得多：
同一进程重载两次，MTP 特征 `max|Δ|=1.77`；两次独立进程 `max|Δ|=2.03`。
换句话说，**归档的 MTP 特征每次运行都不一样**。

修复后：`245/245`、`500/509`（余 9 项是 `pos_embed` 784→196 与
`rel_pos` 55→27 的显式插值，属预期），两次独立进程 sha1 完全一致。

### 关键教训

**「键名对上了」不等于「权重载入了」。**
`load_state_dict(..., strict=False)` 对「键名齐全但函数从未被调用」
毫无察觉，也不打印 `missing_keys`。今后凡加载权重，必须做**值级**核对：

```python
r = common.verify_weights(loaded, ckpt_path, data_key="state_dict")
assert r["ratio"] > 0.95, r          # ratio = 逐值相同 / 可比值
```

`C_check_metrics.py --determinism` 里的「重载对比」就是这条教训的自动化版本：
重新加载模型再抽一次特征，`max|Δ|>1e-6` 即判定加载有问题。

---

## 三、执行

### 环境

```bash
# 必须用带 torch 的解释器；WorkBuddy 默认 python 没有 torch
E:/96-AnacondaREPO/envs/Torch_2_5_1_CU124_CP312/python.exe
```

`utils/config.py` 的 Windows 分支已从 `E:` 改到 `G:`（备份
`utils/config.py.bak_20261110_egdrive`）。换机器时先改那 5 行，
再用 `common.preflight()` 体检 —— 上一轮就是因为路径不存在，
六个数据集被静默 skip、一帧特征都没写出去。

### ① 取证（秒级）

```bash
python 01_extraction_audit/A_audit_loaders.py
```

必看两行：`真正赋值 0`、`补调 init_weights() 后：逐值相同 245/245`。

### ② 重抽

```bash
# 小样试跑（先确认数值）
python 01_extraction_audit/B_reextract.py \
    --models GFM_SwinB --datasets UCMerced_LandUse

# 全量（3 模型 × 6 数据集 = 526,689 次前向，几小时）
python 01_extraction_audit/B_reextract.py --resume
```

特征写到 `..._repaired/`，**不动归档**。
`--resume` 跳过目标目录里已存在且行数正确的特征，中途断了重跑同一条命令即可。
建议按数据集分批跑，先小后大：UCMerced → AID → Million_AID → HelloRS32 →
NWPU-RESISC45 → MLRSNetDataset（最后一个 10.9 万张，占全量一半以上）。

### ③ 体检

```bash
python 01_extraction_audit/C_check_metrics.py --determinism
```

回传 `revision_out/C_metrics_delta.csv` 与 `C_determinism.csv` 即可，
**不要传特征文件**（几十 GB）。

### ④⑤ 敏感性实验

```bash
python 01_extraction_audit/D_preproc_sensitivity.py --dry-load   # 先验加载
python 01_extraction_audit/D_preproc_sensitivity.py --datasets AID HelloRS32

python 01_extraction_audit/E_readout_sensitivity.py --dry-load
python 01_extraction_audit/E_readout_sensitivity.py --datasets AID HelloRS32
```

两者都有 `--selftest`，用归档特征核对 R1/R3 是否与主稿逐位一致（10 秒，无需 GPU）。

### 覆盖归档（等 ③ 数值确认后）

```bash
python 01_extraction_audit/B_reextract.py --overwrite
```

旧文件自动备份为 `*.bak_trainmode`。

---

## 四、已实测的位移（UCMerced_LandUse，2100 图）

| 模型 | R3 | H_var | k-NN |
|---|---|---|---|
| GFM 归档 → 修复 | 0.576 → **0.790** | 3.002 → **1.699** | 28.0 → **55.5** |
| MTP-B 归档 → 修复 | 0.609 → **0.292** | 2.843 → **4.162** | 35.7 → **95.5** |
| MTP-L 归档 → 修复 | 0.567 → **0.316** | 3.176 → **4.019** | 37.0 → **91.2** |

GFM 的 k-NN 涨了 27 个点，MTP 涨了 55–60 个点。
论文里「GFM 与 MTP 属于 k-NN 最低的三组之一」这句基本确定不成立，
反而是最高的两组。表 5 / 6 / 10、Fréchet、CKA 全部要重算。

---

## 五、旧脚本 → 新脚本映射

| 旧名 | 去向 | 原因 |
|---|---|---|
| `H_fix_loaders.py` | → `A_audit_loaders.py` | 改为值级核对，扩到 4 个模型 |
| `REEXTRACT_ALL_repaired.py` | → `B_reextract.py` | 加载器收进 common，补 MTP 的 `init_weights()` |
| `REEXTRACT_full.py` | → `B` + `C_check_metrics.py` | 重抽与体检拆开 |
| `A_preproc_sensitivity.py` | → `D_preproc_sensitivity.py` | 用自己的坏加载器，GFM 行是随机网络 |
| `C_readout_sensitivity.py` | → `E_readout_sensitivity.py` | 同上；且 CSV 有 26 行重复、6 键冲突 |
| `D_determinism_check.py` | 并入 `C --determinism` | 只测同进程两次前向，抓不到「权重没载入」 |
| `F_mode_check.py` | 并入 `A` | 功能被 A2 完全覆盖 |
| `G0_eval_metric_probe.py` | 并入 `C` | 功能被 C 的位移表覆盖 |
| `G2_reproducibility_check.py` | 教训并入 `common` + `C` | 图序教训进了 `list_images`，来源判定有误导 |
| `G_reextract_safe.py` | 删除 | 复用坏加载器，且 config 盘符错导致全部静默 skip |
| `G1_archived_vs_eval.py` | 删除 | 依赖从未生成的 `_eval` 目录 |
| `B_grouped_split.py` | 删除 | 任务已关闭：六个数据集无可用分组键，结论已入稿 |
| `_fix_config_e_to_g.py` | 删除 | 一次性，已执行并备份 |
| `REEXTRACT_RUNBOOK.md` | 合并进本文件 | — |

旧版完整打包在
`E:/08-PythonProject/20251114_MLLM_UAV_RS_Generalization_Evaluation/_backup_01_extraction_audit_before_cleanup_20261111.zip`。

---

## 六、需要作者定夺的两件事

### 1. GFM 的 768 维怎么来

归档 GFM 是 768 维，但正确的 Swin-Base 单层输出是 128 / 256 / 512 / 1024，
**没有一层是 768**（768 = 6 × 128，像是四层 128 拼出来的）。

现方案：取 stage0（48×48 token，128 维）均值，经 `common.GFMTokenHead`
做 **固定种子的正交** 128→768 投影。正交变换不改变余弦相似度、k-NN 与
PCA 谱，也不引入可训练参数，只做维度对齐。

备选：改成 1024 维（Swin-B stage3）。会破坏与其余 768 维模型的跨表可比性。

### 2. GFM 输入 192 vs 全表 224

官方 config 是 `IMG_SIZE 192 / WINDOW_SIZE 6`，且 GFM 的 `window_partition`
是 `view` 版（不做 pad），224 的 56×56 网格不被 6 整除会直接崩。
这是官方口径，但论文里要交代一句（D 已把 `in_size` 写进输出列）。

---

## 七、踩过的坑（别重复）

1. **图像枚举不能排序**。主抽取脚本的类内顺序是 `os.listdir` 原始顺序，
   扩展名白名单只有 `(.jpg, .jpeg, .png, .tif)`。写成 `sorted` 会让重抽特征
   与归档行错位，逐图余弦掉到 0.03 的假象。
2. **GFM 的 `BasicLayer.forward` 末尾带 `PatchMerging`**，要 stage0 的 128 维
   必须逐 block 迭代，不能调 `layer(x)`。
3. **CSV 续跑判据不能拿 NaN 当字符串**。旧写法
   `if isinstance(r.get("note",""), str) and not r.get("note")` 读到空 note 是
   NaN（不是 str），条件恒 False，于是每次都全量重算并追加 ——
   `C_readout_sensitivity.csv` 因此 52 行里只有 26 个唯一键、6 个键两个版本冲突。
   现在 `common.read_done` 用 `pd.isna`，`write_csv` 按键去重。
4. **Swin 家族没有 CLS**。旧版会对它算一个假的 `cls`（实为第一个 patch），
   并把 `patch_mean` 算成「丢掉第一个 patch」。现在由
   `Loaded.has_cls / n_prefix` 显式声明，无 CLS 的模型只报 `pooled`。
