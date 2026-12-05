# RESTORE — 稿件被回滚时的一键复原

2026-11-16 发现：`08_Manuscript_latex_ISPRS` 在夜间被整体回滚到 R20 状态（`manuscript_ISPRS.tex` 回到
`08e6794aa32b`，PDF 回到 11-15 10:54），当晚写入的正文修订、新表 CSV 与编译结果全部丢失。
E 盘的代码包与产物未受影响。

## 复原步骤

```
cd /d E:\08-PythonProject\20251114_MLLM_UAV_RS_Generalization_Evaluation\reproduce\04_stats_and_tables

python rev21_main.py --dry     # 先看：报告每个锚点找到没有，不写盘
python rev21_main.py           # 应用主稿 33 项修订

python rev21_sm.py --dry
python rev21_sm.py             # 应用补充材料 24 项修订

python s9_apply_tables.py --apply   # 重建并覆盖 S13.1 / S13.2（写后 sha1 回读）
python s8_audit.py                  # 验收：必须 0 DIFF
```

补丁脚本是幂等的：已应用过的项打印 `ALREADY`，锚点找不到打印 `MISS` 并且**一个字都不写**。
所以重复运行安全，也可在任意时刻用来确认「修订还在不在」。

## 还需手工补的两处

`rev21_sm.py` 只覆盖 24 项，下列内容在复原脚本之外单独做过，回滚后需要重做：

1. `S18b` 的 Type-II 份额表（三套规格 A1/A2/B）—— `replace_s18b_shares.py`
2. SM 数据清单里 S18b / S20 / S13.5 三组行 —— `replace_manifest.py`
3. 十一张新表 CSV 拷入 `supporting_materials/tables/` —— `copy_new_tables.py`
4. **S10b 小节（Fréchet 三标准化方案稳健性）+ 主稿 §3.2 的稳健性段** —— `add_s10b.py`
5. 两遍 `pdflatex` 编译主稿与 SM

## 判定「是否被回滚」的指纹

| 文件 | 字节 | sha1(12) |
|---|---|---|
| `manuscript_ISPRS.tex` | 162,119 | `5232ee3a5b67` |
| `supporting_materials/supplementary.tex` | 173,776 | `f016a563359a` |
| `manuscript_ISPRS.pdf` | 19,311,379 | `3e76dcb7e39a`（62 页） |
| `supporting_materials/supplementary.pdf` | 590,004 | `07a49355b41c`（49 页） |

回滚后的旧指纹是 `08e6794aa32b` / `c914704a7a5f`（R20 状态）。看到这两个值就说明需要跑一遍上面的复原步骤。
