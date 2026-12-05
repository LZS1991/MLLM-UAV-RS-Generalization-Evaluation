# RUNBOOK — 执行顺序（2026-11-16 精简版）

删掉表 9 那两行之后，待办从四项塌到**一项**。GPU 工作量归零。

| 代号 | 机器 | 有什么 |
|---|---|---|
| **A** | `D:\01_PythonProject\20251114_MLLM_UAV_RS_Generalization_Evaluation` | 代码、GPU、特征缓存；表格在 `E:\02_PaperData\...\00_Result\tables` |
| **B** | 本机 | 稿件 `F:\...\08_Manuscript_latex_ISPRS` |

---

## A 机 · 一次性（约 5 分钟）

```bat
cd /d E:\08-PythonProject\20251114_MLLM_UAV_RS_Generalization_Evaluation
```

**第 0 步：先把 B 机的 `04_stats_and_tables\` 整个覆盖过来**（`common.py`、`patch_upstream.py`、
`drop_defective_object_rows.py` 都是新的）。

```
1  python 04_stats_and_tables\check_paths.py
2  python 04_stats_and_tables\patch_upstream.py
3  python 04_stats_and_tables\patch_upstream.py --apply
```

第 2 步期望 8 行 `PATCH`；第 3 步期望 3 行 `wrote ... read-back OK`。

---

## A 机 · 唯一必跑的计算（无 GPU，10–30 分钟）

```bat
4  python 10_Combined_Fixes_Frechet_MLRSNet_Retrieval.py --run_mlrsnet
```

**2026-11-16 18:20 更新：这一步已经跑完了（2 h 22 min，32/32），产物在**
`E://02_PaperData//...//00_Result//results//10_Combined_Fixes//mlrsnet_multilabel_results.json`
和 `..._summary.csv`。**不要重跑**。

当时崩溃的是 Part C（`run_retrieval_audit`）：它对 115162 × 268366 的验证/训练特征算稠密
余弦相似度，需要 115 GiB，必然 OOM。Part C 做的 group-split 审计 `s6_grouped_split.py`
已经从目录命名做过一遍，不需要它。现已把 Part C 也改成 opt-in（`--run_retrieval`），
所以上面这条命令以后只跑 Part B。

⚠ 该次运行的日志有一行要处理：
`⚠ Multi-label annotations not found; using single-label as proxy`，且
`has_true_multilabel` 全部为 `False`。也就是 S28 虽然叫「多标签评估」，实际算的是单标签近似。
脚本找的是 `<DATASET_DIR>/MLRSNetDataset/multilabel_annotations.json`——有这个文件才轮得到
真多标签；没有就必须把 S28 的口径改写清楚（见报告 §6.3）。

```
5  拷回 B 机
```

| 从 | 到 |
|---|---|
| `<RESULT_DIR>\results\10_Combined_Fixes\mlrsnet_multilabel_results.json` | `supporting_materials\supplement\S28_MLRSNet\` |
| `...\mlrsnet_multilabel_summary.csv` | 同上 |

---

## B 机 · 收尾（5 分钟）

```bat
6  python E:\08-PythonProject\20251114_MLLM_UAV_RS_Generalization_Evaluation\04_stats_and_tables\s8_audit.py
```

当前基线：**168 个印刷值，0 DIFF，0 STALE**。不是这个数就说明 S28 没拷对或表被改坏。

```bat
7  cd /d F:\03-论文写作\20260501 多模态大模型提取各类图像的能力分析\08_Manuscript_latex_ISPRS
   pdflatex manuscript_ISPRS.tex      ×2
   cd supporting_materials
   pdflatex supplementary.tex         ×2
```

---

## 明确不做的三项

| 项 | 为什么不做 |
|---|---|
| **目标裁剪重抽**（GFM、MTP-B） | 表 9 已删掉这两组，589 万张裁剪图 = 8–12 小时，换不回任何正文主张 |
| **多层重抽**（三模型） | §5.4 的深度结论已收窄到 DINOv3 与 SelectiveMAE，那两条曲线不参与论证 |
| **CKA 全矩阵**（`step3_cka.py`） | 可选。S12 现为「归档 32×32 矩阵 + 3 行替换」，口径已核实一致（s7 用 AID 的 Sentinel2 对验证过 0.0308）。要彻底消除「混合来源」疑虑再跑，约 1 小时 |

---

## 如果将来要恢复那两行

前提是先把加载器改对（`patch_upstream.py` 已做），再：

```bat
python 04_stats_and_tables\reset_cache.py --what det --apply
python 00_Step1_VFM_detection_extraction_features.py
python 04_stats_and_tables\s5_object_retrieval.py --rescore
python 04_stats_and_tables\s6_grouped_split.py
```

并把 `drop_defective_object_rows.py` 的改动反向撤掉（`s8_audit.py` 里的 `TAB9` 也要补回两行）。
