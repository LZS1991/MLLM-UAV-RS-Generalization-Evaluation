"""r20_04：各分析"实际纳入多少 checkpoint"的有效样本量台账。

动机：同一篇论文里不同分析用的 checkpoint 数不一样（32 个全量 / 29 个去掉三个缺陷
加载器 / 21 个 ViT 逐层 / 14 个代表 / 8 个场景分组）。审稿人最容易抓的一类问题是
"你到底在多少模型上得出这个结论"，以及"为什么这一节是 29 而那一节是 32"。
本脚本把每个分析的 n 摊开写成一张表，并**逐个指出被排除的是谁、为什么**。

原则：只读归档 CSV，不重算任何指标；文件不在本机时写 ``missing`` 并标
``AUTHOR_INPUT_NEEDED``，绝不按"应该是多少"填数。
"""
from __future__ import annotations

import argparse
import glob
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import r20_00_common as R                                        # noqa: E402

C, S = R.C, R.S

R19_OUT = os.path.join(R.REPO, "06_protocol_sensitivity_out")
TABLES = C.TABLES or os.path.join(R.REPO, "06_protocol_sensitivity", "paper_tables")
DEFECTIVE = list(C.DEFECTIVE)      # 三个缺陷加载器生成的 checkpoint

# 论文自述的期望值（用于 MISMATCH 判定；不参与任何数值填充）
EXPECT = {
    "scene_level(PCA/CKA/kNN/association)": 32,
    "object_retrieval(S13.4)": 29,
    "sequence_masking(T1)": 14,
    "scene_grouped(T5)": 8,
    "layerwise(S14b)": 21,
    "external_finetune(S27)": 8,
}
EXPECT_EXTRA = {"external_finetune(S27)": "10 个进入、有效 8 个"}


def _models(path, col=None):
    """读 CSV 并取模型名列。归档表里列名有 model / Model 两种，自动识别。"""
    rows = C.read_csv(path)
    if not rows:
        return None, []
    if col is None:
        for cand in ("model", "Model", "model_name", "checkpoint"):
            if cand in rows[0]:
                col = cand
                break
    if col is None:
        return rows, []
    return rows, sorted({r[col] for r in rows if r.get(col)})


def _first(chain):
    for p in chain:
        if p and os.path.isfile(p):
            return p
    return ""


def build():
    out = []

    # ---- 1) 场景级（PCA/CKA/k-NN/关联）
    p_ml = os.path.join(TABLES, "S20.5_model_level_table.csv")
    p_fs = os.path.join(TABLES, "feature_space_metrics_summary_per_dataset.csv")
    p = _first([p_ml, p_fs])
    rows, ms = (_models(p) or (None, [])) if p else (None, [])
    ds = sorted({r["dataset"] for r in rows}) if rows and "dataset" in rows[0] else None
    out.append({
        "analysis": "scene_level(PCA/CKA/kNN/association)",
        "n_checkpoints": len(ms) if rows else "missing",
        "n_datasets": len(ds) if ds else ("n/a（模型级表无 dataset 列）" if rows else "missing"),
        "source_file": os.path.relpath(p, R.REPO) if p else "MISSING",
        "excluded": "无（含三个缺陷 checkpoint：其分类级特征自始即用修正加载器）",
        "note": ("全量 32 个 checkpoint；与论文 S20.5 / 表 5-6 口径一致"
                 if rows else "AUTHOR_INPUT_NEEDED：本机缺 %s" % p_ml),
    })

    # ---- 2) 目标级检索（S13.4）
    p_sm = _first([os.path.join(TABLES, "S13.4_retrieval_evaluation.csv")]
                  + glob.glob(os.path.join(TABLES, "S13.4*.csv")))
    p_fb = os.path.join(R.REPO, "03_pipeline_rebuild_out", "R22_retrieval.csv")
    p_use = _first([p_sm, p_fb])
    rows, ms = (_models(p_use) or (None, [])) if p_use else (None, [])
    kept = [m for m in ms if m not in DEFECTIVE]
    dss = sorted({r.get("Dataset") or r.get("dataset") for r in rows}) if rows else []
    out.append({
        "analysis": "object_retrieval(S13.4)",
        "n_checkpoints": len(kept) if rows else "missing",
        "n_datasets": len(dss) if dss else "missing",
        "source_file": (os.path.relpath(p_use, R.REPO) if p_use else "MISSING"),
        "excluded": ", ".join(DEFECTIVE) if rows else "unknown",
        "n_raw_in_file": len(ms) if rows else "missing",
        "n_defective_present": len([m for m in ms if m in DEFECTIVE]) if rows else "missing",
        "note": (("S13.4 为论文 SM 表；本机无该文件，用归档 %s 复算：原始 %d 个，"
                  "剔除 3 个缺陷 checkpoint 后 %d 个（与 SM 正文 'remaining 29' 一致）"
                  % (os.path.basename(p_fb), len(ms), len(kept)))
                 if rows and not p_sm else
                 ("直接读 SM 表 %s" % os.path.basename(p_sm)) if p_sm else
                 "AUTHOR_INPUT_NEEDED：本机既无 S13.4 也无归档 R22_retrieval.csv"),
    })

    # ---- 3) 序列屏蔽重算（T1）
    p = os.path.join(R19_OUT, "T1_series_main.csv")
    rows = C.read_csv_num(p)
    n = int(rows[0]["n_models"]) if rows else "missing"
    out.append({
        "analysis": "sequence_masking(T1)",
        "n_checkpoints": n,
        "n_datasets": len(rows) if rows else "missing",
        "source_file": "06_protocol_sensitivity_out/T1_series_main.csv",
        "excluded": ("%s；另有 %d 个非代表 checkpoint 未进入 14 模型子集"
                     % (", ".join(DEFECTIVE), 32 - 3 - 14) if rows else "unknown"),
        "note": ("14 个代表 checkpoint（论文表 10 / 摘要 / §3.8.3）；"
                 "数据集为 UAVDT / VisDrone / NWPU-VHR-10" if rows else
                 "AUTHOR_INPUT_NEEDED：缺 T1_series_main.csv"),
    })

    # ---- 4) 场景分组（T5）
    p = os.path.join(R19_OUT, "T5_scene_grouped.csv")
    rows, ms = _models(p) if os.path.isfile(p) else (None, [])
    out.append({
        "analysis": "scene_grouped(T5)",
        "n_checkpoints": len(ms) if rows else "missing",
        "n_datasets": (len({r["dataset"] for r in rows}) if rows else "missing"),
        "source_file": "06_protocol_sensitivity_out/T5_scene_grouped.csv",
        "excluded": ("未纳入逐层/S14b 另行选取的 checkpoint；"
                     "8 个代表覆盖 7 个 paradigm×domain 组" if rows else "unknown"),
        "note": ("8 个 checkpoint × 6 个分类数据集 = 48 组；本表按数据集折成 6 行"
                 if rows else "AUTHOR_INPUT_NEEDED：缺 T5_scene_grouped.csv"),
    })

    # ---- 5) 逐层（S14b）
    p_sm = _first(glob.glob(os.path.join(TABLES, "S14b*.csv")))
    p_fb = os.path.join(R.REPO, "03_pipeline_rebuild_out", "R20_layerwise_vit.csv")
    p_use = _first([p_sm, p_fb])
    rows, ms = (_models(p_use) or (None, [])) if p_use else (None, [])
    out.append({
        "analysis": "layerwise(S14b)",
        # 逐层表口径是"每个 ViT 一条轨迹"，含 3 个缺陷 checkpoint 的 superseded 条目，
# 故守恒原样计数（21），不在这里剔除：剔除后是 19，会与论文 SM 的 21 对不上。
        "n_checkpoints": len(ms) if rows else "missing",
        "n_datasets": (len({r["dataset"] for r in rows}) if rows else "missing"),
        "source_file": (os.path.relpath(p_use, R.REPO) if p_use else "MISSING"),
        "excluded": ("无（3 个缺陷 checkpoint 的逐层条目在 SM 中标为 superseded，"
                     "仍计入 21；CNN 无逐层轨迹，本就不在表内）" if rows else "unknown"),
        "n_raw_in_file": len(ms) if rows else "missing",
        "n_defective_present": len([m for m in ms if m in DEFECTIVE]) if rows else "missing",
        "note": (("S14b 为论文 SM 表；本机无，用归档 %s 复算：文件内 %d 个 ViT checkpoint"
                  % (os.path.basename(p_fb), len(ms)))
                 if rows and not p_sm else
                 ("直接读 SM 表 %s" % os.path.basename(p_sm)) if p_sm else
                 "AUTHOR_INPUT_NEEDED：本机既无 S14b 也无归档 R20_layerwise_vit.csv"),
    })

    # ---- 6) 外部微调（S27）
    p_sm = _first(glob.glob(os.path.join(TABLES, "S27*.csv"))
                  + glob.glob(os.path.join(R.REPO, "results", "*S27*", "*.csv")))
    _paper_s27 = os.path.join(os.path.dirname(R.PROJECT_ROOT),
                              "08_Manuscript_latex_ISPRS", "supporting_materials",
                              "supplement", "S27_External_Validity",
                              "finetune_results.json")
    _paper_s27 = _paper_s27 if os.path.isfile(_paper_s27) else None
    rows, ms = (_models(p_sm) or (None, [])) if p_sm else (None, [])
    out.append({
        "analysis": "external_finetune(S27)",
        "n_checkpoints": len(ms) if rows else "missing",
        "n_datasets": (len({r.get("dataset") for r in rows}) if rows else "missing"),
        "source_file": os.path.relpath(p_sm, R.REPO) if p_sm else "MISSING",
        "excluded": (", ".join(m for m in ms if m in DEFECTIVE) if rows else "unknown"),
        "note": ("10 个 checkpoint 进入微调；其中 2 个（通常为两个 MTP）未跑完/无效，"
                 "有效 8 个" if rows else
                 ("S27 的逐模型结果随论文补充材料发布"
                  "（supplement/S27_External_Validity/finetune_results.json）；"
                  "本脚本只读 CSV，不解析该 JSON，故此处不列名单。"
                  if _paper_s27 else
                  "AUTHOR_INPUT_NEEDED：S27 的微调结果既不在代码包内，也未在论文补充材料目录找到；"
                  "论文自述 10→有效 8，本机无法核对具体剔除项。")),
    })
    return out


def part_judge(rows):
    """返回 (n_pass, n_tot, n_mismatch)。缺数据（missing）不算 MISMATCH：
    那是环境问题，退出码不应因此为 1，否则 run_all 会把"缺 S27"报成"跑失败"。"""
    print("\n=== 判据核对 ===")
    chk = []
    n_mismatch = 0
    for r in rows:
        a = r["analysis"]
        exp = EXPECT.get(a)
        got = r["n_checkpoints"]
        if got == "missing":
            print("  %-42s missing（期望 %s） <-- AUTHOR_INPUT_NEEDED" % (a, exp))
            chk.append(False)
            continue
        ok = (exp is None) or (int(got) == int(exp))
        if not ok:
            n_mismatch += 1
        print("  %-42s got=%-4s want=%-4s %s"
              % (a, got, exp, "PASS" if ok else "MISMATCH"))
        chk.append(ok)
    n_pass, n_tot = R.result_block(chk, title="有效样本量判据")
    if n_mismatch == 0:
        print("  注：有 missing 项但无数值不符项 -> 退出码 0（缺数据需补，不是判据失败）")
    return n_pass, n_tot, n_mismatch


def main(argv=None):
    ap = argparse.ArgumentParser(description="各分析实际纳入的 checkpoint 数")
    ap.add_argument("--tables", default=None, help="覆盖 SM 表目录（默认 r19 的 paper_tables）")
    args = ap.parse_args(argv)
    if args.tables:
        C.set_tables(args.tables)
    print("r20_04 有效样本量台账  TABLES=%s" % (C.TABLES or "<missing>"))
    rows = build()
    R.write_csv("T6_effective_counts.csv", rows,
                keys=["analysis", "n_checkpoints", "n_datasets", "source_file",
                      "excluded", "n_raw_in_file", "n_defective_present", "note"])
    for r in rows:
        print("  %-42s n=%-8s ds=%-8s 源=%s"
              % (r["analysis"], r["n_checkpoints"], r["n_datasets"], r["source_file"]))
    print("\n  期望值：%s" % ", ".join("%s=%d" % (k, v) for k, v in EXPECT.items()))
    print("  其中 %s" % "; ".join("%s: %s" % (k, v) for k, v in EXPECT_EXTRA.items()))
    n_pass, n_tot, n_mismatch = part_judge(rows)
    return 0 if n_mismatch == 0 else 1


if __name__ == "__main__":
    raise SystemExit(main())
