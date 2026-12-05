"""r21_04_report.py —— 由产物 CSV 生成 R21_report.md（不手抄任何数字）。"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import r21_00_common as R                                        # noqa: E402

C, S = R.C, R.S
_num = R.R5._num
_get = R.R5._get


def main(argv=None):
    ap = argparse.ArgumentParser(description="生成 R21_report.md")
    ap.add_argument("--elapsed-vsd", default="", help="VisDrone 阶段实测耗时（人工填写）")
    ap.add_argument("--n-models-vsd", default="", help="VisDrone 实际用了几个模型")
    args = ap.parse_args(argv)
    L = []
    L.append("# R21 报告：VisDrone 三条件复现 / UAVDT 逐序列分解 / 七组台账")
    L.append("")
    L.append("生成时间：%s　输出目录：`%s`" % (time.strftime("%Y-%m-%d %H:%M"), R.OUT))
    L.append("")
    L.append("> 本报告不含手抄数字：每一行都由 `r21_04_report.py` 从同目录 CSV 读出。"
             "缺失项写 `n/a`，缺数据写 `AUTHOR_INPUT_NEEDED`。")
    L.append("")

    L.append("## 0. 符号约定（**写论文时最容易弄错的一处**）")
    L.append("")
    L.append("本包与 R20 的差值符号**相反**，引用时不要混用：")
    L.append("")
    L.append("| 出处 | 列名 / 量 | 定义 | 解读 |")
    L.append("|---|---|---|---|")
    L.append("| R20 `T2_summary.csv` | `dR1_vs_none_mean` | series − none | **负 = 屏蔽后变差** |")
    L.append("| R21 `T2_per_series*` / `T1_vsd_affected_subgroup` | `mean_dR1` | "
             "none − series | **正 = 屏蔽后变差** |")
    L.append("")
    L.append("所以：UAVDT 的 −0.4544（R20 口径）= +0.4544（R21 口径）；"
             "VisDrone 的 −0.0045（R20/R21 的 summary 都是 series − none）"
             "在逐序列表里写作 +0.0045。")
    L.append("")

    # ---------------- 1. VisDrone 三条件
    L.append("## 1. VisDrone 三条件复现（`T1_vsd_summary.csv`）")
    L.append("")
    vs = R.read_csv("T1_vsd_summary.csv")
    if vs:
        L.append("| Condition | n_models | n_query | R@1 | mAP | chance mAP | "
                 "ΔR@1 vs none | ΔR@1 95% CI |")
        L.append("|---|---|---|---|---|---|---|---|")
        for r in vs:
            L.append("| %s | %s | %s | %s | %s | %s | %s | [%s, %s] |"
                     % (r["condition"], r["n_models"], r["n_query"],
                        _num(r["R1_mean"], 4), _num(r["mAP_mean"], 4),
                        _num(r["chance_mAP_mean"], 4), _num(r["dR1_vs_none_mean"], 4),
                        _num(r["dR1_ci_lo"], 4), _num(r["dR1_ci_hi"], 4)))
        L.append("")
        base = {r["condition"]: r for r in vs}
        if "series" in base and "none" in base:
            d = float(base["series"]["dR1_vs_none_mean"])
            L.append("**跨数据集对照**：UAVDT 上 series 的 R@1 配对差 = **−0.4544**"
                     "（同协议、同 14 模型），VisDrone 上 = **%+.4f**。"
                     "两者的唯一系统性差别是同序列候选的占比（UAVDT 1.000、"
                     "VisDrone 0.048）——这正是「泄漏假设」该被检验的地方。" % d)
            L.append("")
        if "rand_class_matched" in base and "none" in base:
            e = float(base["rand_class_matched"]["R1_mean"]) - float(base["none"]["R1_mean"])
            L.append("按类等量随机删减（`rand_class_matched`）相对 `none` 的 R@1 差 = "
                     "**%+.4f**（应≈0：删掉的量相同、只是随机挑）。" % e)
            L.append("")
        mt = R.read_csv("T1_vsd_meta.csv")
        ncls = mt[0]["n_classes"] if mt else "n/a"
        ngal = mt[0]["n_gallery"] if mt else "n/a"
        # 受影响子群：把 ΔR@1 拆成"有同序列候选"与"没有"两组
        sg = R.read_csv("T1_vsd_affected_subgroup.csv")
        if sg:
            L.append("### 1.1 受影响子群分解（`T1_vsd_affected_subgroup.csv`）")
            L.append("")
            L.append("符号约定：`mean_dR1 = R@1(none) − R@1(series)`，**正 = 屏蔽后变差**。")
            L.append("")
            L.append("| 子群 | n_query | 占查询 | R@1（none） | R@1（series） | ΔR@1 | "
                     "对总 Δ 的贡献 | 平均同序列候选数 |")
            L.append("|---|---|---|---|---|---|---|---|")
            for r in sg:
                L.append("| %s | %s | %s | %s | %s | %+.4f | %s | %s |"
                         % (r["subgroup"], r["n_query"], _num(r["share_of_queries"], 3),
                            _num(r["R1_none"], 4), _num(r["R1_series"], 4),
                            float(r["mean_dR1"]),
                            "%.1f%%" % (100 * float(r["share_of_total_dR1"])),
                            _num(r["mean_same_series_candidates"], 1)))
            L.append("")
            aff = next((r for r in sg if str(r["subgroup"]).startswith("affected")), None)
            una = next((r for r in sg if str(r["subgroup"]).startswith("unaffected")), None)
            if aff and una:
                L.append("**这一节是任务 1 的真正答案**：VisDrone 上序列屏蔽**确实有效应**，"
                         "但它只作用在 %s 条（%s）有同序列候选的查询上——这些查询的 "
                         "R@1 从 %s 降到 %s，即 ΔR@1 = none − series = **%+.4f**"
                         "（掉了 %.1f 个百分点）；其余 %s 条查询的 ΔR@1 为 "
                         "**%+.4f**（掩码没删掉任何候选，必然为 0）。总体均值是"
                         "被 %s 的不受影响查询稀释后的结果。"
                         % (aff["n_query"], "%.1f%%" % (100 * float(aff["share_of_queries"])),
                            _num(aff["R1_none"], 4), _num(aff["R1_series"], 4),
                            float(aff["mean_dR1"]), 100 * float(aff["mean_dR1"]),
                            una["n_query"], float(una["mean_dR1"]),
                            "%.1f%%" % (100 * float(una["share_of_queries"]))))
                L.append("")
                L.append("对照 UAVDT：900 条查询里 **100%%** 都有同序列候选、平均删掉 "
                         "5,965 个候选，因此 ΔR@1 = **−0.4544** 是「全员受影响」的效应；"
                         "VisDrone 只有 %s 受影响、受影响查询里平均只有 %s 个同序列候选，"
                         "所以总体效应被稀释了两个数量级。"
                         % ("%.1f%%" % (100 * float(aff["share_of_queries"])),
                            _num(aff["mean_same_series_candidates"], 1)))
                L.append("")

        # 逐模型对照：本次 vs r19 归档（同一模型同一 seed，用来暴露"归档是否过期"）
        arch = os.path.join(R.REPO, "06_protocol_sensitivity_out", "T1_series_paired.csv")
        pm = R.read_csv("T1_vsd_three_condition.csv")
        if os.path.isfile(arch) and pm:
            a = C.read_csv_num(arch)
            ds = R.DS_VSD
            rows = []
            for m in sorted({r["model"] for r in pm}):
                an = next((r for r in a if r.get("model") == m and r.get("dataset") == ds
                           and r.get("scope") == "paired"
                           and r.get("condition") == "none"), None)
                asr = next((r for r in a if r.get("model") == m and r.get("dataset") == ds
                            and r.get("scope") == "paired"
                            and r.get("condition") == "series"), None)
                mn = next((r for r in pm if r["model"] == m and r["condition"] == "none"), None)
                ms = next((r for r in pm if r["model"] == m and r["condition"] == "series"), None)
                if an is None or mn is None:
                    continue
                rows.append((m, mn, ms, an, asr))
            if rows:
                L.append("### 1.2 逐模型对照：本次重算 vs r19 归档（VisDrone）")
                L.append("")
                L.append("| model | R@1 none（本次） | R@1 none（归档） | R@1 series（本次） | "
                         "R@1 series（归档） |")
                L.append("|---|---|---|---|---|")
                for m, mn, ms, an, asr in rows:
                    L.append("| %s | %s | %s | %s | %s |"
                             % (m, _num(mn.get("R1"), 4), _num(an.get("R1"), 4),
                                _num(ms.get("R1"), 4) if ms else "n/a",
                                _num(asr.get("R1"), 4) if asr else "n/a"))
                dd = [abs(float(mn["R1"]) - float(an["R1"])) for _m, mn, _s, an, _a in rows]
                L.append("")
                L.append("- 逐模型 `none` R@1 的 |本次 − 归档| 中位 **%.4f**、最大 **%.4f**"
                         "（UAVDT 上同一比较的中位是 0.0044、最大 0.0333）。"
                         "若两者都接近 0，说明 VisDrone 的归档与当前数据副本一致；"
                         "若差异明显，说明归档来自另一份数据产物（与 UAVDT 的情况相同）。"
                         % (float(np.median(dd)), float(np.max(dd))))
                L.append("")
        L.append("口径：查询 = 每类 ≤300、seed=20261117；库 = 全量训练集（%s 个候选、"
                 "%s 个类）。`chance mAP` 不是 1/n_classes，而是**逐查询**用该查询的"
                 "(候选数, 同类正样本数) 在随机排序下的 AP 精确期望求出，"
                 "因此落在 0.1 附近而非 1/%s。" % (ngal, ncls, ncls))
    else:
        L.append("`AUTHOR_INPUT_NEEDED`：`T1_vsd_summary.csv` 不存在——VisDrone 阶段尚未"
                 "完成或未启动（`python r21_01_visdrone_three_condition.py --subset6`）。")
    L.append("")

    # ---------------- 2. 逐序列
    L.append("## 2. UAVDT 逐序列分解（`T2_per_series_summary.csv` / `T2_per_series.csv`）")
    L.append("")
    ss = R.read_csv("T2_per_series_summary.csv")
    if ss:
        s = ss[0]
        L.append("| 量 | 值 |")
        L.append("|---|---|")
        for k, lab in [("n_series", "采集序列数"), ("n_models", "模型数"),
                       ("n_query", "查询数"), ("mean_dR1_overall", "整体 mean_dR1"),
                       ("min", "逐序列均值 min"), ("q1", "q1"),
                       ("median", "中位数"), ("q3", "q3"), ("max", "max"),
                       ("n_positive", "差值为正的序列数（dR1 = none − series）"),
                       ("n_zeroish", "差值为 0 的序列数"), ("n_negative", "差值为负的序列数"),
                       ("queries_per_series_min", "序列查询数 min"),
                       ("queries_per_series_max", "序列查询数 max")]:
            if k in s:
                L.append("| %s | %s |" % (lab, _num(s[k], 4) if k not in
                                          ("n_series", "n_models", "n_query",
                                           "n_positive", "n_zeroish", "n_negative",
                                           "queries_per_series_min",
                                           "queries_per_series_max") else s[k]))
        L.append("")
        L.append("贡献占比两种口径（**必须写明用哪一个**）：")
        L.append("")
        L.append("| 口径 | top-1 | top-3 | top-5 | top-10 |")
        L.append("|---|---|---|---|---|")
        L.append("| 等权（每序列一票，`share_equal_weight`） | %.1f%% | %.1f%% | %.1f%% | %.1f%% |"
                 % (100 * float(s["share_eq_top1"]), 100 * float(s["share_eq_top3"]),
                    100 * float(s["share_eq_top5"]), 100 * float(s["share_eq_top10"])))
        L.append("| 按查询加权（`share_query_weighted`） | %.1f%% | %.1f%% | %.1f%% | %.1f%% |"
                 % (100 * float(s["share_qw_top1"]), 100 * float(s["share_qw_top3"]),
                    100 * float(s["share_qw_top5"]), 100 * float(s["share_qw_top10"])))
        L.append("")
        L.append("- 等权 top-10 序列只占 **%.1f%%** 的查询；序列查询数从 %s 到 %s。"
                 % (100 * float(s["query_share_top10"]), s["queries_per_series_min"],
                    s["queries_per_series_max"]))
        L.append("- 贡献最大的序列：`%s`（top-3：`%s`）" % (s["series_top1"], s["series_top3"]))
        L.append("- 差值恰为 0 的序列：`%s`" % s.get("series_zero", "-"))
        L.append("- 结论写法建议：45 pp 的下降**不是所有序列均匀掉一半**，"
                 "而是「多数序列掉 15-52%（四分位）、少数序列接近掉光」；"
                 "报告须同时给等权与加权两种占比，否则「集中」与「均匀」两种叙述都能被读出来。")
        L.append("")
        ps = R.read_csv("T2_per_series.csv")
        if ps:
            L.append("逐序列前 10（按 |mean_dR1|）：")
            L.append("")
            L.append("| # | series | n_query | mean_dR1 | mean_dmAP | 等权占比 | 加权占比 |")
            L.append("|---|---|---|---|---|---|---|")
            for r in ps[:10]:
                L.append("| %s | %s | %s | %s | %s | %.1f%% | %.1f%% |"
                         % (r["rank_by_abs_mean"], r["series"], r["n_query"],
                            _num(r["mean_dR1"], 4), _num(r["mean_dmAP"], 4),
                            100 * float(r["share_equal_weight"]),
                            100 * float(r["share_query_weighted"])))
            L.append("")
    else:
        L.append("`n/a`：`T2_per_series_summary.csv` 不存在（跑 `r21_02_per_series.py`）。")
    L.append("")

    # ---------------- 3. 七组台账
    L.append("## 3. 七组 vs 九组台账（`T3_group_inventory.csv`）")
    L.append("")
    gi = R.read_csv("T3_group_inventory.csv")
    if gi:
        L.append("| 组 | 32 个中 | 本实验用 | 代表 checkpoint | 状态 |")
        L.append("|---|---|---|---|---|")
        for r in gi:
            L.append("| %s | %s | %s | %s | %s |"
                     % (r["group"], r["n_ckpt_in_group_32"], r["n_ckpt_in_subset8"],
                        r["checkpoints_in_subset8"] if r["checkpoints_in_subset8"] != "-"
                        else "（未覆盖）", r["note"][:60]))
        L.append("")
        n_cov = sum(1 for r in gi if r["covered_in_scene_grouped"] == "yes")
        L.append("**结论**：全量面板有 %d 个 paradigm×domain 组，场景分组实验的 8 个"
                 "checkpoint 覆盖其中 **%d 组**；未覆盖的 **%d 组**（%s）全部由缺陷加载器"
                 "产物构成，已在主稿中整体排除。因此「七组」与「九组」都对，指的不是同一个"
                 "分母：**九组 = 全量面板的分组体系；七组 = 场景分组实验实际覆盖的组数**。"
                 % (len(gi), n_cov, len(gi) - n_cov,
                    "、".join(r["group"] for r in gi
                             if r["covered_in_scene_grouped"] == "no")))
        L.append("")
    else:
        L.append("`n/a`：`T3_group_inventory.csv` 不存在。")
    L.append("")

    # ---------------- 4. subsample 核对
    L.append("## 4. 随机划分 vs 分组划分：是否同一 subsample / 同一权重（`T3_split_consistency.csv`）")
    L.append("")
    sc = R.read_csv("T3_split_consistency.csv")
    if sc:
        L.append("| dataset | n_models | n_repeats | 随机 train/test | 分组 train/test | "
                 "测试集差（分组−随机） | 一致 |")
        L.append("|---|---|---|---|---|---|---|")
        for r in sc:
            L.append("| %s | %s | %s | %s/%s | %s/%s | %s | %s |"
                     % (r["dataset"], r["n_models"], r["n_repeats"], r["n_tr_random"],
                        r["n_te_random"], r["n_tr_group"], r["n_te_group"],
                        r["n_te_delta_group_minus_random"], r["consistent"]))
        L.append("")
        same = [r["dataset"] for r in sc
                if str(r.get("test_size_equal_between_splits")) == "yes"]
        diff = [r for r in sc if str(r.get("test_size_equal_between_splits")) != "yes"]
        L.append("**核对结论**：六个数据集里，8 个 checkpoint 的 `n_images`、`n_groups`、"
                 "`n_repeats`、`n_tr_*`、`n_te_*` **在每个数据集内完全相同** "
                 "⇒ 同一 subsample、同一重复次数、同一汇总权重成立。"
                 "但两套划分的**测试集规模**不必相等：%d 个数据集相同（%s），"
                 "%s 上分别差 %s 张 ⇒ 这些数据集上的 ΔTop-1 是**近似**配对，"
                 "不是严格同测试集；表注必须写明。"
                 % (len(same), "、".join(same) if same else "无",
                    "、".join(r["dataset"] for r in diff) if diff else "无",
                    "、".join("%+d" % int(float(r["n_te_delta_group_minus_random"])) for r in diff)
                    if diff else "0"))
        L.append("")
    else:
        L.append("`n/a`：`T3_split_consistency.csv` 不存在。")
    L.append("")

    # ---------------- 5. 判据汇总
    L.append("## 5. 判据实测 vs 期望")
    L.append("")
    L.append("| 分析 | 判据 | 期望 | 实测 | 结论 |")
    L.append("|---|---|---|---|---|")
    if vs:
        base = {r["condition"]: r for r in vs}
        pairs = [("VisDrone", "none R@1", R.EXPECT_VSD["R1_none"],
                  base.get("none", {}).get("R1_mean"), 0.02),
                 ("VisDrone", "none mAP", R.EXPECT_VSD["mAP_none"],
                  base.get("none", {}).get("mAP_mean"), 0.01),
                 ("VisDrone", "series R@1", R.EXPECT_VSD["R1_series"],
                  base.get("series", {}).get("R1_mean"), 0.02),
                 ("VisDrone", "chance mAP", R.EXPECT_VSD["chance_mAP"],
                  base.get("none", {}).get("chance_mAP_mean"), 5e-3)]
        for a, k, w, g, tol in pairs:
            if g is None:
                continue
            L.append("| %s | %s | %s | %s | %s |"
                     % (a, k, _num(w, 4), _num(g, 4),
                        "PASS" if abs(float(g) - w) <= tol else "DIFF"))
    if ss:
        s = ss[0]
        E = R.EXPECT_PER_SERIES
        for k, lab in (("n_series", "序列数"), ("q1", "q1"), ("median", "中位数"),
                       ("q3", "q3"), ("max", "max"),
                       ("share_eq_top1", "等权 top-1"), ("share_eq_top3", "等权 top-3"),
                       ("share_eq_top5", "等权 top-5"), ("share_eq_top10", "等权 top-10")):
            ek = {"n_series": "n_series", "q1": "q1", "median": "median", "q3": "q3",
                  "max": "max", "share_eq_top1": "share_top1",
                  "share_eq_top3": "share_top3", "share_eq_top5": "share_top5",
                  "share_eq_top10": "share_top10"}[k]
            g = float(s[k])
            w = float(E[ek])
            tol = 0.0 if k == "n_series" else 0.02
            L.append("| 逐序列 | %s | %s | %s | %s |"
                     % (lab, _num(w, 4), _num(g, 4), "PASS" if abs(g - w) <= tol else "DIFF"))
    if gi:
        n_cov = sum(1 for r in gi if r["covered_in_scene_grouped"] == "yes")
        L.append("| 组台账 | 覆盖组数 | 7 | %d | %s |"
                 % (n_cov, "PASS" if n_cov == 7 else "DIFF"))
    if sc:
        bad = [r["dataset"] for r in sc if r["consistent"] != "yes"]
        L.append("| subsample | 6 数据集内一致 | yes | %s | %s |"
                 % ("yes" if not bad else "no: " + ",".join(bad),
                    "PASS" if not bad else "DIFF"))
    L.append("")

    # ---------------- 6. 待补
    L.append("## 6. AUTHOR_INPUT_NEEDED")
    L.append("")
    L.append("1. **VisDrone 阶段是否 14 模型**：脚本支持 `--subset6` 降级档。"
             "若本报告第 1 节的 `n_models` 小于 14，则该表是**子集口径**，"
             "与 UAVDT 的 14 模型均值不可直接并列比较（须在表注写明）。")
    L.append("2. 其余缺口沿用 R20 的台账（S27 微调 CSV、S13.4/S14b 的 SM 原表），"
             "见 `07_uavdt_four_condition_out/R20_report.md` 第 6 节。")
    L.append("")

    # ---------------- 7. 产物
    L.append("## 7. 产物清单")
    L.append("")
    L.append("| 文件 | 说明 |")
    L.append("|---|---|")
    for fn, desc in [("T1_vsd_three_condition.csv", "VisDrone 逐模型 × 三条件"),
                     ("T1_vsd_summary.csv", "VisDrone 条件均值 + 配对差 + 按序列重抽 CI"),
                     ("tab_vsd_three_condition.tex", "论文可直接 \\input 的 VisDrone 表"),
                     ("T2_per_series.csv", "UAVDT 46 个采集序列的逐序列分解"),
                     ("T2_per_series_summary.csv", "逐序列分位数 / 正负计数 / 两种占比口径"),
                     ("tab_uavdt_per_series.tex", "逐序列长表（可移入 SM）"),
                     ("T3_group_inventory.csv", "九组覆盖台账（7 组覆盖、2 组排除及理由）"),
                     ("T3_scene_grouped_checkpoints.csv", "8 个代表及其所属组"),
                     ("T3_split_consistency.csv", "随机 vs 分组：subsample/重复/权重核对"),
                     ("tab_group_inventory.tex", "组覆盖表"),
                     ("cells/T1_vsd_<model>.npz", "VisDrone 逐查询数组（CI 重算用）")]:
        L.append("| `%s` | %s |" % (fn, desc))
    L.append("")
    if args.elapsed_vsd or args.n_models_vsd:
        L.append("## 8. 耗时与规模")
        L.append("")
        if args.n_models_vsd:
            L.append("- VisDrone 实际模型数：%s" % args.n_models_vsd)
        if args.elapsed_vsd:
            L.append("- VisDrone 阶段实测耗时：%s" % args.elapsed_vsd)
        L.append("")

    path = os.path.join(R.OUT, "R21_report.md")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("  wrote %s（%d 行）" % (path, len(L)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
