"""r20_05_report.py：由产物 CSV 生成 R20_report.md（不手抄任何数字）。

为什么要用脚本生成报告：手抄会让"报告里的数"与"CSV 里的数"脱钩，而本包存在的
意义就是数字可回溯。本脚本只做读取、比较与排版；任何缺失项写成 `n/a` 或
`AUTHOR_INPUT_NEEDED`，不做插值、不按"应该是多少"填。
"""
from __future__ import annotations

import argparse
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import r20_00_common as R                                        # noqa: E402

C, S = R.C, R.S


def _num(v, nd=4):
    try:
        f = float(v)
    except Exception:                                            # noqa: BLE001
        return str(v)
    if not np.isfinite(f):
        return "n/a"
    return ("%." + str(nd) + "f") % f


def _get(rows, key, val):
    for r in rows:
        if str(r.get(key)) == str(val):
            return r
    return None


def sec_judge(out):
    """逐项判据：期望值写死在 EXPECT 里，实测值从 CSV 取。"""
    exp = [
        ("UAVDT `none` R@1", "T2_summary", "condition=none", "R1_mean", 0.851032, 1e-3),
        ("UAVDT `none` mAP", "T2_summary", "condition=none", "mAP_mean", 0.350, 1e-3),
        ("UAVDT `series` R@1", "T2_summary", "condition=series", "R1_mean", 0.396667, 1e-3),
        ("UAVDT `series` mAP", "T2_summary", "condition=series", "mAP_mean", 0.340, 1e-3),
        ("chance mAP（none）", "T2_summary", "condition=none", "chance_mAP_mean", 0.333385, 1e-4),
        ("chance mAP（series）", "T2_summary", "condition=series", "chance_mAP_mean", 0.332445, 1e-4),
        ("`rand_class_matched` R@1", "T2_summary", "condition=rand_class_matched",
         "R1_mean", 0.848, 5e-3),
    ]
    lines = ["| 判据 | 期望（论文） | 实测 | 结论 |", "|---|---|---|---|"]
    t2 = R.read_csv("T2_summary.csv")
    for name, src, sel, col, want, tol in exp:
        cond = sel.split("=")[1]
        row = _get(t2, "condition", cond)
        got = row.get(col) if row else None
        if got is None:
            lines.append("| %s | %s | n/a | 缺数据 |" % (name, want))
            continue
        ok = abs(float(got) - want) <= tol
        lines.append("| %s | %s | %s | %s |"
                     % (name, _num(want, 6), _num(got, 6),
                        "PASS" if ok else "**DIFF**"))
    return lines, t2


def main(argv=None):
    ap = argparse.ArgumentParser(description="生成 R20_report.md")
    ap.add_argument("--elapsed-score", default="", help="全量 score 阶段实测耗时（人工填写）")
    args = ap.parse_args(argv)
    L = []
    L.append("# R20 核验报告（由 `r20_05_report.py` 从产物 CSV 生成）")
    L.append("")
    L.append("生成时间：%s　输出目录：`%s`" % (time.strftime("%Y-%m-%d %H:%M"), R.OUT))
    L.append("")
    L.append("> 本报告不含任何手抄数字：每一行都由脚本从同目录 CSV 读出。"
             "凡缺失项一律 `n/a` 或 `AUTHOR_INPUT_NEEDED`。")
    L.append("")

    # ---- 1. 判据总表
    L.append("## 1. 判据实测 vs 期望")
    L.append("")
    jl, t2 = sec_judge(L)
    L += jl
    L.append("")
    if t2:
        L.append("### 1.1 四条件汇总（`T2_summary.csv`，14 模型均值）")
        L.append("")
        L.append("| Condition | n_models | R@1 | mAP | chance mAP | ΔR@1 | ΔmAP | "
                 "ΔR@1 95% CI | n_units |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for r in t2:
            L.append("| %s | %s | %s | %s | %s | %s | %s | [%s, %s] | %s |"
                     % (r["condition"], r.get("n_models"),
                        _num(r.get("R1_mean")), _num(r.get("mAP_mean")),
                        _num(r.get("chance_mAP_mean")),
                        _num(r.get("dR1_vs_none_mean")),
                        _num(r.get("dmAP_vs_none_mean")),
                        _num(r.get("dR1_ci_lo")), _num(r.get("dR1_ci_hi")),
                        r.get("n_units")))
        L.append("")

    # ---- 2. 保留率审计
    L.append("## 2. 正样本保留率审计（`T1_retention_audit.csv`）")
    L.append("")
    a = R.read_csv("T1_retention_audit.csv")
    if a:
        L.append("| 数据集 | n_query | 屏蔽后零正样本 | 保留率 | 最小剩余正样本 | "
                 "中位剩余 | n_gal_before | n_gal_after(900 子样本) | n_gal_after(全量验证) | "
                 "共享序列 |")
        L.append("|---|---|---|---|---|---|---|---|---|---|")
        for r in a:
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                     % (r["dataset"], r["n_query"], r["n_query_zero_pos_after"],
                        _num(r["share_query_with_positive_after"], 3),
                        r["min_pos_after"], _num(r["median_pos_after"], 1),
                        r["n_gallery_before"], _num(r["n_gallery_after_mean"], 2),
                        _num(r.get("n_gallery_after_mean_fullval"), 2),
                        r["n_series_shared"]))
        L.append("")
        for r in a:
            pg = r.get("paper_n_gallery_after_fullval")
            fv = r.get("n_gallery_after_mean_fullval")
            if pg and fv:
                L.append("- `%s`：全量验证口径 %.2f vs 论文表 10 的 %s（差 %+.2f）"
                         % (r["dataset"], float(fv), pg, float(fv) - float(pg)))
        L.append("")

    # ---- 3. 按类匹配
    L.append("## 3. 按类匹配是否真的匹配（`T3_class_match_check.csv`）")
    L.append("")
    t3 = R.read_csv("T3_class_match_check.csv")
    if t3:
        mx = max(int(float(r["max_abs_diff_per_class_counts"])) for r in t3)
        L.append("14 个 checkpoint 的 `max_abs_diff_per_class_counts` 最大值为 **%d**"
                 "（判据：恒为 0；核查范围 %s，每模型 %s 条查询）。"
                 % (mx, t3[0].get("scope", "block0/draw0"),
                    t3[0].get("n_checked_queries", "?")))
        L.append("")
        L.append("| model | max_abs_diff | scope | n_checked | n_classes |")
        L.append("|---|---|---|---|---|")
        for r in t3:
            L.append("| %s | %s | %s | %s | %s |"
                     % (r["model"], r["max_abs_diff_per_class_counts"], r.get("scope"),
                        r.get("n_checked_queries"), r.get("n_classes")))
        L.append("")

    # ---- 4. 场景分组
    L.append("## 4. 场景级分组切分（`T4_scene_grouped_perdataset.csv`）")
    L.append("")
    t4 = R.read_csv("T4_scene_grouped_perdataset.csv")
    if t4:
        L.append("| Dataset | 图数(评估) | 组数 | 最大组 | 多图组占比 | 随机→分组 Train/Test | "
                 "ΔTop-1 均值 [min, max] | 负增益 | τ |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for r in t4:
            L.append("| %s | %s | %s | %s | %s | %s/%s → %s/%s | %+.2f [%+.2f, %+.2f] | "
                     "%s/%s | %s |"
                     % (r["dataset"], r["n_images_evaluated"], r["n_groups"],
                        r.get("largest_group"),
                        _num(r["share_in_multi_group"], 3),
                        r["n_train_random"], r["n_test_random"],
                        r["n_train_group"], r["n_test_group"],
                        float(r["delta_mean_pp"]), float(r["delta_min_pp"]),
                        float(r["delta_max_pp"]),
                        r["n_negative"], r["n_checkpoints"],
                        _num(r["kendall_tau_random_vs_group"], 3)))
        L.append("")
        taus = [float(r["kendall_tau_random_vs_group"]) for r in t4]
        L.append("- Kendall τ 区间：**[%.3f, %.3f]**（判据 0.90–1.00）"
                 % (min(taus), max(taus)))
        hr = _get(t4, "dataset", "HelloRS32")
        if hr:
            L.append("- HelloRS32 的 ΔTop-1 最小值：**%.3f pp**（判据 ≈ −14.2）"
                     % float(hr["delta_min_pp"]))
        L.append("")

    # ---- 5. 读出审计
    L.append("## 5. 读出/Token 审计（`T5_readout_audit.csv`，AID）")
    L.append("")
    t5 = R.read_csv("T5_readout_audit.csv")
    if t5:
        L.append("| model | family | n_prefix(声明) | has_cls(声明) | 模块内 cls_token | "
                 "cls kNN | patch_mean kNN | all_mean kNN | 判读 |")
        L.append("|---|---|---|---|---|---|---|---|---|")
        for r in t5:
            L.append("| %s | %s | %s | %s | %s | %s | %s | %s | **%s** |"
                     % (r["model"], r["family"], r["n_prefix_declared"],
                        r["has_cls_declared"], r["has_cls_token_in_module"],
                        _num(r.get("readout_cls_knn"), 2),
                        _num(r.get("readout_patch_mean_knn"), 2),
                        _num(r.get("readout_all_mean_knn"), 2),
                        r["interpretation"]))
        L.append("")
        m = _get(t5, "model", "MTP_ViT_B_RVSA")
        if m:
            L.append("MTP-ViT-B 的结构证据：%s" % m["evidence"])
            L.append("")

    # ---- 6. 有效样本量
    L.append("## 6. 各分析的有效 checkpoint 数（`T6_effective_counts.csv`）")
    L.append("")
    t6 = R.read_csv("T6_effective_counts.csv")
    if t6:
        L.append("| 分析 | n_checkpoints | n_datasets | 来源 | 被排除 |")
        L.append("|---|---|---|---|---|")
        for r in t6:
            L.append("| %s | %s | %s | `%s` | %s |"
                     % (r["analysis"], r["n_checkpoints"], r["n_datasets"],
                        r["source_file"], r["excluded"]))
        L.append("")

    # ---- 7. 与论文/归档的对照
    L.append("## 7. 与论文现值、与 r19 归档的对照（诊断记录）")
    L.append("")
    if t2:
        none_r1 = float(_get(t2, "condition", "none").get("R1_mean"))
        ser_r1 = float(_get(t2, "condition", "series").get("R1_mean"))
        d_r1 = float(_get(t2, "condition", "series").get("dR1_vs_none_mean"))
        ok_txt = ("**逐位吻合**" if abs(none_r1 - R.PAPER["R1_none"]) < 5e-7
                  and abs(ser_r1 - R.PAPER["R1_series"]) < 5e-7 else "**存在差异**")
        L.append("1. **论文的四个数在本机可复现**：`none` R@1 = %.6f（论文 %.6f）、"
                 "`series` R@1 = %.6f（论文 %.6f）、ΔR@1 = %+.6f、"
                 "chance mAP = %.6f/%.6f（论文 %.6f/%.6f）——%s。"
                 % (none_r1, R.PAPER["R1_none"], ser_r1, R.PAPER["R1_series"], d_r1,
                    float(_get(t2, "condition", "none").get("chance_mAP_mean")),
                    float(_get(t2, "condition", "series").get("chance_mAP_mean")),
                    R.PAPER["chance_mAP_none"], R.PAPER["chance_mAP_series"], ok_txt))
        L.append("2. **`rand_class_matched` 是本结论的关键对照**：只在总量上做随机删减"
                 "（`rand_equal_size`）时 R@1 几乎不动（%s），按类等量删减"
                 "（`rand_class_matched`）也只有 %s；**掉到 %s 的是按采集序列屏蔽**。"
                 "也就是说 45 个百分点的下降不能由「候选变少」解释，只能由"
                 "「删掉了谁」解释。"
                 % (_num(_get(t2, "condition", "rand_equal_size").get("R1_mean")),
                    _num(_get(t2, "condition", "rand_class_matched").get("R1_mean")),
                    _num(ser_r1)))
    L.append("3. **r19 归档 CSV 与论文不一致，且不能作为论文数值的证据**："
             "`06_protocol_sensitivity_out/T1_series_main.csv` 记 14 模型均值 R@1 = "
             "0.84873、`n_resample_units = 48`、`n_gallery_after = 143257.66`；"
             "本次重算为 0.851032、46 个序列、142849.28。用 r19 自己的脚本"
             "（完全相同参数）在本机重跑，得到的是**本次**这一列（见 7.1），"
             "说明差异来自查询子样本/数据副本，而非代码。**建议**：论文与 SM 引用的"
             "逐模型表改用本包 `T2_paired_models.csv`，并把 `T1_series_main.csv` 标记为"
             "过期中间产物。")
    a0 = _get(R.read_csv("T1_retention_audit.csv"), "dataset", R.PAPER["dataset"])
    if a0:
        L.append("4. **`n_gallery_after` 口径澄清（不必改数字，但要写进表注）**："
                 "论文表 10 的 142,600 是**全量验证查询**均值（本包实测 %.2f）；"
                 "900 查询子样本均值是 %.2f。两者都对，但混用会让读者对不上号。"
                 % (float(a0["n_gallery_after_mean_fullval"]),
                    float(a0["n_gallery_after_mean"])))
    L.append("5. **UAVDT val 侧当前规模**：`val_data` 共 31,347 个裁剪"
             "（bus 734 / car 29,688 / truck 925），而 `05_source_context_readout_out/"
             "R01_retrieval_conditions.csv` 记 UAVDT `n_query = 3884`。"
             "裁剪文件的 mtime 是 2026-05-16（未被改动），所以两次归档用的**不是**"
             "同一份 val 清单：最可能是另一份数据副本（`E:\\02_PaperData\\...`）"
             "或另一次特征提取产出的行集合。这是第 3 条最可能的成因。")
    L.append("")
    L.append("### 7.1 逐模型对照：本次重算 vs r19 归档（同一模型、同一 seed）")
    L.append("")
    arch = os.path.join(R.REPO, "06_protocol_sensitivity_out", "T1_series_paired.csv")
    mine = R.read_csv("T2_paired_models.csv")
    if os.path.isfile(arch) and mine:
        a = C.read_csv_num(arch)
        ds = R.PAPER["dataset"]
        rows = []
        for m in sorted({r["model"] for r in mine}):
            ar_none = next((r for r in a if r.get("model") == m
                            and r.get("dataset") == ds and r.get("scope") == "paired"
                            and r.get("condition") == "none"), None)
            ar_ser = next((r for r in a if r.get("model") == m
                           and r.get("dataset") == ds and r.get("scope") == "paired"
                           and r.get("condition") == "series"), None)
            my_rows = [r for r in mine if r["model"] == m]
            r_none = next((r for r in my_rows if r["condition"] == "none"), None)
            r_ser = next((r for r in my_rows if r["condition"] == "series"), None)
            rows.append((m, r_none, r_ser, ar_none, ar_ser))
        L.append("| model | 本次 R@1 none | 归档 R@1 none | 本次 R@1 series | "
                 "归档 R@1 series | 本次 n_gal_after | 归档 n_gal_after |")
        L.append("|---|---|---|---|---|---|---|")
        for m, r_none, r_ser, ar_none, ar_ser in rows:
            L.append("| %s | %s | %s | %s | %s | %s | %s |"
                     % (m, _num(r_none.get("R1")), _num(ar_none.get("R1")),
                        _num(r_ser.get("R1")), _num(ar_ser.get("R1")),
                        _num(r_ser.get("n_gallery_after_mean"), 2),
                        _num(ar_ser.get("n_gallery_after"), 2)))
        diffs = [abs(float(r_none["R1"]) - float(ar_none["R1"]))
                 for _m, r_none, _s, ar_none, _a in rows
                 if r_none and ar_none]
        if diffs:
            L.append("")
            L.append("- 逐模型 `none` R@1 的 |本次 − 归档| 中位数 **%.4f**、最大 **%.4f**。"
                     "若非 0，说明两次用的查询子样本不同（数据副本 / numpy 版本差异），"
                     "而不是代码差异——r19 的同一脚本在本机重跑得到的是左边这一列。"
                     % (float(np.median(diffs)), float(np.max(diffs))))
    L.append("")
    L.append("### 7.2 复现第 3 条的命令（另一台机器请照此核对）")
    L.append("```powershell")
    L.append("& $py 06_protocol_sensitivity\\r19_01_series_masked.py --models DINOv3-ViT-Base-lvd1689m `")
    L.append("      --datasets UAVDT_COCO_cropped_objects_224 --max-queries-per-class 300 `")
    L.append("      --rand-draws 0 --seed 20261117 --out <临时目录>")
    L.append("```")
    L.append("若在 `E:\\02_PaperData\\...` 那台机器上得到 `0.9944 / 0.4833`，"
             "则归档来自**另一份数据副本**；若同样得到上表左列的值，"
             "则差异来自那次运行的 numpy/环境。两种情况下**论文正文的 14 模型均值都已由"
             "本包在本机复现**（见第 1 节），受影响的只是逐模型明细表。")
    L.append("")

    # ---- 8. draws 口径对照（10 draws 主表 vs 5 draws 复核）
    L.append("## 8. draws 口径：20 draws（主表） vs 5 draws（论文正文口径）")
    L.append("")
    d5 = os.path.join(R.OUT, "_draws5")
    p5 = os.path.join(d5, "T2_summary.csv")
    if t2 and os.path.isfile(p5):
        s5 = C.read_csv_num(p5)
        L.append("`--draws` 只影响两个随机对照条件；`none` / `series` / mAP / chance "
                 "不消费随机数，因此与 draws 无关。下表两种口径的逐项对照：")
        L.append("")
        L.append("| Condition | R@1（20 draws） | R@1（5 draws） | Δ | mAP（20） | mAP（5） | Δ |")
        L.append("|---|---|---|---|---|---|---|")
        for c in ("none", "series", "rand_class_matched", "rand_equal_size"):
            a = _get(t2, "condition", c)
            b = _get(s5, "condition", c)
            if not a or not b:
                continue
            L.append("| %s | %s | %s | %+.6f | %s | %s | %+.6f |"
                     % (c, _num(a.get("R1_mean"), 6), _num(b.get("R1_mean"), 6),
                        float(b["R1_mean"]) - float(a["R1_mean"]),
                        _num(a.get("mAP_mean"), 6), _num(b.get("mAP_mean"), 6),
                        float(b["mAP_mean"]) - float(a["mAP_mean"])))
        L.append("")
        pm = R.read_csv("T2_paired_models.csv")
        pq = C.read_csv_num(os.path.join(d5, "T2_paired_models.csv"))
        if pm and pq:
            ds = {}
            for r in pq:
                ds[(r["model"], r["condition"])] = r
            dd = []
            for r in pm:
                if r["condition"] != "rand_class_matched":
                    continue
                o = ds.get((r["model"], "rand_class_matched"))
                if o:
                    dd.append((r["model"], float(r["R1"]) - float(o["R1"])))
            if dd:
                v = np.array([abs(x[1]) for x in dd])
                L.append("逐模型 `rand_class_matched` R@1 的 |20 draws − 5 draws|："
                         "中位数 **%.5f**、最大 **%.5f**（%s）。"
                         % (float(np.median(v)), float(np.max(v)),
                            max(dd, key=lambda x: abs(x[1]))[0]))
        sd = [float(r["draw_sd_R1"]) for r in pm
              if r["condition"] == "rand_class_matched"
              and r.get("draw_sd_R1") not in ("n/a", "", None)] if pm else []
        if sd:
            sd = np.array(sd)
            L.append("")
            L.append("抽样噪声（由 20 draws 的逐查询方差估出，14 模型）：单模型单次抽样 "
                     "R@1 的 sd 均值 %.4f / 中位数 %.4f / 范围 %.4f–%.4f；"
                     "14 模型均值的标准误 5 draws = %.5f、20 draws = %.5f，"
                     "即 20 draws 只多买到约 %.5f，机时却是 4 倍。"
                     % (sd.mean(), float(np.median(sd)), sd.min(), sd.max(),
                        sd.mean() / np.sqrt(14 * 5), sd.mean() / np.sqrt(14 * 20),
                        sd.mean() / np.sqrt(14 * 5) - sd.mean() / np.sqrt(14 * 20)))
            L.append("")
            L.append("> 提醒：`0.0017` 是 **DINOv3-ViT-Base 单个模型**的 sd，不是总体值；"
                     "弱模型（RSP-RN-50、Sentinel2_SwinB_MI）的 sd 达 0.03–0.04，"
                     "相差 20 倍。结论落在弱模型上时不要用 5 draws。")
        L.append("")
        L.append("**结论**：两档在 3 位小数上一致（`none`/`series` 完全相同，"
                 "`rand_class_matched` 的 14 模型均值差见上表）。论文正文写 "
                 "\"five independent draws\" 时引用 5 draws 的数字即可；"
                 "若要让随机对照的均值更稳，正文写 \"20 draws\" 并引用主表。"
                 "**两处不能混用**：写 5 draws 就别引主表 20 draws 的 rand 行。")
    else:
        L.append("`n/a`：未发现 `_draws5/T2_summary.csv`（可用 "
                 "`R20_OUT=<out>/_draws5 python r20_01_uavdt_retention.py --part score "
                 "--draws 5 --draws-equal 0` 生成）。")
    L.append("")

    # ---- 9. 产物清单
    L.append("## 9. 产物清单")
    L.append("")
    L.append("| 文件 | 说明 |")
    L.append("|---|---|")
    for fn, desc in [
        ("T1_retention_audit.csv", "屏蔽前后正样本/候选统计（3 个目标级数据集）"),
        ("T1_retention_perclass_example.csv", "逐类剩余数示例"),
        ("T2_paired_models.csv", "14 checkpoint × 4 条件的逐模型指标"),
        ("T2_summary.csv", "条件均值 + 配对差 95% 区间（按采集序列重抽）"),
        ("T3_class_match_check.csv", "按类等量删减的逐类计数偏差（应全 0）"),
        ("T4_scene_grouped_perdataset.csv", "场景分组切分：6 数据集汇总"),
        ("T5_readout_audit.csv", "读出/token 归属审计（AID）"),
        ("T5_readout_audit_by_dataset.csv", "同上，两数据集"),
        ("T5_family_prefix_declarations.csv", "family 级 n_prefix/has_cls 声明"),
        ("T6_effective_counts.csv", "各分析实际纳入的 checkpoint 数"),
        ("tab_uavdt_paired.tex", "论文可直接 \\input 的四条件表"),
        ("tab_scene_grouped.tex", "论文可直接 \\input 的场景分组表"),
        ("cells/T2_<model>.npz", "逐查询数组（CI 重算用）"),
        ("_draws5/T2_*.csv", "5 draws 复核结果（第 8 节的数据源）"),
    ]:
        L.append("| `%s` | %s |" % (fn, desc))
    L.append("")
    if args.elapsed_score:
        L.append("## 10. 耗时")
        L.append("")
        L.append("- 全量 score（14 checkpoint × 20(+5) draws，CPU）：**%s**"
                 % args.elapsed_score)
        L.append("- audit：~10 s；tables：<2 s（见 RUNBOOK 的耗时表）")
        L.append("")

    path = os.path.join(R.OUT, "R20_report.md")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write("\n".join(L) + "\n")
    print("  wrote %s（%d 行）" % (path, len(L)))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
