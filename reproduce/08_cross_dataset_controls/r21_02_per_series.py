"""r21_02：UAVDT 逐序列分解，把 45 pp 的下降摊到 46 个采集序列上。

专家问题：0.851 → 0.397 这个"平均意义上的崩塌"是**所有序列都掉一半**，还是
**少数序列掉光、其余几乎不动**？这决定了论文该怎么写（"普遍性效应" vs
"集中在若干序列上的效应"）。

数据来源：``07_uavdt_four_condition_out/cells/T2_*.npz``（14 个模型的逐查询数组），
所以本脚本**不重算任何检索**，秒级完成。

定义（注意方向）：``dR1 = none − series``，**正数 = 屏蔽后变差**。
逐查询先对 14 个模型取平均，再按采集序列聚合。

**贡献占比有两种口径，必须分清**（这也是本脚本存在的主要价值）：
* ``share_equal_weight``：``|mean_dR1| / Σ|mean_dR1|``，每个序列算一票，
  回答"哪些序列的**每查询**掉得最狠"；
* ``share_query_weighted``：``|Σ dR1_q| / Σ|Σ dR1_q|``，按查询数加权，
  回答"总下降量是从哪儿来的"。
两者差别很大（序列的查询数从 9 到 111 不等，差 12 倍），论文里必须写明用哪一个。
20261121 的专家核对值（4.4/12.7/20.5/38.8%）是**前者**。
"""
from __future__ import annotations

import argparse
import os
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import r21_00_common as R                                        # noqa: E402

C, S = R.C, R.S


def load_cells(dirpath):
    """读 r20 的 cells/T2_*.npz -> {model: perq}。"""
    d = os.path.join(dirpath, "cells")
    out = {}
    if not os.path.isdir(d):
        print("  [MISSING] %s" % d)
        return out
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("T2_") and fn.endswith(".npz")):
            continue
        model = fn[len("T2_"):-len(".npz")]
        z = np.load(os.path.join(d, fn), allow_pickle=True)
        conds = [str(c) for c in z["conds"]]
        if not {"none", "series"} <= set(conds):
            continue
        out[model] = {"units": np.array([str(u) for u in z["units"]], dtype=object),
                      "n_query": int(z["n_query"]),
                      "R1": {"none": z["none_R1"], "series": z["series_R1"]},
                      "mAP": {"none": z["none_mAP"], "series": z["series_mAP"]}}
    return out


def build(cells):
    models = sorted(cells)
    if not models:
        return [], {}
    units = cells[models[0]]["units"]
    for m in list(models):
        if (cells[m]["n_query"] != cells[models[0]]["n_query"]
                or not np.array_equal(cells[m]["units"], units)):
            print("  [WARN] %s 的查询/序列键与 %s 不一致，剔除该模型" % (m, models[0]))
            models.remove(m)
    n = units.size
    dR1 = np.zeros(n)
    dmAP = np.zeros(n)
    for m in models:
        dR1 += cells[m]["R1"]["none"] - cells[m]["R1"]["series"]
        dmAP += cells[m]["mAP"]["none"] - cells[m]["mAP"]["series"]
    dR1 /= len(models)
    dmAP /= len(models)

    ks = sorted({str(u) for u in units})
    sums = np.array([dR1[units == k].sum() for k in ks])
    means = np.array([dR1[units == k].mean() for k in ks])
    mmeans = np.array([dmAP[units == k].mean() for k in ks])
    nq = np.array([int((units == k).sum()) for k in ks])
    tot_eq = float(np.abs(means).sum())
    tot_qw = float(np.abs(sums).sum())
    rows = [{"series": k, "n_query": int(nq[i]),
             "mean_dR1": float(means[i]), "mean_dmAP": float(mmeans[i]),
             "sum_dR1": float(sums[i]),
             "share_equal_weight": (abs(means[i]) / tot_eq) if tot_eq > 0 else float("nan"),
             "share_query_weighted": (abs(sums[i]) / tot_qw) if tot_qw > 0 else float("nan")}
            for i, k in enumerate(ks)]
    # 按 |mean_dR1| 排序：专家核对值（4.4/12.7/20.5/38.8%）用的是等权口径，
    # 只有按 |mean| 排序，top-k 才与那一套定义自洽。
    rows.sort(key=lambda r: -abs(r["mean_dR1"]))
    for i, r in enumerate(rows):
        r["rank_by_abs_mean"] = i + 1
    meta = {"n_models": len(models), "n_query": n, "models": models,
            "mean_dR1_overall": float(dR1.mean()), "mean_dmAP_overall": float(dmAP.mean())}
    return rows, meta


def summarize(rows, meta):
    v = np.array([r["mean_dR1"] for r in rows], dtype=np.float64)
    se = np.array([r["share_equal_weight"] for r in rows], dtype=np.float64)
    sq = np.array([r["share_query_weighted"] for r in rows], dtype=np.float64)
    nq = np.array([r["n_query"] for r in rows], dtype=np.int64)
    out = {
        "n_series": int(v.size),
        "n_models": meta["n_models"],
        "n_query": meta["n_query"],
        "mean_dR1_overall": meta["mean_dR1_overall"],
        "mean_dmAP_overall": meta["mean_dmAP_overall"],
        "min": float(v.min()), "q1": float(np.percentile(v, 25)),
        "median": float(np.median(v)), "q3": float(np.percentile(v, 75)),
        "max": float(v.max()),
        "sd": float(v.std(ddof=1)) if v.size > 1 else "n/a",
        "n_positive": int((v > 0).sum()),
        "n_zeroish": int((np.abs(v) < 1e-12).sum()),
        "n_negative": int((v < 0).sum()),
        "share_eq_top1": float(se[:1].sum()), "share_eq_top3": float(se[:3].sum()),
        "share_eq_top5": float(se[:5].sum()), "share_eq_top10": float(se[:10].sum()),
        "share_qw_top1": float(sq[:1].sum()), "share_qw_top3": float(sq[:3].sum()),
        "share_qw_top5": float(sq[:5].sum()), "share_qw_top10": float(sq[:10].sum()),
        "query_share_top10": float(nq[:10].sum() / max(meta["n_query"], 1)),
        "queries_per_series_min": int(nq.min()), "queries_per_series_max": int(nq.max()),
        "series_top1": rows[0]["series"] if rows else "n/a",
        "series_top3": ";".join(r["series"] for r in rows[:3]),
        "series_top10": ";".join(r["series"] for r in rows[:10]),
        "series_zero": ";".join(r["series"] for r in rows
                               if abs(r["mean_dR1"]) < 1e-12) or "-",
    }
    return out


def write_tex(rows, summ):
    body = []
    for r in rows:
        body.append([str(r["series"]), "%d" % r["n_query"],
                     "%+.4f" % r["mean_dR1"], "%+.4f" % r["mean_dmAP"],
                     "%.1f" % (100.0 * r["share_equal_weight"]),
                     "%.1f" % (100.0 * r["share_query_weighted"])])
    R.write_tex(
        "tab_uavdt_per_series.tex",
        ["Acquisition sequence", "Queries", r"$\Delta$R@1", r"$\Delta$mAP",
         "Share of total (\\%, equal weight)",
         "Share of total (\\%, query weighted)"],
        body, colspec="lrrrrr",
        caption=("UAVDT per-sequence decomposition of the sequence-masking effect "
                 "($\\Delta = $ unmasked $-$ masked; positive means the query degrades "
                 "once same-sequence candidates are removed). Per-query differences are "
                 "averaged over the %d frozen checkpoints and then aggregated per "
                 "acquisition sequence, sorted by $|\\Delta$R@1$|$. The two share columns "
                 "answer two different questions: equal weight asks which sequences "
                 "degrade most per query, query weight asks where the total drop comes "
                 "from; sequences hold between %d and %d queries."
                 % (summ["n_models"], summ["queries_per_series_min"],
                    summ["queries_per_series_max"])),
        label="tab:uavdt_per_series",
        note=("Equal-weight top-10 share = %.1f\\%% of the summed per-sequence means, "
              "while these sequences hold only %.1f\\%% of the queries; the drop is "
              "therefore concentrated in a minority of sequences rather than uniform."
              % (100.0 * summ["share_eq_top10"], 100.0 * summ["query_share_top10"])),
        caption_raw=True, header_raw=True)
    return body


def part_judge(summ, rows):
    print("\n=== 判据核对（逐序列）===")
    E = R.EXPECT_PER_SERIES
    chk = []
    chk.append(R.check("序列数", summ["n_series"], E["n_series"], tol=0))
    for k in ("min", "q1", "median", "q3", "max"):
        chk.append(R.check("逐序列 mean_dR1 的 %s" % k, summ[k], E[k], tol=0.02))
    for k, ek in (("share_eq_top1", "share_top1"), ("share_eq_top3", "share_top3"),
                  ("share_eq_top5", "share_top5"), ("share_eq_top10", "share_top10")):
        chk.append(R.check("等权口径 %s" % k, summ[k], E[ek], tol=0.02))
    chk.append(summ["n_negative"] == 0)
    return R.result_block(chk)


def main(argv=None):
    ap = argparse.ArgumentParser(description="UAVDT 逐序列分解")
    ap.add_argument("--cells", default=None, help="r20 输出目录（默认取 R20_OUT）")
    ap.add_argument("--no-tex", action="store_true")
    args = ap.parse_args(argv)
    src = args.cells or R.R20_OUT
    print("r21_02 UAVDT 逐序列分解  源=%s" % os.path.join(src, "cells"))
    cells = load_cells(src)
    if not cells:
        print("  [FATAL] 没有可用的 cells/*.npz")
        return 1
    rows, meta = build(cells)
    if not rows:
        return 1
    summ = summarize(rows, meta)
    R.write_csv("T2_per_series.csv", rows,
                keys=["rank_by_abs_mean", "series", "n_query", "mean_dR1", "mean_dmAP",
                      "sum_dR1", "share_equal_weight", "share_query_weighted"])
    R.write_csv("T2_per_series_summary.csv", [summ], keys=list(summ.keys()))
    if not args.no_tex:
        write_tex(rows, summ)
    print("  %d 个序列 / %d 个模型 / %d 条查询；整体 mean_dR1 = %+.4f"
          % (summ["n_series"], summ["n_models"], summ["n_query"],
             summ["mean_dR1_overall"]))
    print("  逐序列均值 min=%.3f q1=%.3f median=%.3f q3=%.3f max=%.3f；正差值 %d 个"
          % (summ["min"], summ["q1"], summ["median"], summ["q3"], summ["max"],
             summ["n_positive"]))
    print("  等权口径 top-1/3/5/10 = %.1f%% / %.1f%% / %.1f%% / %.1f%%"
          % (100 * summ["share_eq_top1"], 100 * summ["share_eq_top3"],
             100 * summ["share_eq_top5"], 100 * summ["share_eq_top10"]))
    print("  查询权重口径 top-1/3/5/10 = %.1f%% / %.1f%% / %.1f%% / %.1f%%"
          % (100 * summ["share_qw_top1"], 100 * summ["share_qw_top3"],
             100 * summ["share_qw_top5"], 100 * summ["share_qw_top10"]))
    print("  等权 top-10 序列只占 %.1f%% 的查询；序列查询数 %d–%d"
          % (100 * summ["query_share_top10"], summ["queries_per_series_min"],
             summ["queries_per_series_max"]))
    n_pass, n_tot = part_judge(summ, rows)
    return 0 if n_pass == n_tot else 1


if __name__ == "__main__":
    raise SystemExit(main())
