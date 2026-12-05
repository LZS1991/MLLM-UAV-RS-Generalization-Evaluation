"""r21_01：VisDrone 的三条件复现（检验最强发现能否跨数据集重现）。

专家意见（20261121）里价值最高的一条：UAVDT 上"按采集序列屏蔽后 R@1 从 0.851 掉到
0.397"是全文最强的主张，但它是不是**只发生在 UAVDT**？用已有特征在 VisDrone 上
复现同一套三条件即可回答，且不需要重新提特征。

为什么 VisDrone 是天然对照：
* 它同样有采集序列语义（无人机视频帧），序列键已通过 r19 的 join 验收闸；
* 但**同序列占比只有 0.048**（UAVDT 是 1.000），即绝大多数查询在训练库里
  根本没有"同序列候选"。若泄漏假设成立，VisDrone 上的屏蔽效应应当接近 0。

三条件（同一批查询、同一份排序，只换 keep 掩码）：
``none`` / ``series``（去同序列）/ ``rand_class_matched``（逐查询逐类精确保留同数量）。
**不做 equal-size**：VisDrone 上"候选数不变"的对照没有额外信息量，省机时。

算法路径直接调用 ``r20_01_uavdt_retention.score_model``，与 UAVDT 逐行相同，只有
dataset 参数不同，这是"跨数据集可比"的前提。
"""
from __future__ import annotations

import argparse
import gc
import os
import sys
import time

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import r21_00_common as R                                        # noqa: E402

C, S, R1 = R.C, R.S, R.R1

CONDS = ["none", "series", "rand_class_matched"]
COND_LABEL = {"none": "None (full gallery)",
              "series": "Sequence-masked",
              "rand_class_matched": "Random, class-matched"}
SUBSET6 = ["DINOv3-ViT-Base-lvd1689m", "RSP-VitAEv2-S",
           "SelectiveMAE-ViT-Base-4M", "timm-eva02-large",
           "google-vit-base", "Sentinel2_SwinB_MI_RGB"]


def _cell_path(model):
    return os.path.join(R.OUT, "cells", "T1_vsd_%s.npz" % S._safe(model))


def _save_cell(model, perq):
    d = os.path.join(R.OUT, "cells")
    os.makedirs(d, exist_ok=True)
    np.savez(_cell_path(model), units=perq["units"], n_query=perq["n_query"],
             conds=np.array(list(perq["cond"].keys()), dtype=object),
             **{("%s_%s" % (c, k)): perq["cond"][c][k]
                for c in perq["cond"] for k in ("R1", "mAP")})


def _load_cells():
    d = os.path.join(R.OUT, "cells")
    out = {}
    if not os.path.isdir(d):
        return out
    for fn in sorted(os.listdir(d)):
        if not (fn.startswith("T1_vsd_") and fn.endswith(".npz")):
            continue
        model = fn[len("T1_vsd_"):-len(".npz")]
        try:
            z = np.load(os.path.join(d, fn), allow_pickle=True)
        except Exception:                                        # noqa: BLE001
            continue
        conds = [str(c) for c in z["conds"]]
        out[model] = {"units": z["units"], "n_query": int(z["n_query"]),
                      "cond": {c: {"R1": z["%s_R1" % c], "mAP": z["%s_mAP" % c]}
                               for c in conds}}
    return out


KEYS = ["model", "condition", "n_query", "R1", "R5", "mAP", "chance_R1",
        "chance_mAP", "draw_sd_R1", "draw_sd_mAP", "n_gallery_after_mean"]


def part_score(args):
    ds = R.DS_VSD
    if not R.require_data(ds, need_coco=True):
        print("  [FATAL] VisDrone 特征/COCO 未就位")
        return [], {}
    models = args.models or list(R.MODELS14)
    print("\n=== VisDrone 三条件：%s × %d checkpoints × %d draws（无 equal-size）==="
          % (ds, len(models), args.draws))
    print("  查询 = 每类 ≤%d、seed=%d；库 = 全量训练集（序列键已过 r19 join 验收闸）"
          % (args.max_per_class, args.seed))
    all_rows, perq_all, done = [], {}, set()
    if os.path.isfile(os.path.join(R.OUT, "T1_vsd_three_condition.csv")):
        for r in R.read_csv("T1_vsd_three_condition.csv"):
            all_rows.append(r)
            if r.get("condition") == "none":
                done.add(r["model"])
        if args.resume and done:
            print("  resume：已完成 %s" % ", ".join(sorted(done)))
        elif not args.resume:
            done = set()
            all_rows = []
    scalars = ("R1", "R5", "mAP", "chance_R1", "chance_mAP", "n_gallery_after_mean",
               "draw_sd_R1", "draw_sd_mAP")
    all_rows = R1._coerce(all_rows, int_cols=("n_query",), float_cols=scalars)

    for model in models:
        if model in done:
            continue
        t0 = time.time()
        try:
            got = R1.score_model(model, ds, args)
        except MemoryError:
            R.log("  [FAIL] %s: MemoryError" % model)
            continue
        if got is None:
            R.log("  [FAIL] %s: 读不到特征或序列键不可用" % model)
            continue
        rows, perq, _t3 = got
        rows = [r for r in rows if r["condition"] in CONDS]
        all_rows += rows
        perq_all[model] = perq
        _save_cell(model, perq)
        R.write_csv("T1_vsd_three_condition.csv", all_rows, keys=KEYS)
        R.log("  累计 %d 行；本模型 %.1fs；总计 %.1fs"
              % (len(all_rows), time.time() - t0, time.time() - args._t_start))
        del got
        gc.collect()
    return all_rows, perq_all


def part_meta(args):
    """写一份数据集元信息（类别数、库大小、查询数）。纯 mmap，不做矩阵运算。

    为什么单独做：`chance mAP` 不是 1/n_classes（VisDrone 的类极不均衡，
    最小的类只有几十个候选），报告里若要解释"为什么 11 类却给你 0.100"，
    必须能指到实测的 n_classes / n_gallery。
    """
    ds = R.DS_VSD
    model = (args.models or R.MODELS14)[0]
    G = S.load_side(model, ds, "train_data", max_per_class=0, seed=args.seed,
                    meta_only=True)
    Q = S.load_side(model, ds, "val_data", max_per_class=args.max_per_class,
                    seed=args.seed, meta_only=True, vocab=G["vocab"] if G else None)
    if G is None or Q is None:
        print("  [MISSING] 读不到 VisDrone 的 train/val 一侧")
        return []
    # 「同序列占比」到底是哪一个占比？这里把三个口径都算出来，避免论文里说法含糊：
    #   (a) 有至少一个同序列候选的查询占比（本包的 0.048 指的就是这个）；
    #   (b) 每个查询平均被删掉多少个候选（= |库| − 屏蔽后候选数）；
    #   (c) 被删候选占总候选的比例（(b)/|库|）。
    from collections import Counter
    ug = Counter(str(u) for u in G["unit"])
    uq = [str(u) for u in Q["unit"]]
    same = np.array([ug.get(u, 0) for u in uq], dtype=np.int64)
    n_with = int((same > 0).sum())
    rows = [{"dataset": ds, "model_used_for_metadata": model,
             "n_gallery": G["n"], "n_classes": G["ncls"], "n_query": Q["n"],
             "max_per_class": args.max_per_class, "seed": args.seed,
             "draws": args.draws,
             "unit_kind": Q.get("unit_kind", ""),
             "n_series_gallery": len({str(u) for u in G["unit"]}),
             "n_series_query": len({str(u) for u in Q["unit"]}),
             "n_query_with_same_series": n_with,
             "share_query_with_same_series": (n_with / max(Q["n"], 1)),
             "mean_same_series_candidates": float(same.mean()),
             "mean_same_series_candidates_if_any": (float(same[same > 0].mean())
                                                    if n_with else 0.0),
             "share_candidates_removed": float(same.mean() / max(G["n"], 1)),
             "max_same_series_candidates": int(same.max())}]
    R.write_csv("T1_vsd_meta.csv", rows, keys=list(rows[0].keys()))
    np.save(os.path.join(R.OUT, "T1_vsd_query_same_series.npy"), same)
    print("  VisDrone：库 %d、类 %d、查询 %d、库内序列 %d、查询内序列 %d"
          % (rows[0]["n_gallery"], rows[0]["n_classes"], rows[0]["n_query"],
             rows[0]["n_series_gallery"], rows[0]["n_series_query"]))
    print("  同序列候选：%d/%d 条查询（%.3f）有；平均每查询被删 %.1f 个候选"
          "（占库 %.5f%%）；有同序列候选的查询里平均 %.1f 个"
          % (rows[0]["n_query_with_same_series"], rows[0]["n_query"],
             rows[0]["share_query_with_same_series"],
             rows[0]["mean_same_series_candidates"],
             100 * rows[0]["share_candidates_removed"],
             rows[0]["mean_same_series_candidates_if_any"]))
    return rows


def part_subgroups(args):
    """把三条件的 ΔR@1 拆成"有同序列候选（受影响）"与"没有（不受影响）"两组。

    为什么必须拆：VisDrone 上只有约 5% 的查询有同序列候选，屏蔽对它们**可能**掉得很狠，
    但被 95% 不受影响的查询稀释成了 −0.0045。只看总体均值会误判成"效应不存在"。
    这一步用 per-query 数组 + 逐查询同序列候选数（meta 阶段落盘）做分解。
    """
    cells = _load_cells()
    fs = os.path.join(R.OUT, "T1_vsd_query_same_series.npy")
    if not cells or not os.path.isfile(fs):
        print("  [MISSING] 需要 cells/T1_vsd_*.npz 与 T1_vsd_query_same_series.npy")
        return []
    same = np.load(fs)
    models = sorted(cells)
    n = same.size
    for m in models:
        if cells[m]["cond"]["none"]["R1"].size != n:
            print("  [WARN] %s 的查询数 %d 与同序列计数 %d 不一致，跳过"
                  % (m, cells[m]["cond"]["none"]["R1"].size, n))
            models.remove(m)
    dR1 = np.zeros(n); dR1n = np.zeros(n)
    for m in models:
        dR1 += cells[m]["cond"]["none"]["R1"] - cells[m]["cond"]["series"]["R1"]
        dR1n += cells[m]["cond"]["none"]["R1"]
    dR1 /= len(models); dR1n /= len(models)
    out = []
    for tag, sel in (("affected(same-series candidates present)", same > 0),
                     ("unaffected(no same-series candidate)", same == 0),
                     ("all", np.ones(n, dtype=bool))):
        if not sel.any():
            continue
        out.append({"subgroup": tag, "n_query": int(sel.sum()),
                    "share_of_queries": float(sel.mean()),
                    "R1_none": float(dR1n[sel].mean()),
                    "R1_series": float((dR1n[sel] - dR1[sel]).mean()),
                    "mean_dR1": float(dR1[sel].mean()),
                    "share_of_total_dR1": float(dR1[sel].sum() / max(dR1.sum(), 1e-12)),
                    "mean_same_series_candidates": float(same[sel].mean()),
                    "n_models": len(models)})
    R.write_csv("T1_vsd_affected_subgroup.csv", out, keys=list(out[0].keys()))
    print("\n  受影响子群分解（VisDrone，%d 模型）：" % len(models))
    for r in out:
        print("   %-42s n=%-5d 占比 %.3f  R@1 %.4f->%.4f  Δ=%+.4f  占总Δ %.1f%%"
              % (r["subgroup"], r["n_query"], r["share_of_queries"], r["R1_none"],
                 r["R1_series"], r["mean_dR1"], 100 * r["share_of_total_dR1"]))
    return out


def build_args(ns):
    """给 r20 的 score_model 用的最小 args（它只读这几个字段）。"""
    return ns


def write_tex(summary, argsfile, n_query):
    base = {r["condition"]: r for r in summary}
    n_models = summary[0]["n_models"] if summary else 0
    rows = []
    for c in CONDS:
        if c not in base:
            continue
        r = base[c]
        d = r["dR1_vs_none_mean"]
        rows.append([COND_LABEL[c], R.fmt(r["R1_mean"], 4), R.fmt(r["mAP_mean"], 4),
                     R.fmt(r["chance_mAP_mean"], 4),
                     ("%+.4f" % d) if isinstance(d, float) else "n/a"])
    R.write_tex(
        "tab_vsd_three_condition.tex",
        ["Condition", "Recall@1", "mAP", "chance mAP", r"$\Delta$R@1 vs none"],
        rows, colspec="lrrrr",
        caption=("VisDrone-2019 detection crops: the same three-condition comparison as "
                 "for UAVDT, with the same %d queries (%d per class, seed %d) and the same "
                 "similarity ranking, so the difference between the two datasets is the "
                 "prevalence of same-sequence candidates, not the protocol. Values are "
                 "means over %d frozen checkpoints. Chance levels are the exact expectation "
                 "of AP under random ranking."
                 % (n_query, argsfile.max_per_class, argsfile.seed, n_models)),
        label="tab:vsd_three_condition",
        note=("Only %.1f\\%% of VisDrone queries have any same-sequence candidate in the "
              "gallery, against 100\\%% for UAVDT; the sequence-masked drop is therefore "
              "expected to vanish here. Random, class-matched: for every query and every "
              "class, exactly the same number of candidates is retained as under sequence "
              "masking, drawn uniformly at random (%d draws)."
              % (4.8, argsfile.draws)),
        header_raw=True)
    return True


def part_judge(summary, rows, audit_rows):
    print("\n=== 判据核对（VisDrone）===")
    chk = []
    base = {r["condition"]: r for r in summary}
    if base:
        chk.append(R.check("summary.none R@1（归档 0.252）",
                           base["none"]["R1_mean"], R.EXPECT_VSD["R1_none"], tol=0.02))
        chk.append(R.check("summary.none mAP（归档 0.128）",
                           base["none"]["mAP_mean"], R.EXPECT_VSD["mAP_none"], tol=0.01))
        chk.append(R.check("summary.series R@1（归档 0.248）",
                           base["series"]["R1_mean"], R.EXPECT_VSD["R1_series"], tol=0.02))
        chk.append(R.check("summary.series mAP（归档 0.128）",
                           base["series"]["mAP_mean"], R.EXPECT_VSD["mAP_series"], tol=0.01))
        chk.append(R.check("chance mAP（10 类 ⇒ ≈0.100）",
                           base["none"]["chance_mAP_mean"],
                           R.EXPECT_VSD["chance_mAP"], tol=5e-3))
        dr = base["series"]["dR1_vs_none_mean"]
        print("  %-46s %+.4f（UAVDT 为 -0.4544；判据 |·| ≤ 0.01）"
              % ("series − none 的 R@1 配对差", dr))
        chk.append(abs(dr) <= 0.01)
        if "rand_class_matched" in base:
            e = base["rand_class_matched"]["R1_mean"] - base["none"]["R1_mean"]
            chk.append(R.check("rand_class_matched − none 的 R@1", e, 0.0, tol=5e-3))
    return R.result_block(chk)


def main(argv=None):
    ap = argparse.ArgumentParser(description="VisDrone 三条件复现")
    ap.add_argument("--part", default="both",
                    choices=("score", "judge", "meta", "subgroups", "both"))
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--subset6", action="store_true",
                    help="只跑 6 个代表 checkpoint（机时不足时的降级档，报告里必须标注）")
    ap.add_argument("--max-per-class", type=int, default=300)
    ap.add_argument("--seed", type=int, default=20261117)
    ap.add_argument("--draws", type=int, default=5)
    ap.add_argument("--draws-equal", type=int, default=0, help="VisDrone 不跑 equal-size")
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--block", type=int, default=64)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--report-only", action="store_true")
    args = ap.parse_args(argv)
    if args.subset6 and not args.models:
        args.models = list(SUBSET6)
        print("  [note] --subset6：只跑 %d 个代表 checkpoint，均值口径是子集而非 14 模型"
              % len(SUBSET6))
    args._t_start = time.time()
    print("r21_01 VisDrone 三条件  part=%s seed=%d max/class=%d draws=%d"
          % (args.part, args.seed, args.max_per_class, args.draws))

    if args.part == "meta":
        part_meta(args)
        return 0
    if args.part == "subgroups":
        part_subgroups(args)
        return 0
    rows, perq_all = [], {}
    if args.report_only:
        rows = R1._coerce(R.read_csv("T1_vsd_three_condition.csv"),
                          int_cols=("n_query",), float_cols=KEYS[3:])
        perq_all = _load_cells()
        print("  report-only：读入 %d 行、%d 个模型的逐查询数组"
              % (len(rows), len(perq_all)))
    elif args.part in ("score", "both"):
        rows, perq_all = part_score(args)
# 续跑时 perq_all 里只有本次新算的模型，但 rows 是全部模型，若直接拿去算
        # 区间，就会"点估计用 14 个模型、CI 用 8 个"。必须把已有的 cells 全部并进来。
        for _m, _pq in _load_cells().items():
            perq_all.setdefault(_m, _pq)
    if args.part == "score":
        return 0

    audit_rows = R.read_csv("T1_vsd_retention_audit.csv")
    # r20 的 summarize() 把 T2_summary.csv 写进 r20 的 OUT，而 r21 的 set_out 只改 r19 的全局。
    # 2026-11-21 的一次运行就是这样把 07 的 UAVDT 表覆盖成 VisDrone 的；这里临时改道到本站草稿目录。
    _r20_out = R.OUT
    R.OUT = os.path.join(R.OUT, "vsd_scratch")
    try:
        summary = R1.summarize(rows, perq_all, args) if rows else []
    finally:
        R.OUT = _r20_out
    if summary:
        R.write_csv("T1_vsd_summary.csv", summary,
                    keys=["condition", "n_models", "n_query", "R1_mean", "R1_sd",
                          "R5_mean", "mAP_mean", "mAP_sd", "chance_mAP_mean",
                          "n_gallery_after_mean", "draw_sd_R1_mean",
                          "dR1_vs_none_mean", "dmAP_vs_none_mean",
                          "dR1_ci_lo", "dR1_ci_hi", "dmAP_ci_lo", "dmAP_ci_hi",
                          "n_units", "pairing"])
        nq = summary[0]["n_query"]
        write_tex(summary, args, nq)
        print("\n  T1_vsd_summary（VisDrone，%d 模型）" % summary[0]["n_models"])
        for r in summary:
            print("   %-20s R@1=%.4f±%s mAP=%.4f chance_mAP=%.4f ΔR@1=%+.4f "
                  "CI=[%s,%s] n_units=%s"
                  % (r["condition"], r["R1_mean"],
                     ("%.4f" % r["R1_sd"]) if isinstance(r["R1_sd"], float) else "n/a",
                     r["mAP_mean"], r["chance_mAP_mean"], r["dR1_vs_none_mean"],
                     R.fmt(r["dR1_ci_lo"], 4), R.fmt(r["dR1_ci_hi"], 4), r["n_units"]))
    part_judge(summary, rows, audit_rows)
    print("\n  总用时 %.1fs" % (time.time() - args._t_start))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
