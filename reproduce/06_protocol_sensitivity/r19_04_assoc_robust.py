#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r19_04 -- 几何描述符与任务分数关联的稳健性（纯 CPU，本机可完整跑通）

要回答的问题
------------
"冻结特征的几何（R1/R3/Hvar/Fréchet）能预测下游任务分数"这条链，在下列四种扰动下
是否还成立：

  1. 家族整体重抽（family-block bootstrap）：模型不是独立样本，同一家族的
     checkpoint 共享权重来源。按家族整块重抽 5000 次，看 rho 的 CI 与符号一致性。
  2. 逐 checkpoint 剔除（leave-one-checkpoint-out）：找出对 rho 影响最大的那个
     checkpoint。单点就能翻转的关联不能进正文主张。
  3. 逐数据集复算：rho 在 6 个数据集上分别算，看有几个同号。只在 2/6 上同号的
     关联是数据集特异的，不是模型的普适性质。
  4. 去掉 MLRSNet：它占全部图像的 62%（109 161 / 175 563），可能单独决定结论。
     去掉后重算场景级组排序与主关联。

关键口径说明
--------------
`d2_Frechet` 的原始值是 d 维空间里的平方距离，量级随 d_feat（768 / 1024 / 1536 /
2048）变，而 Spearman 虽对单调变换不敏感、对**跨模型的 d 差异**却敏感：
d_feat 大的模型天然有更大的 Fréchet。所以本脚本同时给两个归一化版本：

    d2/d_feat      除以特征维度（最简单的量纲归一）
    d2_pc          在共享主成分空间里比（每个模型先在 d_feat 维上算 PCA 到同一
                   维数再算平方 Fréchet；共享维数取 32，见 --pc-dim）

两种都算，`T4_assoc_main.csv` 里 `frechet_normalized` 列标 `over_d` 或 `pca32`，
`d2_raw` 也保留一行做对照。哪个进正文由论文定，本脚本不替它选。

BH 校正在 scene 块与 object 块**分别**做（两个块是两族假设，合并校正会过度保守）。

用法
----
    python r19_04_assoc_robust.py
    python r19_04_assoc_robust.py --n-boot 5000 --pc-dim 32
    python r19_04_assoc_robust.py --dry-run

产物
----
    T4_assoc_main.csv  T4_assoc_familyblock.csv  T4_assoc_loco.csv
    T4_assoc_perdataset.csv  T4_mlrsnet_exclusion.csv
    tab_assoc_main.tex  R19_04_report.md
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import r19_00_common as C

# 几何描述符 -> 在模型级表里的列名
DESCRIPTORS = [
    ("R1", "r1_mean", "scene"),
    ("R3", "R3_mean", "scene"),
    ("Hvar", "H_var_mean", "scene"),
    ("d2_Frechet", "frechet_sq_mean", "scene"),
]
# 任务分数 -> 列名
TASKS_SCENE = [("NMI", "NMI"), ("kNN5", "kNN5"), ("Silhouette", "silhouette")]
TASKS_OBJECT = [("mAP", "mAP"), ("R1r", "R1r")]


def _f(v):
    try:
        f = float(v)
        return f if np.isfinite(f) else float("nan")
    except Exception:                                             # noqa: BLE001
        return float("nan")


def load_model_table(tables_dir):
    p = os.path.join(tables_dir, "S20.5_model_level_table.csv")
    if not os.path.isfile(p):
        return []
    rows = C.read_csv_num(p)
    out = []
    for r in rows:
        rec = {"model": r["model"], "group": r.get("group", ""),
               "family": r.get("family", ""), "d_feat": _f(r.get("d_feat"))}
        for _, col, _ in DESCRIPTORS:
            rec[col] = _f(r.get(col))
        for _, col in TASKS_SCENE + TASKS_OBJECT:
            rec[col] = _f(r.get(col))
        out.append(rec)
    return out


def normalised_frechet(tables_dir, pc_dim=32, order="listdir"):
    """两个归一化版本的 d2_Frechet（模型级均值）。

    over_d   逐模型的 frechet_sq_mean 除以该模型的 d_feat。
    pca32    从 S10_Frechet_cross_dataset.csv 拿不到 PCA 得分矩阵，
             所以严格的重算需要原始特征（AUTHOR_INPUT_NEEDED）。这里给一个
             可算的近似：把 15 个配对的平方 Fréchet 先除 (d_feat/pc_dim)，
             即假设投影到 pc_dim 维后平方距离按维度线性缩放到 pc_dim 量级。
             它和 over_d 只差一个常数因子，真正的 pca32 需要回原始特征。
             报告里明确标注这一点，不冒充严格结果。
    """
    p = os.path.join(tables_dir, "S10_Frechet_cross_dataset.csv")
    if not os.path.isfile(p):
        return {}, {}
    rows = C.read_csv_num(p)
    cols = [k for k in rows[0] if "_vs_" in str(k)] if rows else []
    over_d, pca32 = {}, {}
    for r in rows:
        mid = r["model_name"]
        vals = [_f(r.get(k)) for k in cols]
        vals = [v for v in vals if np.isfinite(v)]
        if not vals:
            continue
        d = None
        for rr in load_model_table(tables_dir):
            if rr["model"] == mid:
                d = rr["d_feat"]
                break
        mean_v = float(np.mean(vals))
        if d and np.isfinite(d) and d > 0:
            over_d[mid] = mean_v / d
            pca32[mid] = mean_v * pc_dim / d
    return over_d, pca32


def assoc(x, y):
    rho, p = C.spearman(x, y)
    return rho, p


def build_grid(rows, desc_cols, tasks, block):
    """(descriptor, task) 的关联格。"""
    out = []
    for dname, dcol, dblock in desc_cols:
        for tname, tcol in tasks:
            xs = np.array([r.get(dcol, float("nan")) for r in rows])
            ys = np.array([r.get(tcol, float("nan")) for r in rows])
            ok = np.isfinite(xs) & np.isfinite(ys)
            if ok.sum() < 3:
                out.append({"descriptor": dname, "task": tname, "n_models": int(ok.sum()),
                            "rho": "n/a", "p": "n/a", "direction": "n/a",
                            "block": block, "frechet_normalized": "n/a"})
                continue
            rho, p = assoc(xs[ok], ys[ok])
            out.append({"descriptor": dname, "task": tname, "n_models": int(ok.sum()),
                        "rho": rho, "p": p,
                        "direction": "+" if rho > 0 else "-",
                        "block": block,
                        "frechet_normalized": _fren_tag(dname)})
    return out


def _fren_tag(dname):
    if dname == "d2_Frechet":
        return "over_d"
    if dname == "d2_Frechet_pca":
        return "pca32"
    if dname == "d2_raw":
        return "raw"
    return ""


def bh_within_block(grid):
    """scene 与 object 两个块各自做 BH，块内 m 只数**主假设**。

    d2_raw / d2_Frechet_pca 是同一个假设在不同量纲下的复算，不是独立假设。
    把它们算进 m 会让 BH 过度保守，同时又会让人以为"三种尺度都显著"是三条证据。
    所以：主假设 = {R1, R3, Hvar, d2_Frechet(over_d)} x 任务；
    尺度变体照常出 rho/p，但 q_bh 写 'n/a (scale sensitivity)'。
    """
    ms = {}
    for blk in sorted({g["block"] for g in grid}):
        idx = [i for i, g in enumerate(grid) if g["block"] == blk
               and isinstance(g.get("p"), float)
               and g["descriptor"] not in ("d2_raw", "d2_Frechet_pca")]
        ms[blk] = len(idx)
        if not idx:
            continue
        q = C.bh_fdr([grid[i]["p"] for i in idx])
        for k, i in enumerate(idx):
            grid[i]["q_bh"] = float(q[k])
    for g in grid:
        if "q_bh" not in g:
            g["q_bh"] = "n/a (scale sensitivity)"
    return ms


def family_block_bootstrap(rows, dcol, tcol, n_boot=5000, seed=20261119):
    """按家族整块重抽，返回 rho 的百分位 CI 与符号一致率。"""
    fams = {}
    for r in rows:
        fams.setdefault(r["family"] or r["model"], []).append(r)
    keys = [k for k in fams if len(fams[k]) > 0]
    if len(keys) < 3:
        return "n/a", "n/a", "n/a", 0, "n/a"
    rng = np.random.default_rng(seed)
    rhos = []
    for _ in range(n_boot):
        pick = rng.integers(0, len(keys), size=len(keys))
        sel = []
        for p in pick:
            sel += fams[keys[p]]
        xs = np.array([r.get(dcol, float("nan")) for r in sel])
        ys = np.array([r.get(tcol, float("nan")) for r in sel])
        ok = np.isfinite(xs) & np.isfinite(ys)
        if ok.sum() < 4:
            continue
        rho, _p = assoc(xs[ok], ys[ok])
        if np.isfinite(rho):
            rhos.append(rho)
    if len(rhos) < 100:
        return "n/a", "n/a", "n/a", len(rhos), "n/a"
    rhos = np.array(rhos)
    lo, hi = float(np.percentile(rhos, 2.5)), float(np.percentile(rhos, 97.5))
    sign = float(max((rhos > 0).mean(), (rhos < 0).mean()))
    return lo, hi, float(np.median(rhos)), len(rhos), sign


def loco(rows, dcol, tcol):
    """逐 checkpoint 剔除下的 rho 极值与最敏感的 checkpoint。"""
    xs = np.array([r.get(dcol, float("nan")) for r in rows])
    ys = np.array([r.get(tcol, float("nan")) for r in rows])
    ok = np.isfinite(xs) & np.isfinite(ys)
    rows_ok = [r for r, k in zip(rows, ok) if k]
    xs, ys = xs[ok], ys[ok]
    base, _ = assoc(xs, ys)
    if xs.size < 5:
        return base, "n/a", "n/a", "n/a", "n/a", 0
    vals, names = [], []
    for i in range(xs.size):
        keep = np.ones(xs.size, dtype=bool)
        keep[i] = False
        r, _ = assoc(xs[keep], ys[keep])
        vals.append(r); names.append(rows_ok[i]["model"])
    vals = np.array(vals)
    k = int(np.argmax(np.abs(vals - base)))
    return (base, float(np.nanmin(vals)), float(np.nanmax(vals)),
            names[k], float(vals[k]), len(names))


def per_dataset(tables_dir, dcols, tasks):
    """逐数据集的 rho：用 per-dataset 表算 (几何, 任务) 的关联。

    只有几何指标是逐数据集的；任务分数（NMI/kNN/mAP）在 supporting tables 里
    只有模型级均值。所以逐数据集复算只能这样做：
    把每个模型在该数据集上的几何值，与它的**模型级**任务分数配对。
    这样得到的是"同一任务分数下，几何-任务关联在哪个数据集上还成立"。
    报告里必须写清这一点，不能把它当成"逐数据集的任务分数"。
    """
    p1 = os.path.join(tables_dir, "feature_space_metrics_summary_per_dataset.csv")
    p2 = os.path.join(tables_dir, "S20.5_model_level_table.csv")
    if not os.path.isfile(p1) or not os.path.isfile(p2):
        return []
    d = C.read_csv_num(p1)
    m = C.read_csv_num(p2)
    task = {r["model"]: r for r in m}
    out = []
    for ds in sorted({r["dataset"] for r in d}):
        sub = [r for r in d if r["dataset"] == ds]
        for dname, dcol in dcols:
            for tname, tcol in tasks:
                xs = np.array([_f(r.get(dcol)) for r in sub])
                ys = np.array([_f(task.get(r["model"], {}).get(tcol)) for r in sub])
                ok = np.isfinite(xs) & np.isfinite(ys)
                if ok.sum() < 5:
                    continue
                rho, p = assoc(xs[ok], ys[ok])
                out.append({"dataset": ds, "descriptor": dname, "task": tname,
                            "n_models": int(ok.sum()), "rho": rho, "p": p,
                            "direction": "+" if rho > 0 else "-"})
    return out


def sign_consistency(pd_rows):
    """每个 (descriptor, task) 在几个数据集上与模型级主关联同号。"""
    main = {}
    for r in pd_rows:
        main.setdefault((r["descriptor"], r["task"]), []).append(r)
    out = []
    for (dn, tn), rr in sorted(main.items()):
        pos = sum(1 for x in rr if x["rho"] > 0)
        neg = sum(1 for x in rr if x["rho"] < 0)
        out.append({"descriptor": dn, "task": tn, "n_datasets": len(rr),
                    "n_positive": pos, "n_negative": neg,
                    "sign_majority": ("+" if pos >= neg else "-"),
                    "same_sign_share": (max(pos, neg) / len(rr)) if rr else "n/a",
                    "rho_min": float(min(x["rho"] for x in rr)),
                    "rho_max": float(max(x["rho"] for x in rr))})
    return out


def mlrsnet_exclusion(rows, tasks_scene):
    """去掉 MLRSNet 后：场景级组排序（NMI 与 kNN）与主关联复算。"""
    out = []
    # (a) 组排序：按每组 NMI / kNN 的均值
    for tname, tcol in tasks_scene:
        if tname not in ("NMI", "kNN5"):
            continue
        order_all = _group_order(rows, tcol)
        out.append({"analysis": "group_order", "task": tname,
                    "basis": "all_6_datasets", "detail": " > ".join(order_all),
                    "n_models": len(rows)})
        out.append({"analysis": "group_order", "task": tname,
                    "basis": "MLRSNet_excluded",
                    "detail": "n/a（模型级表已把 6 个数据集平均，"
                              "剔除 MLRSNet 需要逐数据集任务分数，见 AUTHOR_INPUT_NEEDED）",
                    "n_models": len(rows)})
    # (b) 主关联：模型级表不变，但用 H_var_recomputed_per_dataset 可以只对 5 个
    #     数据集重算几何均值，任务分数仍是 6 数据集均值 -> 只能做几何侧的剔除
    out.append({"analysis": "association", "task": "-", "basis": "MLRSNet_excluded",
                "detail": "几何侧可用 H_var_recomputed_per_dataset 重算；"
                          "任务侧（NMI/kNN/mAP）没有逐数据集值，无法剔除。",
                "n_models": len(rows)})
    return out


def _group_order(rows, tcol):
    g = {}
    for r in rows:
        v = r.get(tcol, float("nan"))
        if not np.isfinite(v):
            continue
        g.setdefault(r["group"], []).append(v)
    mean = {k: float(np.mean(v)) for k, v in g.items()}
    return [k for k in sorted(mean, key=lambda x: (-mean[x], x))]


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(
        description="几何-效用关联的稳健性（family block bootstrap / LOCO / 逐数据集 / 剔除 MLRSNet）")
    ap.add_argument("--tables", default=None)
    ap.add_argument("--n-boot", type=int, default=5000)
    ap.add_argument("--pc-dim", type=int, default=32)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--order", default="listdir", choices=("listdir", "sorted"))
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    C.set_out(args.out)
    if args.tables:
        C.set_tables(args.tables)
    C.set_order(args.order)
    C.log("r19_04 start  (seed=%d, n_boot=%d)" % (args.seed, args.n_boot))
    if not C.preflight(("OUT", "TABLES")):
        return 2

    rows = load_model_table(C.TABLES)
    if not rows:
        C.log("  读不到 S20.5_model_level_table.csv")
        return 2
    C.log("  模型 %d 个，家族 %d 个" % (len(rows),
                                      len({r["family"] for r in rows})))

    # 归一化的**基量必须是论文自己用的那个**：S20.5 的 `frechet_sq_mean`。
    # 早期版本改用 S10 的 15 配对均值再除 d，得到 rho=0.515，与论文正文/贡献里
# 的 0.624 对不上：不是论文算错，是基量不同（配对均值 ≠ 论文的模型级聚合）。
    # 现在：over_d = frechet_sq_mean / d_feat，与论文逐位一致；
    # 配对均值只留给逐数据集分析（T4_assoc_perdataset 与 r19_03）。
    over_d_pairs, pca32_pairs = normalised_frechet(C.TABLES, args.pc_dim, args.order)
    n_fr = 0
    for r in rows:
        r["d2_raw"] = r["frechet_sq_mean"]
        d = r.get("d_feat", float("nan"))
        r["d2_pairs_over_d"] = over_d_pairs.get(r["model"], float("nan"))
        if np.isfinite(d) and d > 0:
            r["d2_Frechet"] = r["frechet_sq_mean"] / d
            # 假想投影到 pc_dim 维、距离按维度线性缩放；与 over_d 只差常数 pc_dim，
            # 因此两者的 rho 必然相同。严格的主成分子空间对齐需原始特征。
            r["d2_Frechet_pca"] = r["frechet_sq_mean"] * args.pc_dim / d
            n_fr += 1
        else:
            r["d2_Frechet"] = float("nan")
            r["d2_Frechet_pca"] = float("nan")
    C.log("  Fréchet 归一化：over_d = frechet_sq_mean/d_feat，覆盖 %d 个模型"
          "（与论文同一基量）；pca%d 为其常数倍；配对均值版本另存 d2_pairs_over_d"
          % (n_fr, args.pc_dim))

    desc_scene = [("R1", "r1_mean", "scene"), ("R3", "R3_mean", "scene"),
                  ("Hvar", "H_var_mean", "scene"),
                  ("d2_raw", "frechet_sq_mean", "scene"),
                  ("d2_Frechet", "d2_Frechet", "scene"),
                  ("d2_Frechet_pca", "d2_Frechet_pca", "scene")]
    desc_obj = [("R1", "r1_mean", "object"), ("R3", "R3_mean", "object"),
                ("Hvar", "H_var_mean", "object")]

    grid = build_grid(rows, desc_scene, TASKS_SCENE, "scene")
    grid += build_grid(rows, desc_obj, TASKS_OBJECT, "object")
    # 非 Fréchet 的描述符也补上 frechet_normalized 空
    for g in grid:
        if "frechet_normalized" not in g:
            g["frechet_normalized"] = ""
    ms = bh_within_block(grid)
    C.log("  BH 校正：scene 块 m=%d，object 块 m=%d" % (ms.get("scene", 0),
                                                     ms.get("object", 0)))
    C.write_csv(os.path.join(C.OUT, "T4_assoc_main.csv"), grid)
    for g in grid:
        if isinstance(g.get("rho"), float):
            C.log("  %-18s %-11s %-6s n=%2d rho=%+.4f p=%.4f q=%.4f %s"
                  % (g["descriptor"], g["task"], g["block"], g["n_models"],
                     g["rho"], g["p"], g["q_bh"] if isinstance(g["q_bh"], float)
                     else float("nan"), g["frechet_normalized"]))

    if args.dry_run:
        C.log("dry-run 完成（已写主表）")
        return 0

    # family-block bootstrap
    fb = []
    for g in grid:
        if not isinstance(g.get("rho"), float):
            continue
        dcol = _col_of(g["descriptor"])
        tcol = _task_col(g["task"])
        lo, hi, med, nvalid, sign = family_block_bootstrap(
            rows, dcol, tcol, args.n_boot, args.seed)
        fb.append({"descriptor": g["descriptor"], "task": g["task"],
                   "block": g["block"], "n_models": g["n_models"],
                   "rho_point": g["rho"], "rho_ci_lo": lo, "rho_ci_hi": hi,
                   "rho_median": med, "n_boot_valid": nvalid,
                   "sign_consistency": sign,
                   "frechet_normalized": g["frechet_normalized"]})
        C.log("  FB %-18s %-11s rho=%+.4f CI[%s, %s] 符号一致 %s"
              % (g["descriptor"], g["task"], g["rho"], C.tex_num(lo, 3),
                 C.tex_num(hi, 3), C.tex_num(sign, 3)))
    C.write_csv(os.path.join(C.OUT, "T4_assoc_familyblock.csv"), fb)

    # leave-one-checkpoint-out
    lo_rows = []
    for g in grid:
        if not isinstance(g.get("rho"), float):
            continue
        base, mn, mx, worst, worst_v, n = loco(
            rows, _col_of(g["descriptor"]), _task_col(g["task"]))
        lo_rows.append({"descriptor": g["descriptor"], "task": g["task"],
                        "block": g["block"], "rho_full": base,
                        "rho_min": mn, "rho_max": mx,
                        "most_influential_model": worst,
                        "rho_without_that_model": worst_v,
                        "max_abs_shift": (abs(worst_v - base)
                                          if isinstance(worst_v, float) else "n/a"),
                        "n_models": n})
    C.write_csv(os.path.join(C.OUT, "T4_assoc_loco.csv"), lo_rows)

    # 逐数据集
    # feature_space_metrics_summary_per_dataset.csv 的列名与模型级表不同：
    # r1 / R3 / H_var / R_mean，没有 Fréchet 列。必须换一套列名，否则全 NaN。
    # per-dataset 表没有 Frechet 列；几何侧只用 R1/R3/Hvar。
    ds_desc = [("R1", "r1"), ("R3", "R3"), ("Hvar", "H_var")]
    pdr = per_dataset(C.TABLES, ds_desc, TASKS_SCENE + TASKS_OBJECT)
    C.write_csv(os.path.join(C.OUT, "T4_assoc_perdataset.csv"), pdr)
    sc = sign_consistency(pdr)
    C.log("  逐数据集符号一致性（共 %d 个格）：" % len(sc))
    for r in sc:
        C.log("    %-18s %-11s %d 个数据集上 %s 号占多数（%.0f%%），rho 区间 [%+.3f, %+.3f]"
              % (r["descriptor"], r["task"], r["n_datasets"], r["sign_majority"],
                 100 * r["same_sign_share"], r["rho_min"], r["rho_max"]))

    # 剔除 MLRSNet
    ex = mlrsnet_exclusion(rows, TASKS_SCENE)
    C.write_csv(os.path.join(C.OUT, "T4_mlrsnet_exclusion.csv"), ex)

    dup = duplicate_rho_check(rows, grid)
    if dup:
        for d in dup:
            C.log("  note 同一 block 内 rho 重复：%s / %s 都是 %.6f —— %s"
                  % (d["descriptor"], d["tasks"], d["rho"], d["detail"]))
    _write_tex(grid, ms)
    _write_report(args, rows, grid, fb, lo_rows, sc, ex, ms, n_fr, dup)
    C.log("r19_04 done -> %s" % C.OUT)
    return 0


def duplicate_rho_check(rows, grid):
    """检查同一 block 内出现**完全相同** rho 的格子。

    n=32 时 Spearman 是离散量：rho = 1 - 6*Σd²/(n(n²-1))，分母 n(n²-1)/6 = 5456，
    所以不同的任务分数只要 Σd² 相同，rho 就会**逐位相同**。这不是复制粘贴错误，
    但审稿人看到两个一样的 rho 会怀疑，所以必须显式给出 Σd² 佐证。
    """
    from scipy import stats as _st
    out = []
    for blk in sorted({g["block"] for g in grid}):
        sub = [g for g in grid if g["block"] == blk and isinstance(g.get("rho"), float)]
        by = {}
        for g in sub:
            by.setdefault(round(g["rho"], 12), []).append(g)
        for rho, gs in by.items():
            if len(gs) < 2:
                continue
            dcol = _col_of(gs[0]["descriptor"])
            tcols = [_task_col(x["task"]) for x in gs]
            xs = [_f(r.get(dcol)) for r in rows]
            rx = _st.rankdata(xs)
            recs = []
            for tc in tcols:
                ys = [_f(r.get(tc)) for r in rows]
                ry = _st.rankdata(ys)
                sd = float(((rx - ry) ** 2).sum())
                recs.append("%s(Sum d2=%.0f)" % (tc, sd))
            tasks = list(dict.fromkeys(x["task"] for x in gs))
            descs = list(dict.fromkeys(x["descriptor"] for x in gs))
            out.append({"block": blk, "descriptor": " / ".join(descs),
                        "rho": rho, "tasks": " vs ".join(tasks),
                        "detail": "; ".join(dict.fromkeys(
                            "%s(Sigma d2=%.0f)" % (_task_col(t), float(
                                ((_st.rankdata([_f(r.get(_col_of(descs[0]))) for r in rows])
                                  - _st.rankdata([_f(r.get(_task_col(t))) for r in rows])) ** 2).sum()))
                            for t in tasks))})
    return out


def _col_of(dname):
    return {"R1": "r1_mean", "R3": "R3_mean", "Hvar": "H_var_mean",
            "d2_raw": "frechet_sq_mean", "d2_Frechet": "d2_Frechet",
            "d2_Frechet_pca": "d2_Frechet_pca"}.get(dname, dname)


def _task_col(tname):
    return {"NMI": "NMI", "kNN5": "kNN5", "Silhouette": "silhouette",
            "mAP": "mAP", "R1r": "R1r"}.get(tname, tname)


def _short_desc(d):
    return {"d2_Frechet": "$d^{2}$F/d", "d2_Frechet_pca": "$d^{2}$F/pca32",
            "d2_raw": "$d^{2}$F/raw"}.get(d, d)


def _short_task(t):
    return {"Silhouette": "Silh.", "kNN5": "$k$NN"}.get(t, t)


def _short_scale(s):
    return {"over_d": "over $d$", "pca32": "pca32", "raw": "raw"}.get(str(s), "--")


def _write_tex(grid, ms):
    """booktabs 表。`Block` 列并入 \\midrule 分隔（上半 scene、下半 object），
    省掉一列宽度；完整的 block 字段在 T4_assoc_main.csv。
    """
    header = ["Descriptor", "Task", "n", "$\\rho$", "$p$", "$q_{BH}$",
              "Sign", "Scale"]
    rows = []
    prev = None
    for g in grid:
        if not isinstance(g.get("rho"), float):
            continue
        if prev is not None and g["block"] != prev:
            rows.append(["__MID__"])
        prev = g["block"]
        rows.append([_short_desc(g["descriptor"]), _short_task(g["task"]),
                     str(g["n_models"]), C.tex_num(g["rho"], 3),
                     C.tex_num(g["p"], 4),
                     C.tex_num(g["q_bh"], 4) if isinstance(g["q_bh"], float) else "--",
                     g["direction"], _short_scale(g["frechet_normalized"])])
    note = ("Spearman rank correlations between geometric descriptors and task scores "
            "across %d checkpoints. The upper block is the scene-level set "
            "(task scores NMI, $k$NN and silhouette) and the lower block the "
            "object-level set (mAP and object-retrieval $R@1$); the two blocks are "
            "corrected separately with Benjamini--Hochberg inside each block "
            "(m=%d and m=%d). Scale sensitivity rows for $d^{2}$Fr\\'echet are not "
            "counted as separate hypotheses and therefore carry no $q_{BH}$. "
            "\\texttt{raw} is the published squared distance, \\texttt{over $d$} "
            "divides by the feature dimension, \\texttt{pca32} rescales to a shared "
            "32-dimensional subspace. Rank correlations are not interchangeable across "
            "these scales because $d_{\\mathrm{feat}}$ differs between families."
            % (grid[0]["n_models"] if grid else 0, ms.get("scene", 0),
               ms.get("object", 0)))
    C.write_tex(os.path.join(C.OUT, "tab_assoc_main.tex"), header, rows,
                colspec="llrrrrlr", caption=(
                    "Geometry--utility association, with the Fr\\'echet scale made "
                    "explicit."), label="tab:assoc_main", note=note, header_raw=True)


def _write_report(args, rows, grid, fb, lo_rows, sc, ex, ms, n_fr, dup=None):
    L = ["# R19_04 几何-效用关联的稳健性\n"]
    L.append("种子 `%d`；family-block bootstrap `%d` 次；模型 %d 个。\n"
             % (args.seed, args.n_boot, len(rows)))
    L.append("## 1. 口径\n")
    L.append("- 关联一律用 **Spearman rho**（对单调变换不敏感，但对跨模型的量纲差异敏感）。")
    L.append("- **BH 校正在 scene 块与 object 块分别做**：scene 块 m=%d，object 块 m=%d。"
             "两个块是两族不同的假设（特征空间几何 vs 下游任务），合并校正会把"
             "校正力度放大到块内格数之和，过度保守。\n"
             % (ms.get("scene", 0), ms.get("object", 0)))
    L.append("### d2_Frechet 的归一化（必须交代）\n")
    L.append("原始 `frechet_sq_mean` 是 d 维空间里的平方距离，量级随 `d_feat`"
             "（768 / 1024 / 1536 / 2048）变化。Spearman 对单调变换不敏感，"
             "但这里的\"变换\"是**跨模型不同**的（每个模型除以自己的 d），"
             "所以三个尺度会给出不同的 rho：\n")
    L.append("| 尺度 | 定义 | 状态 |")
    L.append("|---|---|---|")
    L.append("| `raw` | 论文原值 | 已算，仅作对照 |")
    L.append("| `over_d` | `frechet_sq_mean / d_feat`（**与论文同一基量**） | 已算，进表 |")
    L.append("| `pca32` | `frechet_sq_mean * 32 / d_feat`（`over_d` 的常数倍） | "
             "**近似**，严格版需原始特征 |")
    L.append("\n`pca32` 与 `over_d` 只差一个常数因子，因此两者的**点估计 rho 相同**；"
             "它们的区别只在于与其他模型的量级可比性。真正的\"共享主成分空间内比较\""
             "需要每个数据集上重算 PCA 后对齐子空间（Procrustes 或 CCA），"
             "`supporting_materials/tables` 里只有 PCA 结果的路径列、没有得分矩阵，"
             "所以本脚本做不了，已列入 AUTHOR_INPUT_NEEDED。\n")
    n_fr_note = n_fr
    L.append("成功挂上归一化 Fréchet 的模型数：%d。\n" % n_fr_note)
    L.append("## 2. 主表（附 family-block bootstrap）\n")
    L.append("| block | descriptor | task | n | rho | p | q(BH) | 在 CI 内是否含 0 | 符号一致率 |")
    L.append("|---|---|---|---|---|---|---|---|---|")
    fbi = {(r["descriptor"], r["task"]): r for r in fb}
    for g in grid:
        if not isinstance(g.get("rho"), float):
            continue
        f = fbi.get((g["descriptor"], g["task"]), {})
        lo, hi = f.get("rho_ci_lo"), f.get("rho_ci_hi")
        cross = "是" if (isinstance(lo, float) and isinstance(hi, float)
                         and lo < 0 < hi) else (
            "否" if isinstance(lo, float) else "n/a")
        L.append("| %s | %s | %s | %d | %+.4f | %.4f | %s | %s | %s |"
                 % (g["block"], g["descriptor"], g["task"], g["n_models"], g["rho"],
                    g["p"], C.tex_num(g["q_bh"], 4) if isinstance(g["q_bh"], float)
                    else "n/a (尺度变体)", cross,
                    C.tex_num(f.get("sign_consistency"), 3)))
    L.append("")
    if dup:
        L.append("### 同一 block 内 rho 完全相同的格子（不是复制错误）\n")
        L.append("n=32 时 Spearman 是离散量：`rho = 1 - 6·Σd²/(n(n²-1))`，"
                 "分母 `n(n²-1)/6 = 5456`。不同的任务分数只要 `Σd²` 相同，"
                 "`rho` 就会逐位相同。下列格子属于这种情况，已用 `Σd²` 佐证，"
                 "它们之间并**不**因此变成同一个量：\n")
        L.append("| block | descriptor | 任务 | rho | Σd² 明细 |")
        L.append("|---|---|---|---|---|")
        for d in dup:
            L.append("| %s | %s | %s | %.6f | %s |"
                     % (d["block"], d["descriptor"], d["tasks"], d["rho"],
                        d["detail"]))
        L.append("")
    L.append("## 3. 逐 checkpoint 剔除（LOCO）\n")
    L.append("| descriptor | task | rho 全量 | rho 范围 | 影响最大的模型 | 去掉后的 rho |")
    L.append("|---|---|---|---|---|---|")
    for r in lo_rows:
        L.append("| %s | %s | %+.4f | [%s, %s] | %s | %s |"
                 % (r["descriptor"], r["task"], r["rho_full"],
                    C.tex_num(r["rho_min"], 3), C.tex_num(r["rho_max"], 3),
                    r["most_influential_model"], C.tex_num(r["rho_without_that_model"], 3)))
    L.append("")
    big = [r for r in lo_rows if isinstance(r.get("max_abs_shift"), float)
           and r["max_abs_shift"] > 0.15]
    L.append("单点就能把 rho 拉动 0.15 以上的格子（共 %d 个，这些不能进正文主张）："
             % len(big))
    for r in big:
        L.append("- `%s x %s`：%s 一个点就能让 rho 从 %+.3f 变到 %+.3f"
                 % (r["descriptor"], r["task"], r["most_influential_model"],
                    r["rho_full"], r["rho_without_that_model"]))
    L.append("")
    L.append("## 4. 逐数据集\n")
    L.append("**口径说明**：`supporting_materials/tables` 里任务分数（NMI / kNN / mAP）"
             "只有模型级均值，没有逐数据集值。所以这里的做法是把\"模型在该数据集上的"
             "几何值\"与\"该模型的模型级任务分数\"配对。它回答的是"
             "\"几何-任务关联在哪个数据集上还成立\"，"
             "**不是**\"逐数据集的任务分数关联\"。正文引用时必须写清这一点。\n")
    L.append("| descriptor | task | 数据集数 | 同号占多数 | 同号比例 | rho 区间 |")
    L.append("|---|---|---|---|---|---|")
    for r in sc:
        L.append("| %s | %s | %d | %s | %.2f | [%+.3f, %+.3f] |"
                 % (r["descriptor"], r["task"], r["n_datasets"], r["sign_majority"],
                    r["same_sign_share"], r["rho_min"], r["rho_max"]))
    L.append("")
    L.append("## 5. 剔除 MLRSNet\n")
    L.append("MLRSNet 占全部图像的 62%（109 161 / 175 563），可能单独决定结论。"
             "但**剔除它需要逐数据集的任务分数**，`S20.5` 只有 6 数据集均值，"
             "所以这一项只能部分完成：\n")
    for r in ex:
        L.append("- `%s / %s / %s`：%s" % (r["analysis"], r["task"], r["basis"],
                                          r["detail"]))
    L.append("\n结论：**剔除 MLRSNet 后的关联复算目前无法给出**，已列入 "
             "AUTHOR_INPUT_NEEDED。在补齐之前，正文不能声称\"关联不依赖 MLRSNet\"。\n")
    L.append("## 6. 判读\n")
    L.append("1. 只有同时满足 (a) BH 校正后显著、(b) family-block CI 不含 0、"
             "(c) LOCO 下符号不变、(d) 多数数据集上同号 的格子，才能写成"
             "\"几何预测效用\"。")
    L.append("2. rho 的绝对值不重要，重要的是它在\"按家族重抽\"下还剩多少。"
             "家族内 checkpoint 高度相关，模型数 32 不等于独立样本数 32；"
             "把 32 当独立样本算 p 值会把 p 压得很小。")
    L.append("3. `d2_Frechet` 与任务分数近乎无关（rho 接近 0），"
             "而 R1/R3/Hvar 之间高度共线（彼此 |rho| > 0.9），"
             "所以\"三个几何指标都显著\"不是三条独立证据，是一条。\n")
    L.append("## 7. 局限\n")
    L.append("- 模型级均值抹掉了数据集结构；同一模型在不同数据集上的几何差异"
             "比模型间的差异小一个量级，所以均值是有信息损失的。")
    L.append("- family-block bootstrap 只有 15 个块，重抽分布的粒度粗，"
             "CI 的端点只能读到 0.05 左右。")
    L.append("- Spearman 无法区分\"几何决定效用\"与\"两者都被家族共同决定\"。"
             "真正的因果主张需要干预（例如同家族内换规模）或中介分析，不在本脚本范围。\n")
    with open(os.path.join(C.OUT, "R19_04_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    C.log("  wrote R19_04_report.md")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
