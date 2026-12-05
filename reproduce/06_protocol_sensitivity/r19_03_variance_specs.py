#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r19_03 -- 方差分解的规格敏感性（纯 CPU，本机可完整跑通）

模型
----
    Y_md = beta0 + gamma_d + u_f(m) + v_m + eps_md

    gamma_d  数据集固定效应（6 个数据集，sum-to-zero 约束后只剩 5 个自由参数）
    u_f(m)   真值家族随机效应（对应 S20.5_model_level_table.csv 的 family 列）
    v_m      checkpoint 随机截距（嵌套在家族内）
    eps      残差

REML 估计（固定效应被 profile 掉，似然只由三个方差分量决定）。

四个规格
--------
    S1  仅 13 个**多成员**家族（成员数 >= 2）  -> 30 模型 / 180 观测   [主规格]
    S2  S1 + 仅 GFM                             -> 31 模型 / 186 观测
    S3  S1 + 仅 SatMAEPP                        -> 31 模型 / 186 观测
    S4  全部 15 个家族                          -> 32 模型 / 192 观测   [敏感性]

S2/S3 是**单成员家族**的下界情形：单成员家族里 u_f 与 v_m 完全混淆，
REML 会把方差任意分给其中一个，所以必须与 S1、S4 并列，不能只报 S4。

分母口径（必须写进正文）
------------------------
    var(gamma) = sum_j gamma_j^2 / (D - 1),  D = 6,  gamma 满足 sum_j gamma_j = 0

即**6 个数据集等权**。这是本分析的选择，不是数据的属性：若按观测数加权
（数据集规模从 2 100 到 109 161 张图不等），var(gamma) 会明显不同。
报告里显式写出这一点，并在 `T3_variance_diag.csv` 里同时给出按观测数加权的
替代值 `var_dataset_obsweighted` 供读者判断。

诊断
----
* 零边界：任一分量 < 1e-8 标 ``at_boundary``
* 拟合：最优点目标函数值、梯度无穷范数、X'V^-1 X 的条件数、是否收敛
* 多起点：3 组初值取最优，避免落在边界

用法
----
    python r19_03_variance_specs.py                    # 四个规格 + LOFO
    python r19_03_variance_specs.py --lofo
    python r19_03_variance_specs.py --dry-run
    python r19_03_variance_specs.py --tables "F:/.../supporting_materials/tables"

产物
----
    T3_variance_specs.csv  T3_variance_lofo.csv  T3_variance_diag.csv
    tab_variance_specs.tex R19_03_report.md
"""
from __future__ import annotations

import argparse
import os

import numpy as np

import r19_00_common as C

METRICS = [("R1", "r1"), ("R3", "R3"), ("Hvar", "H_var"),
           ("Rmean", "R_mean"), ("d2_Frechet", "_frechet")]
SPECS = [
    ("S1_13fam", "S1", "13 个多成员家族（GFM 与 SatMAEPP 除外）"),
    ("S2_13fam+GFM", "S2", "S1 + 仅 GFM"),
    ("S3_13fam+SatMAEPP", "S3", "S1 + 仅 SatMAEPP"),
    ("S4_15fam", "S4", "全部 15 个家族"),
]


# ---------------------------------------------------------------- 数据
def load_tables(tables_dir):
    """读 per-dataset 指标表 + 模型级家族表；必要时从 Fréchet 配置表派生每数据集值。"""
    p1 = os.path.join(tables_dir, "feature_space_metrics_summary_per_dataset.csv")
    p2 = os.path.join(tables_dir, "S20.5_model_level_table.csv")
    if not os.path.isfile(p1) or not os.path.isfile(p2):
        return None, None, "缺 %s 或 %s" % (os.path.basename(p1), os.path.basename(p2))
    d = C.read_csv_num(p1)
    m = C.read_csv_num(p2)
    fam = {}
    dfeat = {}
    for r in m:
        fam[r["model"]] = r["family"]
        try:
            dfeat[r["model"]] = float(r["d_feat"])
        except Exception:                                         # noqa: BLE001
            dfeat[r["model"]] = float("nan")
    for r in d:
        r["family"] = fam.get(r["model"], "")
        r["d_feat"] = dfeat.get(r["model"], float("nan"))
    # 每个模型在每个数据集上记 NaN 占位，稍后用 Fréchet 对表填充
    for r in d:
        r["_frechet"] = float("nan")
    fr = _frechet_by_dataset(tables_dir)
    n_fill = 0
    for r in d:
        v = fr.get((r["model"], r["dataset"]))
        if v is not None:
            r["_frechet"] = v
            n_fill += 1
    note = "Fréchet 逐数据集值由 S10_Frechet_cross_dataset.csv 的 5 个配对均值派生（%d 行）" % n_fill
    return d, m, note


def _frechet_by_dataset(tables_dir):
    """S10_Frechet_cross_dataset.csv 是 32 模型 x 15 配对。

    把它折成 model x dataset 的**该数据集参与的 5 个配对的均值**，
    于是 d2_Frechet 也能进数据集层的混合模型。这是派生量，不是论文原表里的量，
    表注与报告都要写明。
    """
    p = os.path.join(tables_dir, "S10_Frechet_cross_dataset.csv")
    if not os.path.isfile(p):
        return {}
    rows = C.read_csv_num(p)
    if not rows:
        return {}
    cols = [k for k in rows[0] if k not in ("model_name",) and "_vs_" in str(k)]
    acc = {}
    for r in rows:
        mid = r["model_name"]
        for k in cols:
            v = r.get(k)
            try:
                v = float(v)
            except Exception:                                     # noqa: BLE001
                continue
            if not np.isfinite(v):
                continue
            a, b = str(k).split("_vs_", 1)
            for ds in (a, b):
                acc.setdefault((mid, ds), []).append(v)
    return {k: float(np.mean(v)) for k, v in acc.items() if v}


def families_of(df):
    """家族列表与其**不同 checkpoint 数**。

    注意必须数不同的 model，不能数观测行：每个模型在 6 个数据集上各有一行，
    数行会把单成员家族算成 6 个成员，S1 就退化成了 S4。
    """
    fams = sorted({r["family"] for r in df if r.get("family")})
    size = {f: len({r["model"] for r in df if r["family"] == f}) for f in fams}
    multi = [f for f in fams if size[f] >= 2]
    single = [f for f in fams if size[f] < 2]
    return fams, multi, single, size


def select_families(df, spec_code, fams, multi, single):
    if spec_code == "S1":
        return list(multi)
    if spec_code == "S2":
        return list(multi) + [f for f in single if f == "GFM"]
    if spec_code == "S3":
        return list(multi) + [f for f in single if f == "SatMAEPP"]
    return list(fams)


# ---------------------------------------------------------------- REML
def prep(df, col, families):
    sub = [r for r in df if r["family"] in families
           and np.isfinite(_num(r.get(col)))]
    if not sub:
        return None
    models = sorted({r["model"] for r in sub})
    dsets = sorted({r["dataset"] for r in sub})
    # 必须完整平衡面板，否则 u_f 与 v_m 的交叉不是满的
    sub = sorted(sub, key=lambda r: (r["model"], r["dataset"]))
    y = np.array([_num(r[col]) for r in sub], dtype=np.float64)
    n = y.size
    # 响应标准化：Fréchet 的量级到 1e3、R1 到 1e-1，同一个 log 参数界 (-18,6)
    # 在 1e3 量级上会把三个分量全顶到上界 e^6=403.43（实测过）。先标准化再拟合，
    # 结束后把全部方差分量乘回 sd^2，结果仍是原始尺度。
    sd_y = float(np.std(y, ddof=1)) if n > 1 else 1.0
    if not np.isfinite(sd_y) or sd_y <= 0:
        sd_y = 1.0
    y = (y - float(np.mean(y))) / sd_y
    X = np.ones((n, 1))
    for dd in dsets[:-1]:
        X = np.column_stack([X, np.array([r["dataset"] == dd for r in sub],
                                         dtype=np.float64)])
    fams = sorted({r["family"] for r in sub})
    Zu = np.column_stack([np.array([r["family"] == f for r in sub], dtype=np.float64)
                          for f in fams])
    Zv = np.column_stack([np.array([r["model"] == x for r in sub], dtype=np.float64)
                          for x in models])
    return {"y": y, "X": X, "Zu": Zu, "Zv": Zv, "sub": sub, "models": models,
            "dsets": dsets, "fams": fams, "n": n, "sd_y": sd_y}


def reml(P, starts=((0.02, 0.01, 0.5), (0.2, 0.05, 1.0), (1e-4, 1e-4, 0.3),
                    (0.5, 0.2, 0.1))):
    """三方差分量的 REML。返回分量、份额、诊断。"""
    from scipy.linalg import cho_factor, cho_solve
    from scipy.optimize import minimize

    y, X = P["y"], P["X"]
    n = y.size
    I = np.eye(n)
    ZuZu = P["Zu"] @ P["Zu"].T
    ZvZv = P["Zv"] @ P["Zv"].T

    def negll(t):
        su, sv, se = np.exp(t)
        V = su * ZuZu + sv * ZvZv + se * I
        try:
            c = cho_factor(V, lower=True)
        except np.linalg.LinAlgError:
            return 1e10
        logdetV = 2.0 * np.sum(np.log(np.diag(c[0])))
        Vi = cho_solve(c, I)
        XtViX = X.T @ Vi @ X
        sgn, ld = np.linalg.slogdet(XtViX)
        if sgn <= 0:
            return 1e10
        beta = np.linalg.solve(XtViX, X.T @ (Vi @ y))
        r = y - X @ beta
        val = 0.5 * (logdetV + ld + float(r @ (Vi @ r)))
        if not np.isfinite(val):
            return 1e10
        return val

    best = None
    for s in starts:
        res = minimize(negll, np.log(np.asarray(s, dtype=np.float64)),
                       method="L-BFGS-B", bounds=[(-18.0, 6.0)] * 3,
                       options={"maxiter": 600, "ftol": 1e-13, "gtol": 1e-10})
        if best is None or res.fun < best.fun:
            best = res
    su, sv, se = np.exp(best.x)

    V = su * ZuZu + sv * ZvZv + se * I
    c = cho_factor(V, lower=True)
    Vi = cho_solve(c, I)
    XtViX = X.T @ Vi @ X
    beta = np.linalg.solve(XtViX, X.T @ (Vi @ y))
    cond = float(np.linalg.cond(XtViX))

    # 处理编码 -> sum-to-zero。beta[0]=mu, beta[1:]=delta_j (j=1..D-1), delta_D=0
    D = X.shape[1]
    if D > 1:
        delta_full = np.concatenate([beta[1:], [0.0]])
        gam = delta_full - delta_full.mean()
        vg = float(np.sum(gam ** 2) / (D - 1))
        # 按观测数加权的替代口径（仅作诊断对照）
        w = np.array([sum(1 for r in P["sub"] if r["dataset"] == ds)
                      for ds in P["dsets"]], dtype=np.float64)
        w = w / w.sum()
        vg_w = float(np.sum(w * gam ** 2) / (1.0 - np.sum(w ** 2)))
    else:
        gam = np.array([0.0])
        vg = 0.0
        vg_w = 0.0

    # 回到原始尺度
    scale = P["sd_y"] ** 2
    su *= scale; sv *= scale; se *= scale; vg *= scale; vg_w *= scale
    tot = vg + su + sv + se
    grad = getattr(best, "jac", None)
    gnorm = float(np.max(np.abs(grad))) if grad is not None else float("nan")
    return {
        "sigma2_family": float(su), "sigma2_checkpoint": float(sv),
        "sigma2_residual": float(se), "var_dataset": vg,
        "var_dataset_obsweighted": vg_w,
        "share_family": su / tot if tot > 0 else float("nan"),
        "share_checkpoint": sv / tot if tot > 0 else float("nan"),
        "share_residual": se / tot if tot > 0 else float("nan"),
        "share_dataset": vg / tot if tot > 0 else float("nan"),
        "n": int(n), "n_models": len(P["models"]), "n_families": len(P["fams"]),
        "n_datasets": len(P["dsets"]),
        "gamma": [float(x) for x in gam],
        "obj": float(best.fun), "grad_inf_norm": gnorm,
        "cond_XtViX": cond, "converged": bool(best.success),
        "nit": int(getattr(best, "nit", -1)),
        "at_boundary": bool(su < 1e-8 or sv < 1e-8 or se < 1e-8),
    }


def _num(v):
    try:
        return float(v)
    except Exception:                                             # noqa: BLE001
        return float("nan")


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(
        description="方差分解的规格敏感性（S1/S2/S3/S4 + LOFO + 零边界/拟合诊断）")
    ap.add_argument("--tables", default=None,
                    help="论文 supporting_materials/tables 目录；覆盖 R19_TABLES")
    ap.add_argument("--lofo", action="store_true", help="在 S1 与 S4 下做 leave-one-family-out")
    ap.add_argument("--out", default=None)
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    C.set_out(args.out)
    if args.tables:
        C.set_tables(args.tables)
    C.log("r19_03 start  (seed=%d)" % args.seed)
    if not C.preflight(("OUT", "TABLES")):
        return 2

    df, ml, frnote = load_tables(C.TABLES)
    if df is None:
        C.log("  %s" % frnote)
        return 2
    fams, multi, single, size = families_of(df)
    C.log("  家族 %d 个；多成员 %d；单成员 %s"
          % (len(fams), len(multi), single))
    C.log("  %s" % frnote)

    specs = []
    for tag, code, desc in SPECS:
        fam_sel = select_families(df, code, fams, multi, single)
        rows, diag = [], []
        for metric, col in METRICS:
            P = prep(df, col, fam_sel)
            if P is None:
                specs.append({"spec": tag, "metric": metric, "n": 0,
                              "note": "无数据"})
                continue
            r = reml(P)
            rec = {"spec": tag, "spec_desc": desc, "metric": metric}
            rec.update({k: v for k, v in r.items()
                        if k in ("n", "n_models", "n_families", "n_datasets",
                                 "sigma2_family", "sigma2_checkpoint",
                                 "sigma2_residual", "var_dataset",
                                 "share_family", "share_checkpoint",
                                 "share_residual", "share_dataset",
                                 "at_boundary")})
            rows.append(rec)
            dg = {"spec": tag, "metric": metric, "n": r["n"],
                  "n_models": r["n_models"], "n_families": r["n_families"],
                  "obj": r["obj"], "grad_inf_norm": r["grad_inf_norm"],
                  "cond_XtViX": r["cond_XtViX"], "converged": r["converged"],
                  "nit": r["nit"], "at_boundary": r["at_boundary"],
                  "var_dataset_obsweighted": r["var_dataset_obsweighted"],
                  "gamma": ";".join("%.4f" % g for g in r["gamma"])}
            diag.append(dg)
            C.log("  %-18s %-11s n=%3d fam=%d | s2fam=%.5f s2ckpt=%.5f s2res=%.5f "
                  "varD=%.5f | 份额 fam=%.3f ckpt=%.3f D=%.3f res=%.3f bnd=%s"
                  % (tag, metric, r["n"], r["n_families"], r["sigma2_family"],
                     r["sigma2_checkpoint"], r["sigma2_residual"],
                     r["var_dataset"], r["share_family"], r["share_checkpoint"],
                     r["share_dataset"], r["share_residual"], r["at_boundary"]))
            specs.append(rec)
        if not args.dry_run:
            C.write_csv(os.path.join(C.OUT, "T3_variance_diag.csv"), diag)
    if args.dry_run:
        C.log("dry-run 完成")
        return 0

    keys = ["spec", "spec_desc", "metric", "n", "n_models", "n_families",
            "n_datasets", "sigma2_family", "sigma2_checkpoint", "sigma2_residual",
            "var_dataset", "share_family", "share_checkpoint", "share_dataset",
            "share_residual", "at_boundary"]
    C.write_csv(os.path.join(C.OUT, "T3_variance_specs.csv"), specs, keys)

    lofo_rows = []
    if args.lofo:
        for tag, code, desc in (SPECS[0], SPECS[3]):
            fam_sel = select_families(df, code, fams, multi, single)
            for metric, col in METRICS:
                base = None
                for f in fam_sel:
                    keep = [x for x in fam_sel if x != f]
                    P = prep(df, col, keep)
                    if P is None:
                        continue
                    r = reml(P)
                    if base is None:
                        base = r
                    lofo_rows.append({
                        "spec": tag, "metric": metric, "dropped_family": f,
                        "n": r["n"], "n_models": r["n_models"],
                        "share_family": r["share_family"],
                        "share_checkpoint": r["share_checkpoint"],
                        "share_dataset": r["share_dataset"],
                        "share_residual": r["share_residual"],
                        "sigma2_family": r["sigma2_family"],
                        "at_boundary": r["at_boundary"]})
                    C.log("    LOFO %-18s %-11s -%-18s fam=%.3f ckpt=%.3f D=%.3f res=%.3f"
                          % (tag, metric, f, r["share_family"],
                             r["share_checkpoint"], r["share_dataset"],
                             r["share_residual"]))
        C.write_csv(os.path.join(C.OUT, "T3_variance_lofo.csv"), lofo_rows)

    _write_tex(specs)
    _write_report(df, fams, multi, single, size, specs, lofo_rows, frnote)
    C.log("r19_03 done -> %s" % C.OUT)
    return 0


def _write_tex(specs):
    header = ["Spec", "Metric", "Models", "Obs", "$\\sigma^2_{fam}$",
              "$\\sigma^2_{ckpt}$", "$\\sigma^2_{res}$", "var($\\gamma$)",
              "fam.", "ckpt.", "data.", "res."]
    rows = []
    for r in specs:
        if not r.get("n"):
            continue
        rows.append([r["spec"], r["metric"], str(r["n_models"]), str(r["n"]),
                     C.tex_num(r["sigma2_family"], 4),
                     C.tex_num(r["sigma2_checkpoint"], 4),
                     C.tex_num(r["sigma2_residual"], 4),
                     C.tex_num(r["var_dataset"], 4),
                     C.tex_num(r["share_family"], 3),
                     C.tex_num(r["share_checkpoint"], 3),
                     C.tex_num(r["share_dataset"], 3),
                     C.tex_num(r["share_residual"], 3)])
    note = ("REML estimates of $Y_{md}=\\beta_0+\\gamma_d+u_{f(m)}+v_m+\\varepsilon_{md}$ "
            "for each variance specification. S1 uses the 13 truth families with at "
            "least two checkpoints; S2 and S3 add the single-checkpoint families GFM and "
            "SatMAEPP separately, where $u_f$ and $v_m$ are not separable and the split "
            "of variance between them is arbitrary; S4 pools all 15 families. "
            "Shares are computed over $\\sigma^2_{\\mathrm{family}}+"
            "\\sigma^2_{\\mathrm{checkpoint}}+\\sigma^2_{\\mathrm{residual}}+"
            "\\mathrm{var}(\\gamma)$, with "
            "$\\mathrm{var}(\\gamma)=\\sum_j\\gamma_j^2/(D-1)$ and $D=6$ "
            "(datasets equally weighted). The equal weighting is an analysis choice, "
            "not a property of the data; see the accompanying report for the "
            "observation-weighted alternative.")
    C.write_tex(os.path.join(C.OUT, "tab_variance_specs.tex"), header, rows,
                colspec="llrrrrrrrrrr", caption=(
                    "Variance decomposition of the geometric descriptors under four "
                    "family specifications."), label="tab:variance_specs", note=note, header_raw=True)


def _write_report(df, fams, multi, single, size, specs, lofo, frnote):
    L = ["# R19_03 方差分解：规格敏感性、分母口径与判读\n"]
    L.append("模型：`Y_md = beta0 + gamma_d + u_f(m) + v_m + eps`，REML 估计三个方差"
             "分量，固定效应是 6 个数据集（等权、sum-to-zero）。\n")
    L.append("## 1. 家族结构（来自 S20.5 的 `family` 列）\n")
    L.append("| family | n_checkpoints | 进入哪些规格 |")
    L.append("|---|---|---|")
    for f in fams:
        into = "S1/S2/S3/S4" if f in multi else ("S2/S4" if f == "GFM" else
                                               ("S3/S4" if f == "SatMAEPP" else "S4"))
        L.append("| %s | %d | %s |" % (f, size[f], into))
    L.append("\n单成员家族：%s。在这两个家族里 `u_f` 与 `v_m` 完全混淆，"
             "REML 把方差分给谁只取决于数值细节，因此**不能**只报 S4。\n"
             % (", ".join(single) if single else "无"))
    L.append("## 2. 四个规格的结果\n")
    L.append("| spec | metric | n | s2_family | s2_ckpt | s2_resid | var(D) | "
             "份额 family | ckpt | dataset | resid | 零边界 |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|---|")
    for r in specs:
        if not r.get("n"):
            continue
        L.append("| %s | %s | %d | %.4f | %.4f | %.4f | %.4f | %.3f | %.3f | %.3f | %.3f | %s |"
                 % (r["spec"], r["metric"], r["n"], r["sigma2_family"],
                    r["sigma2_checkpoint"], r["sigma2_residual"], r["var_dataset"],
                    r["share_family"], r["share_checkpoint"], r["share_dataset"],
                    r["share_residual"], "是" if r["at_boundary"] else "否"))
    L.append("")
    L.append("## 3. 分母口径\n")
    L.append("`var(gamma) = sum_j gamma_j^2 / (D-1)`，D = 6，gamma 为 sum-to-zero 约束"
             "后的数据集效应。**这是 6 个数据集等权，是本分析的选择，不是数据的属性。**"
             "六个数据集的图像数从 2 100（UCMerced）到 109 161（MLRSNet）不等，"
             "若按观测数加权，`var(gamma)` 会变。两种口径的数值都写在 "
             "`T3_variance_diag.csv` 的 `var_dataset` 与 `var_dataset_obsweighted` 列。")
    L.append("")
    L.append("## 4. 拟合诊断\n")
    L.append("见 `T3_variance_diag.csv`：最优点目标函数值、梯度无穷范数、"
             "`X'V^-1X` 的条件数、是否收敛、迭代次数。"
             "下列情形需要谨慎解读：\n")
    L.append("- `at_boundary=True`：某分量被压到 1e-8 以下，说明该层没有可估的方差，"
             "份额应读作\"在 0 附近\"而不是一个精确值。")
    L.append("- `cond_XtViX` 很大（>1e8）：固定效应设计接近奇异，gamma 的估计不稳。")
    L.append("- `converged=False`：多起点里最好的那次也没收敛，该格结论不进正文。")
    L.append("")
    if lofo:
        L.append("## 5. Leave-one-family-out\n")
        L.append("| spec | metric | dropped | 份额 family | ckpt | dataset | resid |")
        L.append("|---|---|---|---|---|---|---|")
        for r in lofo:
            L.append("| %s | %s | %s | %.3f | %.3f | %.3f | %.3f |"
                     % (r["spec"], r["metric"], r["dropped_family"],
                        r["share_family"], r["share_checkpoint"],
                        r["share_dataset"], r["share_residual"]))
        L.append("")
        L.append("把某一族整个拿掉后份额的摆幅，就是这个份额能被\"某一族的特殊性\""
                 "解释的上界。摆幅大的指标不能用来支持\"家族效应占主导\"这类论断。\n")
    L.append("## 6. d2_Frechet 的可得性\n")
    L.append("%s。`S10_Frechet_cross_dataset.csv` 只有 32 模型 x 15 配对，"
             "没有 model x dataset 的原始 Fréchet 值，所以本分析把"
             "\"该数据集参与的 5 个配对的均值\"当作该数据集上的值。"
             "这是**派生量**：它同时被配对里另一个数据集污染，"
             "因此 `d2_Frechet` 那一行的数据集固定效应 gamma 不能按"
             "\"数据集本身的难度\"解读。若论文需要严格的逐数据集 Fréchet，"
             "必须回原始特征重算，见 AUTHOR_INPUT_NEEDED。\n" % frnote)
    L.append("## 7. 局限\n")
    L.append("- 每个 (model, dataset) 只有一个观测，没有重复测量，"
             "所以 `sigma2_residual` 同时吸收了\"模型 x 数据集交互\"与测量误差，"
             "两者在这里不可分。")
    L.append("- 家族是人工给定的真值标签，不是从数据里估出来的；"
             "换一套家族划分会得到不同的份额。")
    L.append("- REML 的方差分量在 n=180~192 的规模下区间很宽；"
             "本表只给点估计，区间需要 profile likelihood 或 bootstrap，未做。\n")
    with open(os.path.join(C.OUT, "R19_03_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    C.log("  wrote R19_03_report.md")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
