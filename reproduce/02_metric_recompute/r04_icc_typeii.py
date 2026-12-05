#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r04_icc_typeii.py：重跑家族 ICC（随机截距）与 Type-II 方差分解

要回答的问题
------------
审稿人指出：主文 4.5 的「加入模型层级后家族份额下降、家族方差成分与零不可区分」，
与 5.7/结论「family dominates」相互冲突，且 SM 里没有对应表格可核。
这一版要在**正确特征**上重跑，看「家族主导」是否还成立。

模型（照主文 Sec. IV-E 的写法）
-------------------------------
    Y_md = β0 + β_paradigm + β_domain + β_dataset + u_f(m) + ε_md
    u_f ~ N(0, σ²_u),  ε ~ N(0, σ²)

单随机截距 → 只有一个方差比 θ = σ²_u/σ²，可用 REML 一维搜索精确拟合，无需 statsmodels
（本机环境没有该包）。ICC = θ/(1+θ)。

★ 按主文规定，**单成员家族（GFM、SatMAEPP）不进入方差分解**，因为一个观测估不出方差。

Type-II 分解
------------
SS(term | 其余全部) = SSR(全模型) − SSR(去掉该项的模型)，OLS 实现。
另跑「含 paradigm×domain 交互项」的第二套规格，与原 S18b 的两种设定对应。

用法
----
    python 02_metric_recompute/r04_icc_typeii.py
    python 02_metric_recompute/r04_icc_typeii.py --metrics R1 R3 H_var

输出
----
    R04_family_map.csv        模型→家族映射（共 15 族，请与 S18b 核对）
    R04_icc.csv               每指标的 θ、σ²_u、σ²、ICC、REML 对数似然
    R04_typeii.csv            两种规格下 family/paradigm/domain/interaction 的份额
R04_compare.csv           修正前 / 修正后 ICC 对照
"""
import argparse
import os
import sys

import numpy as np
import pandas as pd
from scipy.optimize import minimize_scalar

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import r00_common as C                                              # noqa: E402

FAMILY_RULES = [
    ("Aerial_SwinB", "Satlas-Aerial"),
    ("Sentinel2_SwinB", "Satlas-Sentinel2"),
    ("DINOv3", "DINOv3"),
    ("GFM", "GFM"),
    ("MTP", "MTP"),
    ("RSP", "RSP"),
    ("SatMAEPP", "SatMAEPP"),
    ("SelectiveMAE", "SelectiveMAE"),
    ("facebook-convnext", "ConvNeXt"),
    ("facebook-vit-mae", "MAE"),
    ("google-vit", "Supervised-ViT"),
    ("microsoft-beit", "BEiT"),
    ("microsoft-swinv2", "Swin-v2"),
    ("timm-deit3", "DeiT3"),
    ("timm-eva02", "EVA02"),
]


def family_of(model):
    for pre, fam in FAMILY_RULES:
        if model.startswith(pre):
            return fam
    return "UNKNOWN"


def dummies(v):
    lv = sorted(pd.unique(v))
    return np.column_stack([(v == x).astype(float) for x in lv[1:]]), lv


def design(df, with_inter, include_family=True):
    """构造固定效应设计阵。

    ★ include_family=False 用于 ICC 模型：family 在这里是**随机截距**，
      若同时作为固定因子放进来，会与 paradigm 完全共线（family 嵌套于 paradigm），
      X'V⁻¹X 奇异。Type-II 分解需要 family 作为固定因子，故保留。
    """
    cols = [np.ones((len(df), 1))]
    names = ["intercept"]
    factors = ("family", "paradigm", "domain", "dataset") if include_family \
        else ("paradigm", "domain", "dataset")
    for c in factors:
        D, lv = dummies(df[c].values)
        cols.append(D)
        names += [f"{c}={x}" for x in lv[1:]]
        if c == "domain":
            dom_lv = lv
        if c == "paradigm":
            par_lv = lv
    if with_inter:
        inter = np.column_stack([
            ((df.paradigm.values == p) & (df.domain.values == d)).astype(float)
            for p in par_lv[1:] for d in dom_lv[1:]])
        cols.append(inter)
        names += [f"inter={p}|{d}" for p in par_lv[1:] for d in dom_lv[1:]]
    return np.column_stack(cols), names


def ssr(X, y):
    beta, *_ = np.linalg.lstsq(X, y, rcond=None)
    r = y - X @ beta
    return float(r @ r)


def reml_icc(y, Z, X=None):
    """单随机截距 REML。Z 为 n×g 族指示矩阵，X 为固定效应设计阵（默认仅截距）。

    返回 (theta, sigma2_u, sigma2, icc, ll)。ICC = θ/(1+θ)。
    X=None 时即「无条件 ICC」（只含截距）；传入完整设计阵时为「条件 ICC」。
    """
    n = len(y)
    if X is None:
        X = np.ones((n, 1))
    ZtZ = Z.T @ Z                      # g×g 对角
    cnt = np.diag(ZtZ)

    def negll(logth):
        th = np.exp(logth)
        # V = I + th * Z Z' ; V^-1 = I - th Z (I + th Z'Z)^-1 Z'
        A = np.eye(cnt.size) + th * ZtZ
        Ainv = np.linalg.inv(A)
        Vinv = np.eye(n) - th * Z @ Ainv @ Z.T
        logdetV = np.log(np.linalg.det(A))          # |V| = |A| since |I+thZZ'|=|I+thZ'Z|
        XtVX = X.T @ Vinv @ X
        XtVy = X.T @ Vinv @ y
        beta = np.linalg.pinv(XtVX) @ XtVy
        r = y - X @ beta
        # 限制极大似然式的 y'Py（对 σ² 集中化后）
        Py = Vinv @ r
        quad = float(r @ Py)
        return 0.5 * (logdetV + np.linalg.slogdet(XtVX)[1]
                      + (n - X.shape[1]) * np.log(quad / (n - X.shape[1])))

    res = minimize_scalar(negll, bounds=(-12, 6), method="bounded")
    th = float(np.exp(res.x))
    # 由集中化 σ² 回填
    A = np.eye(cnt.size) + th * ZtZ
    Ainv = np.linalg.inv(A)
    Vinv = np.eye(n) - th * Z @ Ainv @ Z.T
    XtVX = X.T @ Vinv @ X
    beta = np.linalg.pinv(XtVX) @ (X.T @ Vinv @ y)
    r = y - X @ beta
    s2 = float(r @ (Vinv @ r) / (n - X.shape[1]))
    s2u = th * s2
    icc = s2u / (s2u + s2)
    return th, s2u, s2, icc, -res.fun


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--metrics", nargs="*", default=["R1", "R3", "H_var"])
    args = ap.parse_args()

    C.preflight()
    C.require_tables("r04")
    C.info()
    meta = C.table("S5_model_params.csv")
    meta["family"] = [family_of(m) for m in meta.model_name]
    C.write_csv([dict(model=r.model_name, family=r.family,
                      paradigm=r.paradigm, domain=r.domain)
                 for r in meta.itertuples()], "R04_family_map.csv", ["model"])
    nf = meta.family.nunique()
    print(f"家族数 {nf}（主文称 15）", "" if nf == 15 else "  ← 与主文不符，先核 family 规则")

    # 指标表：归档 + 重抽替换
    per = C.table("feature_space_metrics_summary_per_dataset.csv")
    n09 = C.new_pca()
    fix = {(r.model, r.dataset): (r.R1, r.R3, r.H_var)
           for r in n09.itertuples()}
    for i, r in per.iterrows():
        k = (r.model, r.dataset)
        if k in fix:
            per.at[i, "r1"], per.at[i, "R3"], per.at[i, "H_var"] = fix[k]

    colmap = {"R1": "r1", "R3": "R3", "H_var": "H_var"}
    meta2 = meta[["model_name", "family", "paradigm", "domain"]].rename(
        columns={"model_name": "model", "paradigm": "par_meta",
                 "domain": "dom_meta"})
    per2 = per.drop(columns=[c for c in ("paradigm", "domain") if c in per.columns])
    df0 = per2.merge(meta2, on="model", how="left")
    df0 = df0.rename(columns={"par_meta": "paradigm", "dom_meta": "domain"})

    icc_rows, typ_rows = [], []
    for mt in args.metrics:
        col = colmap[mt]
        d = df0.dropna(subset=["family", col]).copy()
        # 单成员家族剔除
        cnt = d.groupby("family").model.nunique()
        drop = cnt[cnt < 2].index.tolist()
        d = d[~d.family.isin(drop)]
        y = d[col].values.astype(float)
        fams = sorted(d.family.unique())
        Z = np.column_stack([(d.family.values == f).astype(float) for f in fams])
        X_full, _ = design(d, False, include_family=False)
        th, s2u, s2, icc, ll = reml_icc(y, Z, X_full)
        # 无条件 ICC：只用截距 + 家族随机截距（对应 S18b 的 unconditional 列）
        th0, s2u0, s20, icc0, _ = reml_icc(y, Z, None)
        icc_rows.append(dict(metric=mt, n_obs=len(d), n_family=len(fams),
                             theta=round(th, 4), sigma2_u=round(s2u, 5),
                             sigma2=round(s2, 5), ICC_conditional=round(icc, 4),
                             ICC_unconditional=round(icc0, 4),
                             reml_loglik=round(ll, 2),
                             excluded_families=",".join(drop)))
        print(f"  {mt:6s} n={len(d):3d} 族={len(fams):2d}  "
              f"ICC 无条件={icc0:.4f}  条件={icc:.4f}  "
              f"σ²_u={s2u:.5f}  σ²={s2:.5f}")

        for with_inter in (False, True):
            X, names = design(d, with_inter)
            full = ssr(X, y)
            tot = float(((y - y.mean()) ** 2).sum())
            terms = {}
            for t in ("family", "paradigm", "domain", "dataset", "inter"):
                pref = "inter=" if t == "inter" else f"{t}="
                keep = [i for i, nm in enumerate(names) if not nm.startswith(pref)]
                if len(keep) == X.shape[1]:
                    continue                      # 该规格里没有这一项
                terms[t] = ssr(X[:, keep], y) - full
            row = dict(metric=mt, spec="with_inter" if with_inter else "main_only",
                       total_ss=round(tot, 4))
            for t, v in terms.items():
                pct = 100 * max(v, 0) / tot
                # 剔除该项后 SSR 不再变化 ⇒ 该项被其它项完全吸收（不可识别），
                # 不能报成「贡献 0%」。family 嵌套于 paradigm 时 paradigm 即属此类。
                # 用 "n.i."（not identifiable）直接标在单元格里，避免额外列撑宽表格
                row[f"{t}_pct"] = ("n.i." if pct < 1e-6 else round(pct, 2))
            typ_rows.append(row)

    C.write_csv(icc_rows, "R04_icc.csv", ["metric"])
    C.write_csv(typ_rows, "R04_typeii.csv", ["metric", "spec"])
    print("\nType-II 份额（%，不可相加；None=被其它项完全吸收，不可识别）")
    df_t = pd.DataFrame(typ_rows)
    print(df_t.to_string(index=False))
    for c in ("family_pct", "paradigm_pct", "domain_pct"):
        if c in df_t and (df_t[c] == "n.i.").any():
            print(f"\n  [解读] {c} 标为 n.i.：该项在 family 入模后被完全吸收。")
            print("         这是 family 嵌套于 paradigm/domain 的共线性所致，")
            print("         不等于「该因素贡献为零」，而是本设计无法分离其独立份额。")
    return 0


if __name__ == "__main__":
    sys.exit(main())
