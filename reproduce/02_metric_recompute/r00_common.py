#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r00_common.py：02_metric_recompute 的共享底座

为什么新建一套
--------------
`01_extraction_audit` 解决的是「特征抽取对不对」，这套解决的是「论文里的聚合量对不对」。
两者口径不同：这里全部以**论文正文/SM 已发表的表格**为输入，
只替换被重抽影响的 3 个模型（GFM_SwinB、MTP_ViT_B/L_RVSA）的 18 个 cell，
其余 29 个模型沿用归档值，从而保证与既有表格可对账。

路径
----
数据在 G:（本机）。若换机器，改下面 PATHS 里的 4 行即可，不需要动 utils/config.py。

对外接口
--------
    PATHS / OUT
    list_images(dataset)
    feat(model, dataset, source="archive"|"repaired")
    pca_metrics(X)                  -> (R1, R3, H_var)
    knn_top1(X, y, k=5)             -> (mean%, std%)   [本地实现，见 r01 的偏差说明]
    cka(X, Y, n=2000, seed=0)       -> float           [线性核，X/Y 共用同一索引]
    frechet_sq(Xa, Xb, how)         -> float           [how: pair|unified|none]
    write_csv(rows, name, keys)
"""
import os
import sys

import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.dirname(HERE)

# ---------------------------------------------------------------- 路径
# 原则：**优先读仓库自带的 utils/config.py**（其他脚本都是这么取路径的），
# 只有它取不到或本机确实不同时，才用环境变量覆盖。全部失败时 preflight() 会
# 逐项报出缺失路径并以返回码 2 退出，不会留下裸 traceback。
#
# 可用环境变量（都可选）：
#   R12_OUT          结果目录，默认 <REPO>/02_metric_recompute_out
#   R12_TABLES       论文表格目录（含 S31_mediation_merged_data.csv 等）
#   R12_DATASET_DIR / R12_ARCHIVE / R12_REPAIRED   逐项覆盖
def _from_config():
    """从 utils.config 取数据集与特征目录。"""
    PROJECT_ROOT = os.path.dirname(REPO)
    if PROJECT_ROOT not in sys.path:
        sys.path.insert(0, PROJECT_ROOT)
    if REPO not in sys.path:
        sys.path.insert(0, REPO)
    try:
        from utils.config import Config
        c = Config()
        res = c.RESULT_DIR.rstrip("/\\")
        return {
            "TABLES": os.path.join(res, "tables"),
            "RESULT_DIR": res,
            "DATASET_DIR": c.DATASET_DIR.rstrip("/\\"),
            "ARCHIVE": c.vfm_feature_cache_dir_cls.rstrip("/\\"),
            "REPAIRED": c.vfm_feature_cache_dir_cls.rstrip("/\\") + "_repaired",
        }
    except Exception as e:                                         # noqa: BLE001
        print(f"[r00] 读 utils/config.py 失败（{type(e).__name__}: {e}），"
              f"改用环境变量/默认值")
        return {}


def _candidate_tables():
    """猜论文表格目录：仓库同级、以及本机常见的项目盘符。"""
    rel = os.path.join("08_Manuscript_latex_ISPRS", "supporting_materials", "tables")
    roots = [
        os.path.dirname(REPO),
        "F:/03-论文写作/20260501 多模态大模型提取各类图像的能力分析",
        "E:/03-论文写作/20260501 多模态大模型提取各类图像的能力分析",
        "D:/03-论文写作/20260501 多模态大模型提取各类图像的能力分析",
    ]
    return [os.path.join(r, rel) for r in roots]


OUT = os.environ.get("R12_OUT") or os.path.join(REPO, "02_metric_recompute_out")

PATHS = {
    "RESULT_DIR": os.environ.get("R12_RESULT_DIR", ""),
    "DATASET_DIR": os.environ.get("R12_DATASET_DIR", ""),
    "ARCHIVE": os.environ.get("R12_ARCHIVE", ""),
    "REPAIRED": os.environ.get("R12_REPAIRED", ""),
    "TABLES": os.environ.get("R12_TABLES", ""),
}

_cfg = _from_config()
for k in ("RESULT_DIR", "DATASET_DIR", "ARCHIVE", "REPAIRED", "TABLES"):
    if not PATHS[k]:
        PATHS[k] = _cfg.get(k, "")

if not PATHS["TABLES"] or not os.path.isdir(PATHS["TABLES"]):
    for cand in _candidate_tables():
        if os.path.isdir(cand):
            PATHS["TABLES"] = cand
            break

try:
    os.makedirs(OUT, exist_ok=True)
except Exception as e:                                             # noqa: BLE001
    print(f"[r00] 无法创建结果目录 {OUT}：{e}")


DATASETS = ["AID", "HelloRS32", "MLRSNetDataset", "Million_AID",
            "NWPU-RESISC45", "UCMerced_LandUse"]

FIXED = ["GFM_SwinB", "MTP_ViT_B_RVSA", "MTP_ViT_L_RVSA"]

IMG_EXT = (".jpg", ".jpeg", ".png", ".tif")


# ---------------------------------------------------------------- 数据
def list_images(dataset):
    """与主抽取脚本一致：类名 sorted，类内保持 os.listdir 原始顺序。"""
    root = os.path.join(PATHS["DATASET_DIR"], dataset)
    classes = sorted([d for d in os.listdir(root)
                      if os.path.isdir(os.path.join(root, d))])
    y = []
    for i, c in enumerate(classes):
        d = os.path.join(root, c)
        n = sum(1 for f in os.listdir(d) if f.lower().endswith(IMG_EXT))
        y.extend([i] * n)
    return np.array(y), classes


def feat_dir(source):
    key = {"archive": "ARCHIVE", "repaired": "REPAIRED"}[source]
    d = PATHS[key]
    if not os.path.isdir(d):
        raise FileNotFoundError(
            f"{source} 特征目录不存在：{d}\n"
            f"        改 r00_common.py 的 PATHS['{key}']。")
    return d


def feat(model, dataset, source="archive"):
    p = os.path.join(feat_dir(source), f"{model}_{dataset}_feat.npy")
    if not os.path.exists(p):
        raise FileNotFoundError(p)
    X = np.load(p)
    return X.reshape(X.shape[0], -1) if X.ndim > 2 else X


def load_model_list():
    """32 个模型名，取自归档特征目录的文件名。

    ★ 后缀必须**按数据集名长度降序**匹配，否则 `..._Million_AID_feat.npy` 会先被
      `_AID_feat.npy` 命中，剥出 `..._Million` 这个假模型名（实测会把 32 变成 64）。
    """
    d = feat_dir("archive")
    suffixes = sorted((f"_{ds}_feat.npy" for ds in DATASETS),
                      key=len, reverse=True)
    names = set()
    for f in os.listdir(d):
        if not f.endswith("_feat.npy"):
            continue
        for suf in suffixes:
            if f.endswith(suf):
                names.add(f[: -len(suf)])
                break
    return sorted(names)


# ---------------------------------------------------------------- 指标
def pca_metrics(X):
    from sklearn.decomposition import PCA
    from sklearn.preprocessing import StandardScaler
    Z = StandardScaler().fit_transform(X.astype(np.float64))
    v = PCA().fit(Z).explained_variance_ratio_
    v = v[v > 0]
    return float(v[0]), float(v[:3].sum()), float(-(v * np.log(v)).sum())


def knn_top1(X, y, k=5, n_splits=5, test_size=0.3, seed=42):
    """本地实现。注意：与官方脚本有系统偏差（平均低约 0.7 点），
    论文表格请用 r01 的官方实现结果，本函数仅供内部交叉检查。"""
    from sklearn.model_selection import StratifiedShuffleSplit
    from sklearn.neighbors import KNeighborsClassifier
    Xn = X / (np.linalg.norm(X, axis=1, keepdims=True) + 1e-8)
    sss = StratifiedShuffleSplit(n_splits=n_splits, test_size=test_size,
                                 random_state=seed)
    a = []
    for tr, te in sss.split(Xn, y):
        c = KNeighborsClassifier(n_neighbors=k, metric="cosine",
                                 n_jobs=-1).fit(Xn[tr], y[tr])
        a.append(float((c.predict(Xn[te]) == y[te]).mean()))
    return float(np.mean(a) * 100), float(np.std(a) * 100)


def _hsic(K):
    n = K.shape[0]
    H = np.eye(n) - np.ones((n, n)) / n
    return H @ K @ H


def cka(Xa, Xb, n=2000, seed=0):
    """线性核 CKA。X/Y 必须共用同一索引集，否则行对应被打乱、结果退化为噪声。"""
    m = min(len(Xa), len(Xb))
    if m > n:
        idx = np.random.default_rng(seed).choice(m, n, replace=False)
    else:
        idx = np.arange(m)
    A = Xa[idx].astype(np.float64)
    B = Xb[idx].astype(np.float64)
    A -= A.mean(0, keepdims=True)
    B -= B.mean(0, keepdims=True)
    Ka = _hsic(A @ A.T)
    Kb = _hsic(B @ B.T)
    den = np.sqrt((Ka * Ka).sum() * (Kb * Kb).sum())
    return float((Ka * Kb).sum() / den) if den > 0 else float("nan")


def _sqrtm_psd(S):
    w, V = np.linalg.eigh(S)
    w = np.clip(w, 0, None)
    return (V * np.sqrt(w)) @ V.T


def frechet_sq(Za, Zb):
    """Z 为已标准化的特征矩阵。返回平方 Fréchet 距离。"""
    ma, mb = Za.mean(0), Zb.mean(0)
    Sa = np.cov(Za, rowvar=False, ddof=1).astype(np.float64)
    Sb = np.cov(Zb, rowvar=False, ddof=1).astype(np.float64)
    Sa = np.atleast_2d(Sa)
    Sb = np.atleast_2d(Sb)
    # Tr((Sa Sb)^{1/2}) = sum sqrt(eig(Sa^{1/2} Sb Sa^{1/2}))
    Ra = _sqrtm_psd(Sa)
    M = Ra @ Sb @ Ra
    w = np.linalg.eigvalsh((M + M.T) / 2)
    tr = float(np.sqrt(np.clip(w, 0, None)).sum())
    d = float(((ma - mb) ** 2).sum())
    return d + float(np.trace(Sa) + np.trace(Sb) - 2 * tr)


def standardize(Z, mu, sd):
    return (Z - mu) / sd


def pooled_stats(models, datasets, source_of, cap=None, progress=True):
    """流式估计「跨数据集共享」的每维均值与总体标准差。

    source_of(model) -> "archive" | "repaired"
    cap: 每个数据集最多取多少行（默认不限；内存吃紧时可设 20000）
    缺失的 (model, dataset) 会跳过并记录，不中断；返回值里给出实际用量。
    """
    n = 0
    s1 = s2 = None
    used, skipped = 0, []
    tot = len(models) * len(datasets)
    done = 0
    if progress:
        print(f"  估计共享标准化参数：{tot} 个 (model, dataset) 文件")
        reset_prog()
    for ds in datasets:
        for m in models:
            done += 1
            try:
                X = feat(m, ds, source_of(m)).astype(np.float64)
            except FileNotFoundError:
                skipped.append(f"{m}|{ds}")
                if progress:
                    prog(done, tot, f"{m} | {ds}", "SKIP")
                continue
            if cap and len(X) > cap:
                X = X[np.random.default_rng(0).choice(len(X), cap, replace=False)]
            if s1 is None:
                s1 = np.zeros(X.shape[1])
                s2 = np.zeros(X.shape[1])
            n += X.shape[0]
            used += 1
            s1 += X.sum(0)
            s2 += (X ** 2).sum(0)
            if progress:
                prog(done, tot, f"{m} | {ds}", f"n={X.shape[0]:,}")
    if used == 0:
        raise RuntimeError("没有任何特征文件可用，检查 ARCHIVE / REPAIRED 路径")
    if skipped:
        print(f"  [WARN] 跳过 {len(skipped)} 个缺失文件（前 3 个：{skipped[:3]}）")
    print(f"  共享参数已由 {used}/{tot} 个文件、共 {n:,} 行估计")
    mu = s1 / n
    var = np.maximum(s2 / n - mu ** 2, 1e-12)
    return mu, np.sqrt(var)


# ---------------------------------------------------------------- IO
def write_csv(rows, name, keys=None):
    if not rows:
        print(f"[WARN] {name} 无内容")
        return None
    df = pd.DataFrame(rows)
    if keys:
        df = df.drop_duplicates(subset=keys, keep="last")
    p = os.path.join(OUT, name)
    df.to_csv(p, index=False, encoding="utf-8-sig")
    print(f"写出 {p}（{len(df)} 行）")
    return p


def table(name):
    p = os.path.join(PATHS["TABLES"], name)
    if not os.path.exists(p):
        raise FileNotFoundError(f"缺输入表：{p}")
    return pd.read_csv(p, encoding="utf-8-sig")


REQUIRED_TABLES = {
    "r02": ["S12_CKA_Matrix_AID.csv", "feature_space_metrics_summary_per_model.csv"],
    "r04": ["S5_model_params.csv", "feature_space_metrics_summary_per_dataset.csv"],
    "r05": ["S31_mediation_merged_data.csv"],
    "r06": ["feature_space_metrics_summary_per_dataset.csv",
            "S13.2_kNN_metrics_summary.csv", "S5_model_params.csv"],
}


def preflight(strict=True):
    """检查五个路径；缺失时用 ASCII 打印清单并 rc=2 退出。

    诊断信息一律用 ASCII：Windows 控制台默认 GBK，中文会打成乱码。
    """
    bad = []
    for k, v in PATHS.items():
        if k == "RESULT_DIR" and not v:
            continue
        if not v:
            bad.append((k, "(unset, and utils/config.py did not provide it)"))
        elif not os.path.isdir(v):
            bad.append((k, v))
    if not os.path.isdir(OUT):
        bad.append(("OUT", OUT))
    if not bad:
        return True
    print("=" * 74)
    print("[FATAL] required paths are not available:")
    for k, v in bad:
        print("    %-12s %s" % (k, v))
    print("")
    print("  Fix (any one):")
    print("    1) DATASET_DIR / RESULT_DIR in utils/config.py must point to this machine.")
    print("       TABLES is derived as <RESULT_DIR>/tables and must exist.")
    print("    2) or set env vars (Windows: set, Linux: export):")
    print("       R12_TABLES=<...>/00_Result/tables")
    print("       R12_OUT=<where to write results>")
    print("       R12_DATASET_DIR / R12_ARCHIVE / R12_REPAIRED (optional)")
    print("=" * 74)
    if strict:
        raise SystemExit(2)
    return False


def require_tables(step):
    """检查某一步需要的表格是否都在 TABLES 下，缺哪个报哪个。"""
    miss = [f for f in REQUIRED_TABLES.get(step, [])
            if not os.path.exists(os.path.join(PATHS["TABLES"], f))]
    if miss:
        print("=" * 74)
        print("[FATAL] %s needs these tables under:" % step)
        print("    %s" % PATHS["TABLES"])
        for f in miss:
            print("    MISSING  %s" % f)
        print("=" * 74)
        raise SystemExit(2)




# ---------------------------------------------------------------- 进度
_PROG_T0 = [None]


def prog(i, n, label="", extra="", total_t0=None):
    """打印一行带计数、用时与剩余估计的进度。

        [ 3/18] GFM_SwinB | AID                  12.4s  elapsed 00:41  ETA 03:52

    只在同一行内覆盖会丢历史，所以这里每项一行；长任务靠 run_all 实时透传。
    """
    import time
    now = time.time()
    if total_t0 is None:
        if _PROG_T0[0] is None:
            _PROG_T0[0] = now
        total_t0 = _PROG_T0[0]
    el = now - total_t0
    rate = el / i if i else 0
    eta = rate * (n - i) if n else 0
    print("  [%*d/%d] %-42s %7s  elapsed %s  ETA %s"
          % (len(str(n)), i, n, label[:42], extra,
             _hms(el), _hms(eta)), flush=True)


def _hms(s):
    s = int(max(s, 0))
    h, r = divmod(s, 3600)
    m, sec = divmod(r, 60)
    return (f"{h:d}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}")


def reset_prog():
    _PROG_T0[0] = None



def new_pca(force=False):
    """重抽后 3 模型的 R1/R3/H_var（18 格）。

    取值顺序：
      1) OUT/R00_new_pca.csv 缓存
      2) 仓库内 revision_out/C_metrics_new.csv（01_extraction_audit 的产出）
      3) 都找不到时，直接从 REPAIRED 特征算一遍并缓存

    之所以不再硬编码绝对路径：r04/r06 曾因为指向本机的
    E:/08-PythonProject/.../revision_out/C_metrics_new.csv 而在另一台机器上崩掉。
    """
    cache = os.path.join(OUT, "R00_new_pca.csv")
    if os.path.exists(cache) and not force:
        return pd.read_csv(cache, encoding="utf-8-sig")

    for cand in (os.path.join(REPO, "revision_out", "C_metrics_new.csv"),):
        cand = os.path.abspath(cand)
        if os.path.exists(cand):
            df = pd.read_csv(cand, encoding="utf-8-sig")
            df = df[["model", "dataset", "R1", "R3", "H_var"]]
            df.to_csv(cache, index=False, encoding="utf-8-sig")
            print(f"[r00] 新指标取自 {cand}")
            return df

    print("[r00] 找不到 C_metrics_new.csv，改由重抽特征现算（约 10–20 分钟）")
    rows = []
    tot = len(FIXED) * len(DATASETS)
    reset_prog()
    k = 0
    for m in FIXED:
        for ds in DATASETS:
            k += 1
            try:
                r1, r3, h = pca_metrics(feat(m, ds, "repaired"))
                rows.append(dict(model=m, dataset=ds, R1=r1, R3=r3, H_var=h))
                prog(k, tot, f"{m} | {ds}", f"R3={r3:.3f}")
            except FileNotFoundError:
                prog(k, tot, f"{m} | {ds}", "SKIP")
    df = pd.DataFrame(rows)
    if df.empty:
        raise RuntimeError("重抽特征也不可用，无法得到新指标")
    df.to_csv(cache, index=False, encoding="utf-8-sig")
    return df


def info():
    print("PATHS:")
    for k, v in PATHS.items():
        if k == "RESULT_DIR" and not v:
            continue
        print(f"  {'OK  ' if os.path.isdir(v) else 'MISS'}  {k:12s} {v}")
    print(f"OUT: {OUT}")


def _diagnose():
    """直接运行本文件时的自检入口。

    之前缺这个块，`python r00_common.py` 什么都不打印（模块只定义函数，
    没有触发任何输出），看起来像「跑通了但没 OK」。
    """
    print("=" * 74)
    print("02_metric_recompute  path self-check")
    print("=" * 74)
    info()
    print("")
    ok = preflight(strict=False)
    if ok:
        print("\nAll paths OK. Next:  python 02_metric_recompute/run_all.py")
        print("Per-step table requirements:")
        for step, names in REQUIRED_TABLES.items():
            miss = [f for f in names
                    if not os.path.exists(os.path.join(PATHS["TABLES"], f))]
            flag = "OK  " if not miss else "MISS"
            print(f"  {flag} {step}: " + (", ".join(names)))
            for f in miss:
                print(f"         missing -> {f}")
    else:
        print("\nFix the MISS entries above, then re-run this file.")
    print("=" * 74)
    return 0 if ok else 2


if __name__ == "__main__":
    import sys as _sys
    _sys.exit(_diagnose())
