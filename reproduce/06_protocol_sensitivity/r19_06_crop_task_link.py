#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r19_06 -- 把裁剪几何条件接到任务分数（需 torch，本机只 --dry-run）

问题
----
论文用 R3 / Hvar 说明"几何"随裁剪窗口变化，但 R3 不是任务分数。若裁剪窗口一变
R3 就动、mAP 不动，那"几何决定效用"这条链就断在中间。本脚本把四种裁剪条件
**同时**接到几何（R3 / Hvar）和任务（R@1 / mAP），做逐模型配对差，
再看 dR3 与 dmAP 是否同向。

四个条件（与 r02b_center_scale 一致）
--------------------------------------
  base         原样缩到 224
  tight        中心 50% 上采样回 224   -> 目标线性尺度翻倍，背景变少
  shrink       整体缩到 50% 后零填充   -> 目标线性尺度减半，边界变黑
  shrink_edge  整体缩到 50% 后边缘复制 -> 目标尺度同 shrink，只换边界内容

识别力
------
* `tight - base` 与 `shrink - base` 同时动"目标占比"和"分辨率"，方向相反
* `shrink_edge - shrink` 固定目标尺度与占比，只动边界内容
  所以：任务分数在 `shrink_edge - shrink` 上大幅移动 => 模型吃的是**背景内容**；
  只在 `tight/shrink - base` 上移动 => 模型吃的是**目标占比/分辨率**。

关键实现细节
------------
* **gallery 与 query 必须用同一个条件变换**。只变换 query 会把"域不一致"混进差值。
* 每个条件都重算机会水平（N 与 r 随 gallery 变化）。
* 配对差按**源影像/采集序列**做整块 bootstrap，不按裁剪图重抽。

用法
----
    python r19_06_crop_task_link.py --dry-run
    python r19_06_crop_task_link.py --device cuda --per-class 300 --resume
    python r19_06_crop_task_link.py --models DINOv3-ViT-Base-lvd1689m --per-class 60

产物
----
    T6_crop_task.csv    逐 (model, dataset, condition) 的几何与任务分数
    T6_crop_paired.csv  逐 (model, dataset, contrast) 的配对差与 bootstrap CI
    tab_crop_task.tex / R19_06_report.md
"""
from __future__ import annotations

import argparse
import importlib.util
import os
import shutil
import tempfile

import numpy as np

import r19_00_common as C

CONDS = ("base", "tight", "shrink", "shrink_edge")
CONTRASTS = (("tight", "base"), ("shrink", "base"), ("shrink_edge", "shrink"))
IMG = 224
DEFAULT_MODELS = [
    "DINOv3-ViT-Base-lvd1689m", "DINOv3-ViT-Large-sat493m", "RSP-VitAEv2-S",
    "SelectiveMAE-ViT-Base-4M", "facebook-vit-mae-base", "google-vit-base",
    "Aerial_SwinB_MI", "Sentinel2_SwinB_MI_RGB",
]
DEFAULT_DATASETS = ["VisDrone2019-DET-COCO_cropped_objects_224",
                    "NWPU_VHR-10_cropped_objects_224"]


def load_extractor():
    # 提取脚本在模块级 import libraries.*，必须由 C.load_repo_module 补齐
    # sys.path 与 cwd，否则换机器后会报 No module named 'libraries'。

    import sys

    if C.REPO not in sys.path:
        sys.path.insert(0, C.REPO)

    return C.load_repo_module(
        "00_Step1_VFM_classification_extraction_features.py", "ext19c")


def build_variants(dataset, split, per_class, out_root, seed=20261119):
    """把一个 split 的裁剪图写成四个条件，返回 {cond: {cls: [fname]}}。"""
    from PIL import Image
    src = os.path.join(C.DATA, dataset, split)
    if not os.path.isdir(src):
        return None
    classes = sorted(d for d in os.listdir(src)
                     if os.path.isdir(os.path.join(src, d)))
    rng = np.random.default_rng(seed)
    plan = {}
    for c in classes:
        d = os.path.join(src, c)
        fs = C.list_images_like_extraction(d)
        if per_class and len(fs) > per_class:
            fs = [fs[j] for j in rng.choice(len(fs), per_class, replace=False)]
        plan[c] = fs
    for cond in CONDS:
        for c, fs in plan.items():
            os.makedirs(os.path.join(out_root, cond, c), exist_ok=True)
    for c, fs in plan.items():
        for f in fs:
            try:
                img = Image.open(os.path.join(src, c, f)).convert("RGB")
            except Exception:                                     # noqa: BLE001
                continue
            if img.size != (IMG, IMG):
                img = img.resize((IMG, IMG))
            outs = {"base": img}
            m = IMG // 4
            outs["tight"] = img.crop((m, m, IMG - m, IMG - m)).resize((IMG, IMG))
            h = IMG // 2
            small = np.asarray(img.resize((h, h)))
            pad = (IMG - h) // 2
            canvas = np.zeros((IMG, IMG, 3), dtype=small.dtype)
            canvas[pad:pad + h, pad:pad + h] = small
            outs["shrink"] = Image.fromarray(canvas)
            edge = np.pad(small, ((pad, pad), (pad, pad), (0, 0)), mode="edge")
            outs["shrink_edge"] = Image.fromarray(edge.astype(np.uint8))
            for cond, im in outs.items():
                im.save(os.path.join(out_root, cond, c, f), quality=95)
    return plan


def _ordered(root, cond, classes, order=None):
    paths, y, names = [], [], []
    for ci, c in enumerate(classes):
        d = os.path.join(root, cond, c)
        fs = C.list_images_like_extraction(d, order)
        paths += [os.path.join(d, f) for f in fs]
        y += [ci] * len(fs)
        names += fs
    return paths, np.asarray(y, dtype=np.int32), names


def retrieval(G, gy, Q, qy, block=128):
    """无屏蔽的 R@1 与 mAP，机会水平按每个查询自己的候选库重算。"""
    G = G / np.maximum(np.linalg.norm(G, axis=1, keepdims=True), 1e-12)
    Q = Q / np.maximum(np.linalg.norm(Q, axis=1, keepdims=True), 1e-12)
    nq = Q.shape[0]
    r1 = np.zeros(nq); ap = np.zeros(nq)
    ch_r1 = np.zeros(nq); ch_ap = np.zeros(nq)
    for i0 in range(0, nq, block):
        i1 = min(i0 + block, nq)
        S = Q[i0:i1] @ G.T
        order = np.argsort(-S, axis=1, kind="mergesort")
        rel = (qy[i0:i1, None] == gy[None, :])
        relg = np.take_along_axis(rel, order, axis=1)
        cum = np.cumsum(relg, axis=1)
        rank = np.arange(1, relg.shape[1] + 1)[None, :]
        prec = cum / rank
        ap[i0:i1] = (prec * relg).sum(1) / np.maximum(relg.sum(1), 1)
        r1[i0:i1] = relg[:, 0]
        nrel = relg.sum(1)
        for j in range(i0, i1):
            N = G.shape[0]; r = int(nrel[j - i0])
            ch_ap[j] = C.expected_AP(N, r)
            ch_r1[j] = C.expected_R_at_k(N, r, 1)
    return {"R1": float(r1.mean()), "mAP": float(ap.mean()),
            "chance_R1": float(ch_r1.mean()), "chance_mAP": float(ch_ap.mean()),
            "excess_mAP": float(ap.mean() - ch_ap.mean()),
            "R1_vec": r1, "mAP_vec": ap}


def run(args, ext):
    rows, paired = [], []
    for ds in args.datasets:
        tmp = tempfile.mkdtemp(prefix="r19c_")
        try:
            gplan = build_variants(ds, "train_data", args.gallery_per_class, tmp + "/g",
                                   args.seed)
            qplan = build_variants(ds, "val_data", args.per_class, tmp + "/q",
                                   args.seed)
            if gplan is None or qplan is None:
                C.log("  skip %s（split 缺失）" % ds)
                continue
            classes = sorted(set(gplan) & set(qplan))
            n_g = sum(len(gplan[c]) for c in classes)
            n_q = sum(len(qplan[c]) for c in classes)
            C.log("  %s: gallery %d / query %d / %d 类 x 4 条件"
                  % (ds, n_g, n_q, len(classes)))
            if args.dry_run:
                for cond in CONDS:
                    p, _y, _n = _ordered(tmp + "/q", cond, classes, args.order)
                    C.log("    %-12s query 文件 %d" % (cond, len(p)))
                continue
            # 源影像 / 序列键，用于整块 bootstrap
            _p, _y, qnames = _ordered(tmp + "/q", "base", classes, args.order)
            img_map = C.coco_image_map(ds, "val_data")
            unit = np.asarray([img_map.get(C.source_of(f), "cropid:" + C.source_of(f))
                               for f in qnames], dtype=object)

            for mk in args.models:
                cfg = ext.config.VFM_MODELS.get(mk)
                if cfg is None:
                    C.log("  skip %s（不在 VFM_MODELS）" % mk)
                    continue
                cell = {}
                ok = True
                for cond in CONDS:
                    gp, gy, _ = _ordered(tmp + "/g", cond, classes, args.order)
                    qp, qy, _ = _ordered(tmp + "/q", cond, classes, args.order)
                    try:
                        Fg = ext.extract_features_for_model(
                            mk, cfg, gp, args.device,
                            batch_size=getattr(ext.config, "feature_batch_size", 32))
                        Fq = ext.extract_features_for_model(
                            mk, cfg, qp, args.device,
                            batch_size=getattr(ext.config, "feature_batch_size", 32))
                    except Exception as e:                        # noqa: BLE001
                        C.log("  SKIP %s/%s/%s: %s" % (mk, ds, cond,
                                                       type(e).__name__))
                        ok = False
                        break
                    Fg = Fg.reshape(Fg.shape[0], -1)
                    Fq = Fq.reshape(Fq.shape[0], -1)
                    r1m, r3m, hv = C.pca_metrics(Fq)
                    ret = retrieval(Fg, gy, Fq, qy)
                    rec = {"dataset": ds, "model": mk,
                           "group": C.GROUP.get(mk, "?"), "condition": cond,
                           "n_gallery": int(Fg.shape[0]), "n_query": int(Fq.shape[0]),
                           "R1_geom": r1m, "R3": r3m, "Hvar": hv,
                           "R1": ret["R1"], "mAP": ret["mAP"],
                           "chance_R1": ret["chance_R1"],
                           "chance_mAP": ret["chance_mAP"],
                           "excess_mAP": ret["excess_mAP"]}
                    rows.append(rec)
                    cell[cond] = {"rec": rec, "R1_vec": ret["R1_vec"],
                                  "mAP_vec": ret["mAP_vec"]}
                    C.log("    %-28s %-12s R3=%.4f Hvar=%.4f mAP=%.4f R@1=%.4f"
                          % (mk, cond, r3m, hv, ret["mAP"], ret["R1"]))
                if not ok or "base" not in cell:
                    continue
                C.write_csv(os.path.join(C.OUT, "T6_crop_task.csv"), rows)
                for a, b in CONTRASTS:
                    if a not in cell or b not in cell:
                        continue
                    dR3 = cell[a]["rec"]["R3"] - cell[b]["rec"]["R3"]
                    dmAP = cell[a]["rec"]["mAP"] - cell[b]["rec"]["mAP"]
                    dR1 = cell[a]["rec"]["R1"] - cell[b]["rec"]["R1"]
                    dap = cell[a]["mAP_vec"] - cell[b]["mAP_vec"]
                    # 单位级整块 bootstrap
                    keys, inv = np.unique(np.asarray([str(x) for x in unit]),
                                          return_inverse=True)
                    acc = np.zeros(keys.size); cnt = np.zeros(keys.size)
                    np.add.at(acc, inv, dap); np.add.at(cnt, inv, 1.0)
                    m = cnt > 0
                    lo, hi, mu, nu = C.bootstrap_ci(acc[m] / cnt[m], args.n_boot,
                                                    args.seed)
                    paired.append({
                        "dataset": ds, "model": mk,
                        "group": C.GROUP.get(mk, "?"),
                        "contrast": "%s_minus_%s" % (a, b),
                        "dR3": dR3, "dmAP": dmAP, "dR1": dR1,
                        "dHvar": (cell[a]["rec"]["Hvar"] - cell[b]["rec"]["Hvar"]),
                        "dmAP_ci_lo": lo, "dmAP_ci_hi": hi,
                        "n_resample_units": nu,
                        "same_sign": bool(np.sign(dR3) == np.sign(dmAP)
                                          and dR3 != 0 and dmAP != 0)})
                    C.log("    PAIR %-28s %-22s dR3=%+.4f dmAP=%+.4f (%s)"
                          % (mk, "%s-%s" % (a, b), dR3, dmAP,
                             "同向" if paired[-1]["same_sign"] else "反向"))
                C.write_csv(os.path.join(C.OUT, "T6_crop_paired.csv"), paired)
        finally:
            if not args.keep:
                shutil.rmtree(tmp, ignore_errors=True)
    return rows, paired


def summarise(rows, paired):
    out = []
    for ds in sorted({r["dataset"] for r in rows}):
        for cond in CONDS:
            sub = [r for r in rows if r["dataset"] == ds and r["condition"] == cond]
            if not sub:
                continue
            out.append({"dataset": ds, "condition": cond, "n_models": len(sub),
                        "R3": float(np.mean([r["R3"] for r in sub])),
                        "Hvar": float(np.mean([r["Hvar"] for r in sub])),
                        "mAP": float(np.mean([r["mAP"] for r in sub])),
                        "R1": float(np.mean([r["R1"] for r in sub])),
                        "excess_mAP": float(np.mean([r["excess_mAP"] for r in sub]))})
    return out


def main():
    ap = argparse.ArgumentParser(
        description="裁剪几何条件 -> 几何指标 + 检索分数（需 torch）")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--datasets", nargs="*", default=None)
    ap.add_argument("--per-class", type=int, default=300,
                    help="查询侧每类最多多少张")
    ap.add_argument("--gallery-per-class", type=int, default=600)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--order", default="listdir", choices=("listdir", "sorted"))
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--keep", action="store_true")
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    args.models = args.models or DEFAULT_MODELS
    args.datasets = args.datasets or DEFAULT_DATASETS
    C.set_out(args.out)
    C.set_order(args.order)
    C.log("r19_06 start  (seed=%d, device=%s, order=%s)"
          % (args.seed, args.device, args.order))
    if not C.preflight(("DATA", "OUT")):
        return 2
    try:
        import torch  # noqa: F401
        has_torch = True
    except Exception:                                             # noqa: BLE001
        has_torch = False
    if not has_torch and not args.dry_run:
        C.log("本机无 torch：只做 --dry-run 的规模检查。"
              "请在目标机器上运行本脚本。")
        args.dry_run = True
    ext = None if args.dry_run and not has_torch else load_extractor()
    if not args.dry_run and ext is None:
        C.log("找不到提取脚本 00_Step1_VFM_classification_extraction_features.py")
        return 2
    if args.dry_run:
        C.log("dry-run：只报规模，不算指标（下面每条件的文件数由变换后统计）")
        class _E:
            config = type("X", (), {"VFM_MODELS": {}})()
        rows, paired = run(args, _E)
        C.log("dry-run 完成")
        return 0
    if args.device.startswith("cuda"):
        try:
            import torch
            if not torch.cuda.is_available():
                C.log("  cuda 不可用，降级到 cpu（会显著变慢）")
                args.device = "cpu"
        except Exception:                                         # noqa: BLE001
            args.device = "cpu"
    rows, paired = run(args, ext)
    if not rows:
        C.log("没有产出任何单元格")
        return 1
    C.write_csv(os.path.join(C.OUT, "T6_crop_task.csv"), rows)
    C.write_csv(os.path.join(C.OUT, "T6_crop_paired.csv"), paired)
    summ = summarise(rows, paired)
    _write_tex(summ, paired)
    _write_report(args, summ, paired, rows)
    C.log("r19_06 done -> %s" % C.OUT)
    return 0


def _write_tex(summ, paired):
    header = ["Dataset", "Condition", "Models", "R3", "Hvar", "mAP", "R@1",
              "excess mAP"]
    rows = []
    for r in summ:
        rows.append([r["dataset"], r["condition"], str(r["n_models"]),
                     C.tex_num(r["R3"], 4), C.tex_num(r["Hvar"], 4),
                     C.tex_num(r["mAP"], 4), C.tex_num(r["R1"], 4),
                     C.tex_num(r["excess_mAP"], 4)])
    note = ("Crop-geometry conditions applied to both gallery and query crops. "
            "\\texttt{tight} doubles the linear target size, \\texttt{shrink} halves "
            "it and fills the border with black, \\texttt{shrink\\_edge} keeps the "
            "target size of \\texttt{shrink} and fills the border by replicating the "
            "crop edge. Reading $\\Delta$mAP between \\texttt{shrink\\_edge} and "
            "\\texttt{shrink} isolates border content at fixed target size; "
            "\\texttt{tight}-\\texttt{base} and \\texttt{shrink}-\\texttt{base} move "
            "target share and resolution together. mAP is averaged over queries; "
            "chance levels are recomputed on the gallery of each condition.")
    C.write_tex(os.path.join(C.OUT, "tab_crop_task.tex"), header, rows,
                colspec="llrrrrrr", caption=(
                    "Geometry and retrieval under four crop conditions."),
                label="tab:crop_task", note=note)


def _write_report(args, summ, paired, rows):
    L = ["# R19_06 裁剪几何条件与任务分数的连接\n"]
    L.append("种子 `%d`；查询上限 %d/类；gallery 上限 %d/类；bootstrap %d 次。\n"
             % (args.seed, args.per_class, args.gallery_per_class, args.n_boot))
    L.append("## 1. 口径\n")
    L.append("- 四个条件 `base / tight / shrink / shrink_edge` 的定义与 "
             "r02b_center_scale 一致。")
    L.append("- **gallery 与 query 用同一个条件变换**：只变换 query 会把域不一致"
             "混进差值，那样得到的 dmAP 不能用来说裁剪几何的效应。")
    L.append("- 每条件独立重算机会水平（gallery 变化会改变 N 与 r）。")
    L.append("- 配对差定义为 `a - b`（`tight-base` / `shrink-base` / "
             "`shrink_edge-shrink`）。")
    L.append("- bootstrap 的重抽样单位是**源影像 id**（切片数据集没有采集序列），"
             "先按单位平均 mAP 差，再对单位重抽。**不按裁剪图重抽。**\n")
    L.append("## 2. 四条件的均值\n")
    L.append("| dataset | condition | models | R3 | Hvar | mAP | R@1 | excess mAP |")
    L.append("|---|---|---|---|---|---|---|---|")
    for r in summ:
        L.append("| %s | %s | %d | %.4f | %.4f | %.4f | %.4f | %.4f |"
                 % (r["dataset"], r["condition"], r["n_models"], r["R3"],
                    r["Hvar"], r["mAP"], r["R1"], r["excess_mAP"]))
    L.append("")
    if paired:
        L.append("## 3. 配对差（逐模型）\n")
        L.append("| dataset | model | contrast | dR3 | dmAP | dmAP CI | 同向 |")
        L.append("|---|---|---|---|---|---|---|")
        for r in paired:
            L.append("| %s | %s | %s | %+.4f | %+.4f | [%s, %s] | %s |"
                     % (r["dataset"], r["model"], r["contrast"], r["dR3"],
                        r["dmAP"], C.tex_num(r["dmAP_ci_lo"], 4),
                        C.tex_num(r["dmAP_ci_hi"], 4),
                        "是" if r["same_sign"] else "否"))
        L.append("")
        L.append("### 汇总\n")
        for ds in sorted({r["dataset"] for r in paired}):
            for c in sorted({r["contrast"] for r in paired}):
                sub = [r for r in paired if r["dataset"] == ds and r["contrast"] == c]
                if not sub:
                    continue
                same = sum(1 for r in sub if r["same_sign"])
                L.append("- `%s` / `%s`：dR3 均值 %+.4f，dmAP 均值 %+.4f，"
                         "%d/%d 个模型同向"
                         % (ds, c, float(np.mean([r["dR3"] for r in sub])),
                            float(np.mean([r["dmAP"] for r in sub])), same, len(sub)))
        L.append("")
    L.append("## 4. 判读\n")
    L.append("1. 若 `shrink_edge - shrink` 上 dmAP 明显非零，说明模型对**边界内容**"
             "敏感，而这一条件里目标尺度与占比都没变——这是背景解释的直接证据。")
    L.append("2. 若 dmAP 只在 `tight - base` / `shrink - base` 上非零，"
             "说明变化来自目标占比或有效分辨率，不能归因于背景。")
    L.append("3. dR3 与 dmAP 同向的模型占比决定\"几何指标能否代理任务分数\"。"
             "如果同向只有一半左右，那 R3 不能当任务分数的代理变量。\n")
    L.append("## 5. 局限\n")
    L.append("- 四个条件都由同一张 224 裁剪图生成：`tight` 是把已有像素上采样，"
             "**没有**真正补回裁剪窗口外的信息。真正的窗口扩大实验需要原始检测影像，"
             "本机与目标机器都只有裁剪图，见 AUTHOR_INPUT_NEEDED。")
    L.append("- `shrink` 的黑色边界在真实数据里不存在，它改善的是\"目标占比\"的"
             "可控性，不是生态效度。")
    L.append("- 逐类上限改变了每类候选数，机会水平已随之重算，"
             "但不同 `--per-class` 之间的绝对值不可直接比较。\n")
    with open(os.path.join(C.OUT, "R19_06_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    C.log("  wrote R19_06_report.md")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
