#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""r19_02 -- 读出验收清单（每个 checkpoint 一条可核对记录）

为什么需要这张表
----------------
论文里所有几何指标（R1 / R3 / Hvar / Fréchet / CKA / k-NN / 检索）都建立在
"一个 checkpoint 的冻结特征"上，而"特征"取决于四件事：

    (1) 走的是哪条前向路径（entry point）
    (2) 哪些 token 被丢掉（class token、register token）
    (3) 平均的是哪些 token（n_tokens_pooled）
    (4) 这一步是不是确定的（MAE 系在 eval() 下仍会随机遮蔽）

任何一项没记录，读者就无法判断两个 checkpoint 的指标是否可比。本脚本把四项
逐 checkpoint 落成一行，并给出 `T2_propagation.csv`：哪些分析项受读出配置影响。

重要现实约束
------------
本脚本需要 torch + 权重。编写环境里没有 torch，所以：
* `--help` 与 `--dry-run` 可运行（dry-run 只列 32 个 checkpoint 的预期配置）；
* 所有指标列在无法实测时写 `n/a` 并在 `note` 里写原因，**绝不填猜测值**。

用法
----
    python r19_02_readout_manifest.py --dry-run
    python r19_02_readout_manifest.py --device cuda --per-class 1
    python r19_02_readout_manifest.py --models DINOv3-ViT-Base-lvd1689m

产物
----
    T2_readout_manifest.csv   32 行（或 --models 指定）
    T2_propagation.csv        受读出配置影响的分析项
    tab_readout.tex
    R19_02_report.md
"""
from __future__ import annotations

import argparse
import importlib.util
import os

import numpy as np

import r19_00_common as C

try:
    import torch
    HAS_TORCH = True
except Exception:                                                 # noqa: BLE001
    HAS_TORCH = False

# model_key 子串 -> (backend, entry_point)
BACKENDS = [
    ("dinov3", "hf_dinov3", "dinov3_extract_features"),
    ("google-vit", "hf_proc", "transformers_extract_features"),
    ("microsoft-beit", "hf_proc", "transformers_extract_features"),
    ("facebook-vit-mae", "hf_proc", "transformers_extract_features"),
    ("timm-deit3", "timm", "timm_extract_features"),
    ("timm-eva02", "timm", "timm_extract_features"),
    ("mtp_vit", "mtp", "RVSA_MTP.forward"),
]
# 这些 family 的 encoder 在 eval() 下仍按 config.mask_ratio 随机遮蔽
MAE_LIKE = ("facebook-vit-mae", "microsoft-beit", "timm-eva02", "satmaepp",
            "selectivemae", "gfm", "rsp-vitaev2")
REGISTERS = {"dinov3": 4}

PROPAGATION = [
    ("PCA 几何 (R1/R3/Hvar)", "feature_space_metrics_summary_per_dataset.csv",
     "yes", "全部", "published"),
    ("跨数据集 Fréchet", "S10_PCA_Frechet_summary.csv", "yes", "全部", "published"),
    ("跨模型 CKA", "S12_CKA_cross_dataset_summary.csv", "yes", "全部", "published"),
    ("场景 k-NN / 聚类 NMI", "S13.2_kNN_metrics_summary.csv", "yes", "全部", "published"),
    ("几何-效用关联 (Spearman)", "S20.5_model_level_table.csv", "yes", "全部", "published"),
    ("目标检索 (R@1/mAP)", "S13.4_retrieval_evaluation.csv", "yes", "29 个非缺陷", "published"),
    ("目标检索的序列屏蔽重算", "T1_series_main.csv", "yes", "29 个非缺陷", "r19_01"),
    ("方差分解 (规格敏感)", "T3_variance_specs.csv", "yes", "30/31/32", "r19_03"),
    ("裁剪条件链路 (R3<->mAP)", "T6_crop_task.csv", "yes", "8 个代表", "r19_06"),
    ("场景分组划分", "T5_scene_grouped.csv", "yes", "8 个代表", "r19_05"),
    ("跨数据集迁移", "T5_transfer.csv", "yes", "8 个代表", "r19_05"),
]


def backend_of(model_key):
    """model_key -> (backend, entry_point)。

    Satlas 的 SwinB（Sentinel2_/Aerial_）、SatMAEPP、SelectiveMAE、GFM、RSP-VitAEv2
    在论文的提取脚本里都走 HuggingFace transformers 路径，所以兜底给 hf_proc；
    实测时 `probe_one` 会用模型对象上记录的真实入口名覆盖这一列。
    """
    k = model_key.lower()
    for sub, b, ep in BACKENDS:
        if sub in k:
            return b, ep
    return "hf_proc", "transformers_extract_features"


def load_extractor():
    import sys

    if C.REPO not in sys.path:
        sys.path.insert(0, C.REPO)
    # 提取脚本在模块级 import libraries.*，必须由 C.load_repo_module 补齐
    # sys.path 与 cwd，否则换机器后会报 No module named 'libraries'。
    return C.load_repo_module(
        "00_Step1_VFM_classification_extraction_features.py", "ext19")


def _images(dataset="AID", per_class=1, seed=20261119):
    """固定的一小批图，用来做确定性与 token 结构检查。"""
    classes, files = C.scan_class_dataset(dataset)
    out = []
    for c in classes:
        fs = files[c][:max(1, per_class)]
        out += [os.path.join(C.DATA, dataset, c, f) for f in fs]
    return out[:64]


def _transform(ext):
    from torchvision import transforms
    return transforms.Compose([
        transforms.Resize((ext.IMAGE_SIZE, ext.IMAGE_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=ext.IMAGE_MEAN, std=ext.IMAGE_STD)])


def _batch(paths, ext, device):
    import torch
    from PIL import Image
    tf = _transform(ext)
    return torch.stack([tf(Image.open(p).convert("RGB")) for p in paths]).to(device)


def _pick(out):
    t = getattr(out, "last_hidden_state", None)
    if t is None:
        hs = getattr(out, "hidden_states", None)
        if hs is None:
            raise RuntimeError("output %s 不含 token 张量" % type(out).__name__)
        t = hs[-1]
    if t.dim() == 4:
        t = t.flatten(2).transpose(1, 2)
    return t


def published_pool(tokens, backend, model_key):
    """复刻论文的读出规则，返回 (feature, cls_removed, n_pooled, registers,
    spatial_order_restored)。"""
    n = tokens.shape[1]
    ps = _perfect_square(n)
    if backend == "hf_dinov3":
        regs = REGISTERS.get("dinov3", 4)
        keep = tokens[:, 1 + regs:, :]
        return keep.mean(1), 1, keep.shape[1], regs, 1
    if backend == "mtp":
        # RVSA_MTP.forward 输出纯 patch 序列，没有 class token
        return tokens.mean(1), 0, n, 0, 1
    if backend in ("hf_proc", "timm"):
        if ps is None and n > 1:
            keep = tokens[:, 1:, :]
            return keep.mean(1), 1, keep.shape[1], 0, 1
        return tokens.mean(1), 0, n, 0, 1
    return tokens.mean(1), 0, n, 0, 1


def _perfect_square(n):
    r = int(round(n ** 0.5))
    return r if r * r == n else None


class MaskProbe:
    """在 forward 期间截获模型内部生成的随机遮蔽噪声。

    MAE 系在 `eval()` 下仍会 `torch.rand(...)` 生成遮蔽位置，这既让前向不确定，
    也意味着 encoder 只编码可见 patch。这里不改模型行为，只在 forward 期间
    临时替换 `torch.rand`/`torch.randn`，记录被申请的 shape，事后还原。
    """

    def __init__(self):
        self.shapes = []
        self._orig = None

    def __enter__(self):
        if not HAS_TORCH:
            return self
        self._orig_rand = torch.rand
        self._orig_randn = torch.randn
        rec = self

        def rand(*a, **k):
            t = rec._orig_rand(*a, **k)
            rec.shapes.append(tuple(t.shape))
            return t

        def randn(*a, **k):
            t = rec._orig_randn(*a, **k)
            rec.shapes.append(tuple(t.shape))
            return t

        torch.rand = rand
        torch.randn = randn
        return self

    def __exit__(self, *exc):
        if not HAS_TORCH:
            return False
        torch.rand = self._orig_rand
        torch.randn = self._orig_randn
        return False

    def mask_shape(self, batch, n_patches):
        for s in self.shapes:
            if len(s) == 2 and s[0] == batch and s[1] == n_patches:
                return s
        return None


def probe_one(model_key, ext, device, paths, cfg):
    """单个 checkpoint 的读出记录。失败时返回 note，不抛异常。"""
    rec = {"model": model_key, "backend": "", "entry_point": "",
           "mask_ratio_at_eval": 0.0, "n_tokens_returned": "n/a",
           "n_tokens_pooled": "n/a", "cls_removed": "n/a",
           "registers_removed": "n/a", "spatial_order_restored": "n/a",
           "deterministic": "n/a", "repeat_cos_mean": "n/a",
           "repeat_cos_min": "n/a", "note": ""}
    notes = []
    b, ep = backend_of(model_key)
    rec["backend"] = b or "unknown"
    rec["entry_point"] = ep or "unknown"
    try:
        model, proc = _build(model_key, cfg, device, ext)
    except Exception as e:                                        # noqa: BLE001
        rec["note"] = "构建失败 %s: %s" % (type(e).__name__, str(e)[:180])
        return rec
    if model is None:
        rec["note"] = "该 checkpoint 无可用加载器"
        return rec
    rec["entry_point"] = getattr(model, "_r19_entry", rec["entry_point"])

    feats = []
    tokens_seen = None
    for k in range(2):
        try:
            with MaskProbe() as probe:
                t = _forward_tokens(model, proc, b, paths, device, ext, model_key)
        except Exception as e:                                    # noqa: BLE001
            rec["note"] = "前向失败 %s: %s" % (type(e).__name__, str(e)[:180])
            return rec
        tokens_seen = t
        f, cls_r, npool, regs, sporder = published_pool(t, b, model_key)
        rec["cls_removed"] = cls_r
        rec["registers_removed"] = regs
        rec["n_tokens_returned"] = int(t.shape[1])
        rec["n_tokens_pooled"] = int(npool)
        rec["spatial_order_restored"] = sporder
        feats.append(f / np.maximum(np.linalg.norm(f, axis=1, keepdims=True), 1e-12))
        if k == 0:
            ms = probe.mask_shape(len(paths), int(t.shape[1]))
            is_mae = any(s in model_key.lower() for s in MAE_LIKE)
            if ms is not None:
                ratio = None
                for kk in ("mask_ratio",):
                    ratio = getattr(getattr(model, "config", None), kk, None)
                    if ratio is None:
                        ratio = getattr(model, kk, None)
                if ratio is not None:
                    rec["mask_ratio_at_eval"] = float(ratio)
                    notes.append("mask_ratio 由 config 读出 %.3f，且 forward 期间确实"
                                 "生成了 (B,%d) 的遮蔽噪声张量" % (float(ratio),
                                                               int(t.shape[1])))
                else:
                    rec["mask_ratio_at_eval"] = "n/a"
                    notes.append("检测到 (B,%d) 遮蔽噪声张量，但读不到 config.mask_ratio"
                                 % int(t.shape[1]))
            elif is_mae:
                rec["mask_ratio_at_eval"] = "n/a"
                notes.append("属 MAE 系但未截获遮蔽噪声张量：该实现可能把遮蔽放在"
                             "forward 之外，需人工核对（见报告）")
            else:
                rec["mask_ratio_at_eval"] = 0.0
    a, bb = feats[0], feats[1]
    cos = (a * bb).sum(1)
    rec["repeat_cos_mean"] = float(cos.mean())
    rec["repeat_cos_min"] = float(cos.min())
    rec["deterministic"] = bool(cos.min() > 1.0 - 1e-6)
    if not rec["deterministic"]:
        notes.append("两次前向不一致（cos_min=%.6f）：eval() 下仍有随机性，"
                     "该 checkpoint 的单次特征不可复现，必须固定种子或多次平均"
                     % rec["repeat_cos_min"])
    rec["note"] = "；".join(notes)
    del tokens_seen
    return rec


def _build(model_key, cfg, device, ext):
    """按论文的加载器构建模型，并记下真实的入口函数名。"""
    name = cfg["model_name"]
    b, _ = backend_of(model_key)
    if b == "hf_dinov3":
        from utils.feature_extraction import init_huggingface_model
        m = init_huggingface_model(ext.CUSTOM_CACHE_DIR, name, device)
        m = m.eval()
        m._r19_entry = "dinov3_extract_features"
        return m, None
    if b in ("hf_proc",):
        from models.torch_model import init_transformers_model
        m, proc = init_transformers_model(ext.CUSTOM_CACHE_DIR, name,
                                          ext.IMAGE_SIZE, device)
        if m is None:
            raise RuntimeError("init_transformers_model 返回空模型")
        m = m.eval()
        m._r19_entry = "transformers_extract_features"
        return m, proc
    if b == "timm":
        from models.torch_model import init_timm_model
        m, _ = init_timm_model(ext.CUSTOM_CACHE_DIR, name, ext.IMAGE_SIZE, device)
        m = m.eval()
        m._r19_entry = "timm_extract_features"
        return m, None
    if b == "mtp":
        from models.torch_model import init_mtp_vit_model
        m, _ = init_mtp_vit_model(ext.TORCH_WEIGHTS_PATH, name, device)
        loaded = False
        try:
            if hasattr(m, "init_weights"):
                m.init_weights()
                loaded = True
        except Exception:                                         # noqa: BLE001
            pass
        m = m.to(device).eval()
        m._r19_entry = "RVSA_MTP.forward"
        m._r19_weights_loaded = loaded
        return m, None
    return None, None


def _forward_tokens(model, proc, backend, paths, device, ext, model_key):
    if backend == "hf_dinov3":
        with torch.no_grad():
            out = model(pixel_values=_batch(paths, ext, device),
                        output_hidden_states=True)
        return _pick(out).detach().cpu().numpy()
    if backend == "hf_proc":
        from PIL import Image
        imgs = [Image.open(p).convert("RGB") for p in paths]
        inp = proc(images=imgs, return_tensors="pt").to(device)
        with torch.no_grad():
            out = model(**inp, output_hidden_states=True)
        return _pick(out).detach().cpu().numpy()
    if backend == "timm":
        with torch.no_grad():
            t = model.forward_features(_batch(paths, ext, device))
        if t.dim() == 4:
            t = t.flatten(2).transpose(1, 2)
        return t.detach().cpu().numpy()
    if backend == "mtp":
        with torch.no_grad():
            t = model(_batch(paths, ext, device))
        return t.detach().cpu().numpy()
    raise RuntimeError("unknown backend %s" % backend)


# ---------------------------------------------------------------- 主流程
def main():
    ap = argparse.ArgumentParser(
        description="逐 checkpoint 的读出验收清单（需 torch）")
    ap.add_argument("--models", nargs="*", default=None)
    ap.add_argument("--dataset", default="AID", help="取样图的数据集")
    ap.add_argument("--per-class", type=int, default=1)
    ap.add_argument("--device", default="cuda")
    ap.add_argument("--seed", type=int, default=20261119)
    ap.add_argument("--out", default=None)
    ap.add_argument("--dry-run", action="store_true")
    args = ap.parse_args()
    C.set_out(args.out)
    C.log("r19_02 start  (seed=%d, device=%s, torch=%s)"
          % (args.seed, args.device, HAS_TORCH))
    C.preflight(("DATA", "OUT", "FEAT_CLS"), quiet=False)

    models = args.models or list(C.GROUP)
    if args.dry_run or not HAS_TORCH:
        if not HAS_TORCH:
            C.log("  本机无 torch：所有实测列写 n/a，只输出预期配置")
        rows = []
        for mk in models:
            b, ep = backend_of(mk)
            is_mae = any(s in mk.lower() for s in MAE_LIKE)
            rows.append({
                "model": mk, "backend": b or "unknown",
                "entry_point": ep or "unknown",
                "mask_ratio_at_eval": "n/a" if is_mae else 0.0,
                "n_tokens_returned": "n/a", "n_tokens_pooled": "n/a",
                "cls_removed": "n/a", "registers_removed": "n/a",
                "spatial_order_restored": "n/a",
                "deterministic": "n/a", "repeat_cos_mean": "n/a",
                "repeat_cos_min": "n/a",
                "note": ("dry-run：属 MAE 系，eval() 下的遮蔽比例必须实测" if is_mae
                         else "dry-run：预期 eval() 下无随机遮蔽"),
            })
            C.log("  %-28s backend=%-10s entry=%s"
                  % (mk, b or "?", ep or "?"))
        C.write_csv(os.path.join(C.OUT, "T2_readout_manifest.csv"), rows)
        _write_propagation(models)
        _write_tex(rows)
        _write_report(args, rows, models)
        C.log("dry-run 完成 -> %s" % C.OUT)
        return 0

    if args.device.startswith("cuda") and not torch.cuda.is_available():
        C.log("  cuda 不可用，降级到 cpu（会显著变慢；MAE 系的 64 张图前向约数分钟）")
        args.device = "cpu"
    ext = load_extractor()
    if ext is None:
        C.log("  找不到 00_Step1_VFM_classification_extraction_features.py")
        return 2
    paths = _images(args.dataset, args.per_class, args.seed)
    C.log("  取样 %d 张图（%s，每类 %d 张）" % (len(paths), args.dataset,
                                            args.per_class))
    import torch as _t
    rows = []
    for mk in models:
        cfg = ext.config.VFM_MODELS.get(mk)
        if cfg is None:
            C.log("  skip %s（不在 VFM_MODELS）" % mk)
            continue
        _t.manual_seed(args.seed)
        np.random.seed(args.seed)
        rec = probe_one(mk, ext, args.device, paths, cfg)
        rows.append(rec)
        C.log("  %-28s tokens=%s pooled=%s cls=%s regs=%s det=%s cos_min=%s  %s"
              % (mk, rec["n_tokens_returned"], rec["n_tokens_pooled"],
                 rec["cls_removed"], rec["registers_removed"],
                 rec["deterministic"], rec["repeat_cos_min"],
                 rec["note"][:60]))
        C.write_csv(os.path.join(C.OUT, "T2_readout_manifest.csv"), rows)
    _write_propagation(models)
    _write_tex(rows)
    _write_report(args, rows, models)
    C.log("r19_02 done -> %s" % C.OUT)
    return 0


def _write_propagation(models):
    rows = [{"analysis": a, "source_table": s, "affected": "yes",
             "n_checkpoints_effective": ("%d" % len([m for m in models
                                                     if m not in C.DEFECTIVE])
                                         if a.find("目标检索") >= 0 else len(models)),
             "n_datasets": ("6（检测）" if "检索" in a or "裁剪" in a or "迁移" in a
                            else "6（分类）"),
             "feature_version": v, "readout_config": "see T2_readout_manifest.csv"}
            for a, s, _aff, _n, v in PROPAGATION]
    C.write_csv(os.path.join(C.OUT, "T2_propagation.csv"), rows)


def _short_entry(ep):
    e = str(ep)
    return (e.replace("_extract_features", "").replace("transformers", "HF")
             .replace("dinov3", "DINOv3").replace("timm", "timm"))


def _write_tex(rows):
    header = ["Checkpoint", "Entry", "mask@eval", "Tok. ret.", "Tok. pooled",
              "CLS", "Regs", "Det.", "cos min"]
    out = []
    for r in rows:
        out.append([r["model"], _short_entry(r["entry_point"]),
                    C.tex_num(r["mask_ratio_at_eval"], 3)
                    if isinstance(r["mask_ratio_at_eval"], float) else "n/a",
                    str(r["n_tokens_returned"]), str(r["n_tokens_pooled"]),
                    str(r["cls_removed"]), str(r["registers_removed"]),
                    "y" if r["deterministic"] is True else
                    ("n" if r["deterministic"] is False else "n/a"),
                    C.tex_num(r["repeat_cos_min"], 6)
                    if isinstance(r["repeat_cos_min"], float) else "n/a"])
    note = ("Readout configuration and reproducibility for every checkpoint. "
            "\\texttt{Entry} abbreviates the forward path actually used: "
            "\\texttt{DINOv3} = \\texttt{dinov3\\_extract\\_features}, "
            "\\texttt{HF} = \\texttt{transformers\\_extract\\_features}, "
            "\\texttt{timm} = \\texttt{timm\\_extract\\_features}, "
            "\\texttt{RVSA\\_MTP} = \\texttt{RVSA\\_MTP.forward}; full names are in "
            "the CSV. \\texttt{mask@eval} is the fraction of patches randomly masked "
            "while the model is in evaluation mode (0 where there is no masking branch; "
            "n/a where it could not be measured). \\texttt{Det.} compares two "
            "independent forward passes over the same 64 images with different RNG seeds "
            "and requires $\\min_i\\cos(f_i^{(1)},f_i^{(2)})>1-10^{-6}$. "
            "The per-checkpoint \\texttt{spatial\\_order\\_restored} flag and the "
            "full entry-point names are in the CSV.")
    C.write_tex(os.path.join(C.OUT, "tab_readout.tex"), header, out,
                colspec="llrrrrrrr", caption=(
                    "Readout manifest: which forward path, which tokens, and whether "
                    "the resulting feature is reproducible."),
                label="tab:readout", note=note)


def _write_report(args, rows, models):
    L = ["# R19_02 读出验收清单\n"]
    L.append("种子 `%d`；取样 `%s` 每类 `%d` 张（最多 64 张）。torch=%s。\n"
             % (args.seed, args.dataset, args.per_class, HAS_TORCH))
    L.append("## 1. 这一列在回答什么\n")
    L.append("| 列 | 含义 | 为什么影响可比性 |")
    L.append("|---|---|---|")
    L.append("| `entry_point` | 实际调用哪个函数 | 四条路径丢的 token 不一样，"
             "同名指标不同含义 |")
    L.append("| `mask_ratio_at_eval` | eval() 下仍被随机遮蔽的 patch 比例 | "
             "大于 0 意味着特征带随机性，单次前向不可复现 |")
    L.append("| `n_tokens_returned` | encoder 序列长度 | 决定平均的样本数 |")
    L.append("| `n_tokens_pooled` | 真正进平均的 token 数 | 与上一列不同说明有 token 被丢 |")
    L.append("| `cls_removed` | 是否丢掉 class token | class token 与 patch mean "
             "是两个不同的 global 表示 |")
    L.append("| `registers_removed` | 丢掉几个 register token | DINOv3 是 4 个，"
             "漏掉会把寄存器混进 patch mean |")
    L.append("| `spatial_order_restored` | 池化前是否恢复 2D patch 次序 | "
             "对均值池化无影响；对任何位置相关读出（局部池化、注意力图）有影响 |")
    L.append("| `deterministic` / `repeat_cos_min` | 两次独立前向的一致性 | "
             "不一致就必须固定种子或多次平均后再算指标 |")
    L.append("")
    L.append("## 2. 结果\n")
    L.append("| checkpoint | backend | entry | mask@eval | tokens | pooled | "
             "CLS | regs | spatial | det | cos_min |")
    L.append("|---|---|---|---|---|---|---|---|---|---|---|")
    for r in rows:
        L.append("| %s | %s | %s | %s | %s | %s | %s | %s | %s | %s | %s |"
                 % (r["model"], r["backend"], r["entry_point"],
                    r["mask_ratio_at_eval"], r["n_tokens_returned"],
                    r["n_tokens_pooled"], r["cls_removed"],
                    r["registers_removed"], r["spatial_order_restored"],
                    r["deterministic"], r["repeat_cos_min"]))
    L.append("")
    nd = [r for r in rows if r["deterministic"] is False]
    if nd:
        L.append("### 非确定的 checkpoint（%d 个）\n" % len(nd))
        for r in nd:
            L.append("- `%s`：cos_min = %s。%s" % (r["model"], r["repeat_cos_min"],
                                                  r["note"]))
        L.append("")
    L.append("## 3. 传播范围（T2_propagation.csv）\n")
    L.append("下表列出\"读出配置一变就需要重算\"的全部分析项。"
             "写正文时若只声明\"用 patch mean\"而不给 token 口径，"
             "这些表全部无法复核。\n")
    L.append("| 分析项 | 来源表 | 有效 checkpoint 数 | 数据集 | 特征版本 |")
    L.append("|---|---|---|---|---|")
    for a, s, _af, n, v in PROPAGATION:
        L.append("| %s | %s | %s | %s | %s |" % (a, s, n,
                                                "6（检测）" if ("检索" in a or
                                                               "裁剪" in a or
                                                               "迁移" in a)
                                                else "6（分类）", v))
    L.append("")
    L.append("## 4. 本机未验证的部分\n")
    if not HAS_TORCH:
        L.append("编写环境没有 torch，因此下列内容**完全未实测**：\n")
        L.append("- 32 个 checkpoint 的 token 结构（`n_tokens_returned` / "
                 "`n_tokens_pooled` / `cls_removed` / `registers_removed`）")
        L.append("- `mask_ratio_at_eval`：MAE 系在 eval() 下是否仍遮蔽、比例多少")
        L.append("- `deterministic` / `repeat_cos_min`：两次前向的一致性")
        L.append("- 真实 `entry_point`（RVSA_MTP 等专用加载器在 build 时才确定）")
        L.append("\n这些列目前在 CSV 里全部是 `n/a`。**不得把它们当作已知值写进正文。**")
    else:
        L.append("已尝试实测；失败或被跳过的行见 CSV 的 `note` 列。")
    L.append("")
    L.append("## 5. 局限\n")
    L.append("- 确定性判据用固定阈值 `1-1e-6`。GPU 上非确定性卷积/注意力的"
             "cos 差异可能落在 1e-7 量级，阈值过严会误报；换机器时先跑一遍看基线。")
    L.append("- 遮蔽探测靠临时替换 `torch.rand/randn`。若某实现用 "
             "`torch.empty(...).uniform_()` 或 numpy 生成遮蔽，探测不到，"
             "会给出 `n/a` 而不是 0——看到 `n/a` 要人工核对，不要读成\"没有遮蔽\"。")
    L.append("- 64 张图只够判定确定性，不足以估计读出对指标的影响幅度；"
             "后者要用 r03 那套\"同一批图三种读出\"的对比。\n")
    with open(os.path.join(C.OUT, "R19_02_report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(L))
    C.log("  wrote R19_02_report.md")


if __name__ == "__main__":
    raise SystemExit(C.run_step(main))
