"""r20_03：读出（readout）路径的静态审计，第 0 个 token 到底是什么。

要回答的问题只有一个，但它决定了"冻结特征的 CLS 与 patch-mean 谁更好"这一整段
论证是否成立：**token 序列的第 0 位是不是全局 token（CLS）？**

三种可能，必须机器可判：
* ``global_token``    ：第 0 位确为 CLS（DINOv3 的 CLS+4 registers、BEiT 的 CLS）；
* ``first_patch_token``：没有 CLS，第 0 位是第一个 patch（MTP/RVSA 就是这种）；
* ``pooled_only``     ：CNN，输出已是池化向量，没有 token 序列（ConvNeXt）。

证据有三层，互相独立，本脚本把它们并列写进 CSV，读者可自行判断：
1. **声明层**：``01_extraction_audit/common.py`` 里每个 family 的
   ``Loaded(..., n_prefix=, has_cls=)`` 声明（正则 + 括号配平抽取，附行号）。
2. **结构层**：``libraries/MTP/vit_rvsa_mtp.py`` 的 AST 审计
   （类内是否定义 ``cls_token``、``pos_embed`` 是否含 CLS 位、``forward_features``
   是否 cat 了 CLS）。
3. **实测层**：``revision_out/E_readout_sensitivity.csv`` 的 k-NN Top-1
   （同一模型同一数据，「cls」读出与「patch_mean」读出的差距）。

判据：MTP-ViT-B 必须判为 ``first_patch_token``（声明层说它有 CLS，结构层说没有，
实测层 cls 读出比 patch_mean 低 30 个点，三层冲突时以结构与实测为准）。

本脚本**不加载权重、不需要 torch**，纯静态 + 读归档表。
"""
from __future__ import annotations

import argparse
import ast
import os
import re
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import r20_00_common as R                                        # noqa: E402

C, S = R.C, R.S

R09 = os.path.join(R.REPO, "01_extraction_audit", "common.py")
MTP = os.path.join(R.PROJECT_ROOT, "libraries", "MTP", "vit_rvsa_mtp.py")
READOUT = os.path.join(R.REPO, "revision_out", "E_readout_sensitivity.csv")

# 实测层判据：cls 读出比 patch_mean 低这么多点，说明"cls 位"其实是个 patch
GAP_SUSPECT = -10.0


def _lines(path):
    with open(path, encoding="utf-8", errors="replace") as f:
        return f.read().splitlines()


# ---------------------------------------------------------------- 声明层
def _loaded_calls(path):
    """抽出源码里所有 ``Loaded(...)`` 调用，连同它所在的分支条件与行号。

    不用正则一把梭：``Loaded(...)`` 经常跨行且含嵌套括号（``note=f"..."``），
    这里做**括号配平**扫描，比正则稳。
    """
    src = open(path, encoding="utf-8", errors="replace").read()
    lines = src.splitlines()
    calls = []
    for m in re.finditer(r"Loaded\(", src):
        i = m.end()
        depth = 1
        while i < len(src) and depth:
            if src[i] == "(":
                depth += 1
            elif src[i] == ")":
                depth -= 1
            i += 1
        body = src[m.end():i - 1]
        line_no = src[:m.start()].count("\n") + 1
        # 定位所属分支：先找**所属函数**（向上遇到 `def x(` 为止），
        # 若该函数不是 load()，则这个 Loaded 属于某个专用加载器（如 _load_gfm），
        # 直接用函数名归类；否则取 load() 体内**缩进正好 4 空格**的 `if ...:`。
        # 不做这一步的话，_load_gfm 里的 `if core_missing:` 会被当成分支条件，
# family 判成 hf，实测踩过。
        func = ""
        branch_if = ""
        for k in range(line_no - 1, max(0, line_no - 200), -1):
            ln = lines[k - 1] if k - 1 <= len(lines) else ""
            if ln.startswith("def "):
                func = ln[4:ln.find("(")].strip()
                break
            if (not branch_if and ln.startswith("    if ")
                    and not ln.startswith("     ") and ln.rstrip().endswith(":")):
                branch_if = ln.strip()[3:-1]
        cond = branch_if if func in ("load", "", "init") else "<%s>" % func
        n_prefix = re.search(r"n_prefix\s*=\s*([^,\n)]+)", body)
        has_cls = re.search(r"has_cls\s*=\s*([^,\n)]+)", body)
        kind = re.search(r'"([a-z0-9_]+)"', body)   # Loaded(..., "<kind>", ...)
        calls.append({
            "line": line_no,
            "cond": re.sub(r"\s+", " ", cond).strip(),
            "n_prefix": (n_prefix.group(1).strip() if n_prefix else ""),
            "has_cls": (has_cls.group(1).strip() if has_cls else ""),
            "kind": (kind.group(1) if kind else ""),
            "body": re.sub(r"\s+", " ", body)[:160],
        })
    return calls


FAMILY_OF_KEY = [
    ("gfm", "gfm"), ("dinov3", "dinov3"), ("selectivemae", "selmae"),
    ("mtp_vit", "mtp"), ("satmaepp", "satmaepp"), ("sentinel2_swin", "satlas"),
    ("aerial_swin", "satlas"), ("rsp", "rsp"), ("resnet", "rsp"),
]


def family_of(model_key):
    """模型名 -> family 名（与 01_extraction_audit/common.py 的 load() 分支同名）。"""
    k = model_key.lower()
    for pat, fam in FAMILY_OF_KEY:
        if pat in k:
            return fam
    if "convnext" in k:
        return "convnext_hf"
    return "transformers_hf"          # ViT / ViT-MAE / BEiT / Swin-v2 走 HF 分支


def family_table(calls):
    """把 Loaded(...) 调用折成 family 级声明表（family 名与 load() 分支同名）。"""
    out = {}
    for c in calls:
        cond = c["cond"]
        if cond.startswith("<"):
            fam = "_load_gfm" if "gfm" in cond else cond.strip("<>")
        elif "gfm" in cond:
            fam = "gfm"
        elif "dinov3" in cond:
            fam = "dinov3"
        elif "selectivemae" in cond:
            fam = "selmae"
        elif "mtp_vit" in cond:
            fam = "mtp"
        elif "satmaepp" in cond:
            fam = "satmaepp"
        elif "sentinel2_swin" in cond or "aerial_swin" in cond:
            fam = "satlas"
        elif "rsp" in cond or "resnet" in cond:
            fam = "rsp"
        else:
            fam = "hf"          # 兜底 HF 分支（ViT/BEiT/MAE/Swin-v2/ConvNeXt）
        rec = {"family": fam, "n_prefix_declared": c["n_prefix"],
               "has_cls_declared": c["has_cls"],
               "evidence": "01_extraction_audit/common.py:L%d  Loaded(kind=%s, "
                           "n_prefix=%s, has_cls=%s)"
                           % (c["line"], c["kind"], c["n_prefix"], c["has_cls"])}
        if fam == "hf":
            rec["evidence"] += ("；同分支用 is_cnn = \"convnext\" in key 区分，"
                                "CNN 走 has_cls=False")
        out.setdefault(fam, rec)
    return out


# ---------------------------------------------------------------- 结构层（AST）
def _self_attrs(func):
    """一个函数体里 ``self.X = ...`` 的 X 集合，附带行号。"""
    got = {}
    for node in ast.walk(func):
        if isinstance(node, (ast.Assign, ast.AnnAssign)):
            tgts = node.targets if isinstance(node, ast.Assign) else [node.target]
            for t in tgts:
                if (isinstance(t, ast.Attribute) and isinstance(t.value, ast.Name)
                        and t.value.id == "self"):
                    got.setdefault(t.attr, node.lineno)
    return got


def audit_mtp_module(path=MTP):
    """RVSA_MTP 的结构审计。返回证据字典。"""
    if not os.path.isfile(path):
        return {"available": False, "why": "文件不存在：%s" % path}
    src = open(path, encoding="utf-8", errors="replace").read()
    tree = ast.parse(src)
    cls = next((n for n in tree.body
                if isinstance(n, ast.ClassDef) and n.name == "RVSA_MTP"), None)
    if cls is None:
        return {"available": False, "why": "未找到 class RVSA_MTP"}
    init = next((n for n in cls.body
                 if isinstance(n, ast.FunctionDef) and n.name == "__init__"), None)
    ff = next((n for n in cls.body
               if isinstance(n, ast.FunctionDef) and n.name == "forward_features"), None)
    attrs = _self_attrs(init) if init else {}
    has_cls_attr = "cls_token" in attrs
    # pos_embed 的形状参数
    pos_src = ""
    pos_line = None
    has_pos_plus1 = False
    if init:
        for node in ast.walk(init):
            if (isinstance(node, ast.Assign)
                    and isinstance(node.targets[0], ast.Attribute)
                    and isinstance(node.targets[0].value, ast.Name)
                    and node.targets[0].value.id == "self"
                    and node.targets[0].attr == "pos_embed"):
                pos_src = ast.unparse(node.value)
                has_pos_plus1 = bool(re.search(r"num_patches\s*\+\s*\d", pos_src))
                pos_line = node.lineno
                break
    # forward_features 是否拼接 CLS
    cat_used = False
    ff_ret = ""
    if ff:
        for node in ast.walk(ff):
            if isinstance(node, ast.Call):
                fn = node.func
                name = getattr(fn, "attr", getattr(fn, "id", ""))
                if name in ("cat", "concatenate"):
                    cat_used = True
        rets = [ast.unparse(n.value) for n in ast.walk(ff)
                if isinstance(n, ast.Return) and n.value is not None]
        ff_ret = rets[-1] if rets else ""
    # load_pretrained 里 num_extra_tokens 的判据（动态证据）
    extra = ""
    for node in ast.walk(tree):
        if isinstance(node, ast.If):
            t = ast.unparse(node.test)
            if "cls_token" in t:
                extra = "L%d: %s" % (node.lineno, t)
                break
    return {"available": True, "has_cls_attr": has_cls_attr,
            "cls_attr_lineno": attrs.get("cls_token"),
            "pos_embed_expr": pos_src,
            "pos_embed_lineno": pos_line,
            "pos_embed_has_plus1": has_pos_plus1,
            "forward_cat_cls": cat_used,
            "forward_return": ff_ret,
            "extra_tokens_test": extra,
            "n_self_attrs": len(attrs)}


def mtp_evidence(mod):
    if not mod.get("available"):
        return "结构审计不可用（%s）" % mod.get("why"), None
    ev = ("libraries/MTP/vit_rvsa_mtp.py: class RVSA_MTP __init__ 未定义 self.cls_token；"
          "pos_embed = %s（无 +1 的 CLS 位，L%s）；forward_features 末尾返回 %s，"
          "未见 cat/concatenate 拼接 CLS"
          % (mod["pos_embed_expr"], mod["pos_embed_lineno"], mod["forward_return"]))
    if mod["extra_tokens_test"]:
        ev += "；load_pretrained 用 `%s` 动态判定 extra token" % mod["extra_tokens_test"]
    return ev, mod["has_cls_attr"]


# ---------------------------------------------------------------- 实测层
def read_readout(path=READOUT):
    """-> (原始行, {model: {dataset: {readout: kNN}}}, {(model,dataset): n_images})"""
    rows = C.read_csv_num(path)
    out, nimg = {}, {}
    for r in rows:
        out.setdefault(r["model"], {}).setdefault(r["dataset"], {})[r["readout"]] = \
            float(r["knn_top1"])
        if r.get("n_images") not in (None, "n/a", ""):
            nimg[(r["model"], r["dataset"])] = int(float(r["n_images"]))
    return rows, out, nimg


def interpret(family, has_cls_declared, mod_has_cls, gap):
    """机器可判的三分类。规则顺序即优先级：结构层 > 实测层 > 声明层。"""
    if family.startswith("convnext") or family == "pooled":
        return "pooled_only"
    if mod_has_cls is False:                     # 结构层直接否定
        return "first_patch_token"
    if not has_cls_declared:
        return "first_patch_token"
    if gap is None:
        return "global_token"                    # 声明有 CLS 且无实测反例
    return "global_token" if gap > GAP_SUSPECT else "first_patch_token"


def build(args):
    calls = _loaded_calls(R09)
    fam = family_table(calls)
    mod = audit_mtp_module(MTP)
    mtp_ev, mtp_has_cls = mtp_evidence(mod)
    rows_raw, knn, nimg = read_readout(READOUT)

    models = sorted(knn)
    datasets = sorted({d for m in knn for d in knn[m]})
    out, out_by_ds = [], []
    for model in models:
        f = family_of(model)
        fam_key = "hf" if f in ("transformers_hf", "convnext_hf", "hf") else f
        if f == "satmaepp":
            fam_key = "rsp"
        decl = fam.get(fam_key)
        n_prefix = decl["n_prefix_declared"] if decl else "?"
        has_cls = decl["has_cls_declared"] if decl else "?"
        if f == "convnext_hf":
            has_cls = "False"
        declared_bool = (str(has_cls).strip().lower() not in ("false", "0"))
        if f == "mtp":
            ev, mod_has = mtp_ev, mtp_has_cls
        else:
            ev = decl["evidence"] if decl else "未找到声明"
            mod_has = None                        # HF / CNN：模块不在本仓库可控范围
        # 主表用 AID（论文 §readout 引用的就是 AID 的数）
        k = knn[model].get("AID", {})
        cls_k = k.get("cls")
        pat_k = k.get("patch_mean")
        all_k = k.get("all_mean")
        gap = (cls_k - pat_k) if (cls_k is not None and pat_k is not None) else None
        interp = interpret(f, declared_bool, mod_has, gap)
        out.append({
            "model": model, "family": f,
            "n_prefix_declared": n_prefix,
            "has_cls_declared": has_cls,
            "has_cls_token_in_module": ("yes" if mod_has else
                                        "no" if mod_has is False else
                                        "unknown(HF/CNN，模块不在本仓库)"),
            "evidence": ev,
            "readout_cls_knn": cls_k if cls_k is not None else "n/a",
            "readout_patch_mean_knn": pat_k if pat_k is not None else "n/a",
            "readout_all_mean_knn": all_k if all_k is not None else "n/a",
            "interpretation": interp,
            # 追加列
            "dataset_used": "AID",
            "cls_minus_patch_knn": gap if gap is not None else "n/a",
            "empirical_flag": ("cls_readout_looks_like_a_patch"
                               if (gap is not None and gap < GAP_SUSPECT)
                               else "consistent"),
            "n_images": nimg.get((model, "AID"), "n/a"),
        })
        for ds in datasets:
            kk = knn[model].get(ds, {})
            out_by_ds.append({"model": model, "family": f, "dataset": ds,
                              "interpretation": interp,
                              "readout_cls_knn": kk.get("cls", "n/a"),
                              "readout_patch_mean_knn": kk.get("patch_mean", "n/a"),
                              "readout_all_mean_knn": kk.get("all_mean", "n/a"),
                              "readout_pooled_knn": kk.get("pooled", "n/a")})
    fam_rows = [dict(v) for v in fam.values()]
    if mod.get("available"):
        fam_rows.append({
            "family": "mtp（结构层修正）",
            "n_prefix_declared": "1（源码声明）",
            "has_cls_declared": "True（源码声明）",
            "evidence": mtp_ev})
    return out, out_by_ds, fam_rows, mod


def part_judge(rows, mod):
    print("\n=== 判据核对 ===")
    chk = []
    by = {r["model"]: r for r in rows}
    m = by.get("MTP_ViT_B_RVSA")
    if m:
        chk.append(R.check("MTP_ViT_B_RVSA.interpretation", m["interpretation"],
                           "first_patch_token", tol=0))
        chk.append(R.check("MTP_ViT_B_RVSA.readout_cls_knn (AID)", m["readout_cls_knn"],
                           63.11, tol=0.01))
        chk.append(R.check("MTP_ViT_B_RVSA.readout_patch_mean_knn (AID)",
                           m["readout_patch_mean_knn"], 93.02, tol=0.01))
        chk.append(R.check("MTP_ViT_B_RVSA.readout_all_mean_knn (AID)",
                           m["readout_all_mean_knn"], 92.98, tol=0.01))
    else:
        print("  [WARN] E_readout_sensitivity.csv 里没有 MTP_ViT_B_RVSA")
    for name in ("DINOv3-ViT-Base-lvd1689m", "DINOv3-ViT-Large-lvd1689m",
                 "microsoft-beit-base"):
        r = by.get(name)
        if r:
            chk.append(R.check("%s.interpretation" % name, r["interpretation"],
                               "global_token", tol=0))
    c = by.get("facebook-convnext-large")
    if c:
        chk.append(R.check("facebook-convnext-large.interpretation",
                           c["interpretation"], "pooled_only", tol=0))
    if mod.get("available"):
        chk.append(R.check("RVSA_MTP 未定义 self.cls_token",
                           "no" if not mod["has_cls_attr"] else "yes", "no", tol=0))
        chk.append(R.check("pos_embed 无 +1 CLS 位",
                           "no" if not mod["pos_embed_has_plus1"] else "yes", "no", tol=0))
        chk.append(R.check("forward_features 不拼 CLS",
                           "no" if not mod["forward_cat_cls"] else "yes", "no", tol=0))
    n_pass, n_tot = R.result_block(chk)
    return n_pass, n_tot


def main(argv=None):
    ap = argparse.ArgumentParser(description="读出路径静态审计：第 0 个 token 是什么")
    ap.add_argument("--show-evidence", action="store_true",
                    help="打印全部 Loaded(...) 调用与结构审计明细")
    args = ap.parse_args(argv)
    print("r20_03 readout/token 审计（不加载权重）")
    for p, tag in ((R09, "01_extraction_audit/common.py"), (MTP, "vit_rvsa_mtp.py"),
                   (READOUT, "E_readout_sensitivity.csv")):
        print("  %-34s %s" % (tag, "OK" if os.path.isfile(p) else "MISSING %s" % p))
    rows, rows_ds, fam_rows, mod = build(args)
    if args.show_evidence:
        print("\n  —— 声明层：所有 Loaded(...) 调用 ——")
        for c in _loaded_calls(R09):
            print("   L%-5d %-28s n_prefix=%-4s has_cls=%-9s kind=%s"
                  % (c["line"], c["cond"][:28], c["n_prefix"], c["has_cls"], c["kind"]))
        print("\n  —— 结构层：RVSA_MTP ——")
        for k, v in mod.items():
            print("   %-24s %s" % (k, v))
    if not rows:
        print("[FATAL] 读出审计没有任何行：READOUT=%s 不存在或为空，拒绝写出空表。" % READOUT)
        return 2
    R.write_csv("T5_readout_audit.csv", rows,
                keys=["model", "family", "n_prefix_declared", "has_cls_declared",
                      "has_cls_token_in_module", "evidence", "readout_cls_knn",
                      "readout_patch_mean_knn", "readout_all_mean_knn",
                      "interpretation", "dataset_used", "cls_minus_patch_knn",
                      "empirical_flag", "n_images"])
    R.write_csv("T5_readout_audit_by_dataset.csv", rows_ds,
                keys=["model", "family", "dataset", "interpretation",
                      "readout_cls_knn", "readout_patch_mean_knn",
                      "readout_all_mean_knn", "readout_pooled_knn"])
    R.write_csv("T5_family_prefix_declarations.csv", fam_rows,
                keys=["family", "n_prefix_declared", "has_cls_declared", "evidence"])
    print("\n  读出审计（AID，k-NN Top-1）：")
    for r in rows:
        print("   %-30s %-12s n_prefix=%-3s has_cls=%-6s cls=%-7s patch=%-7s "
              "all=%-7s -> %s"
              % (r["model"], r["family"], r["n_prefix_declared"],
                 r["has_cls_declared"], R.fmt(r["readout_cls_knn"], 2),
                 R.fmt(r["readout_patch_mean_knn"], 2),
                 R.fmt(r["readout_all_mean_knn"], 2), r["interpretation"]))
    n_pass, n_tot = part_judge(rows, mod)
    return 0 if (n_tot and n_pass == n_tot) else 1


if __name__ == "__main__":
    raise SystemExit(main())
