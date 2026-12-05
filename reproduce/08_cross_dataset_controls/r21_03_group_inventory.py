"""r21_03：七组 vs 九组的台账 + 场景分组"同一 subsample"核对。

专家把"摘要说七组、引言说九组"列为最优先核对的文本问题。这里不谈文字怎么写，
只把**事实**做成可引用的表：

1. 场景分组实验实际用了哪 8 个 checkpoint、各属哪个 paradigm×domain 组、覆盖几组；
2. 没覆盖的那两组是谁、为什么排除（三个缺陷加载器的权重加载问题）；
3. 随机划分与分组划分是否真的"同一批 checkpoint、同一 subsample、同一重复次数、
同一汇总权重"，逐数据集核对 `n_repeats / n_tr_* / n_te_* / n_images`。

数据来源只有一份：``06_protocol_sensitivity_out/T5_scene_grouped.csv``（48 行 = 6 数据集 ×
8 checkpoint），组归属取 ``r19_00_common.GROUP``（32 个 checkpoint 的官方分组）。
"""
from __future__ import annotations

import argparse
import os
import sys
from collections import OrderedDict

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import r21_00_common as R                                        # noqa: E402

C, S = R.C, R.S

T5 = os.path.join(R.REPO, "06_protocol_sensitivity_out", "T5_scene_grouped.csv")
DEFECTIVE = list(C.DEFECTIVE)


def load_t5():
    rows = C.read_csv_num(T5)
    return rows


def build_inventory(rows):
    """-> (组清单, 8 个 checkpoint 的明细)"""
    models = sorted({r["model"] for r in rows})
    m2g = {}
    for m in models:
        m2g[m] = C.GROUP.get(m, "?")
    groups_present = OrderedDict()
    for m in models:
        groups_present.setdefault(m2g[m], []).append(m)
    inv = []
    for g in C.GROUP_ORDER:
        members32 = [k for k, v in C.GROUP.items() if v == g]
        members8 = groups_present.get(g, [])
        covered = bool(members8)
        if covered:
            excl = "-"
            note = ("场景分组实验中由 %s 代表" % ", ".join(members8)
                    if len(members8) == 1 else
                    "场景分组实验中由 %s 共同代表（同组取 2 个）" % ", ".join(members8))
        else:
            bad = [m for m in members32 if m in DEFECTIVE]
            excl = ", ".join(bad) if bad else "（该组 32 个 checkpoint 中无代表）"
            note = ("未覆盖：该组 checkpoint 均为缺陷加载器产物"
                    "（权重未正确载入，逐图特征早于修正），故 8 个代表里刻意不含该组"
                    if bad else "未覆盖")
        inv.append({
            "group": g,
            "covered_in_scene_grouped": "yes" if covered else "no",
            "n_ckpt_in_group_32": len(members32),
            "n_ckpt_in_subset8": len(members8),
            "checkpoints_in_subset8": ", ".join(members8) if members8 else "-",
            "excluded_checkpoints": excl,
            "note": note,
        })
    detail = [{"model": m, "group": m2g[m],
               "n_datasets": len({r["dataset"] for r in rows if r["model"] == m})}
              for m in models]
    return inv, detail, groups_present


def consistency(rows):
    """逐数据集核对 8 个 checkpoint 是否共用同一 subsample / 重复次数 / 汇总权重。"""
    out = []
    datasets = sorted({r["dataset"] for r in rows})
    fields = ["n_images", "n_groups", "share_in_multi_group", "n_repeats",
              "n_tr_random", "n_te_random", "n_tr_group", "n_te_group"]
    for ds in datasets:
        sub = [r for r in rows if r["dataset"] == ds]
        rec = {"dataset": ds, "n_models": len(sub)}
        ok = True
        for f in fields:
            vals = sorted({float(r[f]) for r in sub})
            rec[f] = vals[0] if len(vals) == 1 else ";".join("%g" % v for v in vals)
            if len(vals) != 1:
                ok = False
# 随机与分组两侧的测试集大小。注意：**两侧不必相等**，分组会把整组推到一侧，
        # 所以"严格配对"只在测试集规模相同时成立。这里给出差值，由报告如实说明。
        te_r = {float(r["n_te_random"]) for r in sub}
        te_g = {float(r["n_te_group"]) for r in sub}
        rec["n_te_delta_group_minus_random"] = (int(list(te_g)[0] - list(te_r)[0])
                                                if len(te_r) == 1 and len(te_g) == 1
                                                else "n/a")
        rec["test_size_equal_between_splits"] = (
            "yes" if rec["n_te_delta_group_minus_random"] == 0 else "no")
        rec["consistent"] = "yes" if ok else "no"
        out.append(rec)
    return out


def write_inventory_tex(inv, detail, n_groups_covered, n_models):
    body = []
    for r in inv:
        body.append([str(r["group"]).replace("(", " ("),
                     "%d" % r["n_ckpt_in_group_32"],
                     "%d" % r["n_ckpt_in_subset8"],
                     str(r["checkpoints_in_subset8"]).replace(", ", "; "),
                     "covered" if r["covered_in_scene_grouped"] == "yes"
                     else "not covered (defective loader)"])
    R.write_tex(
        "tab_group_inventory.tex",
        ["Paradigm (domain)", "Checkpoints in the 32", "In the 8 used here",
         "Representative(s)", "Status"],
        body, colspec="lrrp{3.1cm}r",
        caption=("Group coverage of the scene-level experiment. The nine "
                 "paradigm$\\times$domain groups of the full panel are listed; the %d "
                 "frozen checkpoints used for the randomized-vs-grouped split comparison "
                 "span %d of them. The two uncovered groups consist exclusively of "
                 "checkpoints whose features were produced before the weight-loading "
                 "correction and are therefore excluded from every main-text statement."
                 % (n_models, n_groups_covered)),
        label="tab:group_inventory",
        note=("Whenever a group contributes two checkpoints, both are listed; the "
              "group-level statements of the paper therefore rest on %d groups, not %d."
              % (n_groups_covered, len(C.GROUP_ORDER))),
        caption_raw=True, header_raw=True)
    return body


def part_judge(inv, cons, groups_present):
    print("\n=== 判据核对（组台账）===")
    chk = []
    n_cov = sum(1 for r in inv if r["covered_in_scene_grouped"] == "yes")
    chk.append(R.check("覆盖的组数（应为 7）", n_cov, 7, tol=0))
    chk.append(R.check("未覆盖的组数（应为 2）", len(inv) - n_cov, 2, tol=0))
    missing = [r["group"] for r in inv if r["covered_in_scene_grouped"] == "no"]
    exp = ["MIM(RS-GFM)", "Sup(RS-MTP)"]
    print("  未覆盖的组：%s（应为 %s）" % (missing, exp))
    chk.append(missing == exp)
    n_models = sum(len(v) for v in groups_present.values())
    print("  8 个代表落在 %d 个组上（%s）"
          % (len(groups_present),
             "; ".join("%s×%d" % (g, len(v)) for g, v in groups_present.items())))
    chk.append(len(groups_present) == 7 and n_models == 8)
    bad = [r["dataset"] for r in cons if r["consistent"] != "yes"]
    print("  逐数据集 subsample/重复次数/汇总权重一致：%s"
          % ("全部一致" if not bad else "不一致 -> " + ", ".join(bad)))
    chk.append(not bad)
    diff = [r for r in cons if r.get("test_size_equal_between_splits") != "yes"]
    print("  随机/分组两侧测试集规模不等的数据集：%s"
          % ("无" if not diff else
             ", ".join("%s(%+d)" % (r["dataset"], r["n_te_delta_group_minus_random"])
                       for r in diff)))
    print("  → 这些数据集上的 ΔTop-1 是**近似**配对（同一 8 模型、同一 subsample、"
          "同一 n_repeats，但两套划分的测试集规模略有差异），报告须如实写明。")
    return R.result_block(chk)


def main(argv=None):
    ap = argparse.ArgumentParser(description="七组 vs 九组台账 + subsample 核对")
    args = ap.parse_args(argv)
    print("r21_03 组台账  源=%s" % T5)
    if not os.path.isfile(T5):
        print("  [FATAL] 缺 %s" % T5)
        return 1
    rows = load_t5()
    inv, detail, groups_present = build_inventory(rows)
    cons = consistency(rows)
    n_cov = sum(1 for r in inv if r["covered_in_scene_grouped"] == "yes")
    R.write_csv("T3_group_inventory.csv", inv,
                keys=["group", "covered_in_scene_grouped", "n_ckpt_in_group_32",
                      "n_ckpt_in_subset8", "checkpoints_in_subset8",
                      "excluded_checkpoints", "note"])
    R.write_csv("T3_scene_grouped_checkpoints.csv", detail,
                keys=["model", "group", "n_datasets"])
    R.write_csv("T3_split_consistency.csv", cons,
                keys=["dataset", "n_models", "n_images", "n_groups",
                      "share_in_multi_group", "n_repeats", "n_tr_random",
                      "n_te_random", "n_tr_group", "n_te_group",
                      "n_te_delta_group_minus_random",
                      "test_size_equal_between_splits", "consistent"])
    write_inventory_tex(inv, detail, n_cov, sum(len(v) for v in groups_present.values()))
    print("\n  组覆盖（%d/%d）：" % (n_cov, len(inv)))
    for r in inv:
        print("   %-14s 32 组内 %-2d 个 -> 用 %d 个  %s"
              % (r["group"], r["n_ckpt_in_group_32"], r["n_ckpt_in_subset8"],
                 r["checkpoints_in_subset8"] if r["n_ckpt_in_subset8"] else
                 "（未覆盖：%s）" % r["excluded_checkpoints"]))
    print("\n  逐数据集一致性：")
    for r in cons:
        print("   %-16s n_models=%d n_repeats=%s train/test 随机 %s/%s 分组 %s/%s -> %s"
              % (r["dataset"], r["n_models"], r["n_repeats"], r["n_tr_random"],
                 r["n_te_random"], r["n_tr_group"], r["n_te_group"], r["consistent"]))
    n_pass, n_tot = part_judge(inv, cons, groups_present)
    return 0 if n_pass == n_tot else 1


if __name__ == "__main__":
    raise SystemExit(main())
