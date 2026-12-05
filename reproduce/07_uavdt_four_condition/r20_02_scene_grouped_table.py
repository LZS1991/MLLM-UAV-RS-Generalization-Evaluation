"""r20_02：场景级分组切分的逐数据集汇总（论文表 11 / 图 ６ 的支撑表）。

这一节回答的是另一个泄漏源：卫星/航拍**分类**数据集的图幅常常互相覆盖，
随机划分训练/测试会把"同一块地"分到两边，Top-1 被抬高。r19_05 已经算过
48 组 (6 数据集 × 8 checkpoint) 的随机 vs 分组 Top-1；本脚本只做三件事：

1. 把 48 行折成 6 行（每数据集一行）；
2. 给每行配**排序一致性**：随机划分与分组划分下的 checkpoint 排序 Kendall τ
   （τ 接近 1 说明"谁更强"这个结论不依赖划分方式，只依赖数值大小）；
3. 生成论文可直接 ``\\input`` 的紧凑表。

输入：``06_protocol_sensitivity_out/T5_scene_grouped.csv``（48 行）
      与 ``T5_overlap_groups.csv``（取 largest_group / 全量图数）
缺文件时 ``--recompute`` 会调用 ``r19_05_scene_grouped.py --reuse-hash`` 重算。

口径提醒：``delta_pp`` 是**分组 − 随机**（负值 = 随机划分虚高），单位百分点。
"""
from __future__ import annotations

import argparse
import os
import subprocess
import sys

import numpy as np

HERE = os.path.dirname(os.path.abspath(__file__))
if HERE not in sys.path:
    sys.path.insert(0, HERE)
import r20_00_common as R                                        # noqa: E402

C, S = R.C, R.S

R19_OUT = os.path.join(R.REPO, "06_protocol_sensitivity_out")
T5 = os.path.join(R19_OUT, "T5_scene_grouped.csv")
T5B = os.path.join(R19_OUT, "T5_overlap_groups.csv")
DS_ORDER = ["AID", "HelloRS32", "MLRSNetDataset", "Million_AID",
            "NWPU-RESISC45", "UCMerced_LandUse"]


def maybe_recompute(args):
    if os.path.isfile(T5) and not args.recompute:
        return True
    print("  T5_scene_grouped.csv 不存在 -> 调用 r19_05_scene_grouped.py --reuse-hash")
    script = os.path.join(R.R19_DIR, "r19_05_scene_grouped.py")
    cmd = [sys.executable, script, "--part", "a", "--reuse-hash",
           "--repeats", "5", "--out", R19_OUT]
    print("  $ " + " ".join(cmd))
    r = subprocess.run(cmd, cwd=R.REPO)
    return r.returncode == 0 and os.path.isfile(T5)


def build_rows(args):
    rows5 = C.read_csv_num(T5)
    if not rows5:
        print("  [FATAL] 没有读到 %s" % T5)
        return [], []
    over = {r["dataset"]: r for r in C.read_csv_num(T5B)} if os.path.isfile(T5B) else {}
    datasets = [d for d in DS_ORDER if any(r["dataset"] == d for r in rows5)]
    for d in sorted({r["dataset"] for r in rows5}):
        if d not in datasets:
            datasets.append(d)

    out, checks = [], []
    for ds in datasets:
        sub = [r for r in rows5 if r["dataset"] == ds]
        sub = sorted(sub, key=lambda r: str(r["model"]))
        n = len(sub)
        rand = np.array([float(r["random_split_top1"]) for r in sub])
        grp = np.array([float(r["group_split_top1"]) for r in sub])
        delta = np.array([float(r["delta_pp"]) for r in sub])
        tau = C.kendall_tau(rand, grp)
        o = over.get(ds, {})
        out.append({
            "dataset": ds,
            "n_images_evaluated": int(float(sub[0]["n_images"])),
            "n_groups": int(float(sub[0]["n_groups"])),
            "largest_group": (int(float(o["largest_group"]))
                              if o and o.get("largest_group") is not None else "n/a"),
            "share_in_multi_group": float(sub[0]["share_in_multi_group"]),
            "n_train_random": int(float(sub[0]["n_tr_random"])),
            "n_test_random": int(float(sub[0]["n_te_random"])),
            "n_train_group": int(float(sub[0]["n_tr_group"])),
            "n_test_group": int(float(sub[0]["n_te_group"])),
            "delta_mean_pp": float(delta.mean()),
            "delta_min_pp": float(delta.min()),
            "delta_max_pp": float(delta.max()),
            "n_checkpoints": n,
            "n_negative": int((delta < 0).sum()),
            "kendall_tau_random_vs_group": float(tau),
            # 追加列：把均值背后的两个 Top-1 水平也写出来，避免只看差值
            "top1_random_mean": float(rand.mean()),
            "top1_group_mean": float(grp.mean()),
            "top1_random_sd": float(rand.std(ddof=1)) if n > 1 else "n/a",
            "top1_group_sd": float(grp.std(ddof=1)) if n > 1 else "n/a",
            "n_images_full": (int(float(o["n_images"])) if o else "n/a"),
            "n_repeats": int(float(sub[0]["n_repeats"])),
        })
        print("  %-16s 图=%-6d 组=%-7d 最大组=%-6s 多图组=%.3f  "
              "Train/Test 随机 %d/%d 分组 %d/%d  ΔTop1 均值 %+.2f [%+.2f, %+.2f]  "
              "τ=%.3f  负增益 %d/%d"
              % (ds, out[-1]["n_images_evaluated"], out[-1]["n_groups"],
                 out[-1]["largest_group"], out[-1]["share_in_multi_group"],
                 out[-1]["n_train_random"], out[-1]["n_test_random"],
                 out[-1]["n_train_group"], out[-1]["n_test_group"],
                 out[-1]["delta_mean_pp"], out[-1]["delta_min_pp"],
                 out[-1]["delta_max_pp"], tau, out[-1]["n_negative"], n))
        checks.append((ds, out[-1]))
    return out, checks


def write_tex(rows):
    # 注意：write_tex 会对**表头与单元内容**自动做 tex_esc（转义 _ % & 等），
    # 所以这里绝不能预先手写 `\_`，否则会被转义两次变成 `\textbackslash\{\}\_`。
    # 需要真 LaTeX 公式的列（表头的 $\Delta$、$\to$）用 header_raw=True 原样输出。
    body = []
    for r in rows:
        body.append([
            str(r["dataset"]),
            "%d" % r["n_images_evaluated"],
            "%d" % r["n_groups"],
            "%.3f" % r["share_in_multi_group"],
            # 用占位符 @TO@ 表示箭头：write_tex 会把单元内容里的 $ 与 \ 转义掉，
            # 所以公式只能由调用方在写完之后替换回来（见下方 _fix_placeholders）。
            "%d/%d @TO@ %d/%d" % (r["n_train_random"], r["n_test_random"],
                                  r["n_train_group"], r["n_test_group"]),
            "%+.2f [%+.2f, %+.2f]" % (r["delta_mean_pp"], r["delta_min_pp"],
                                      r["delta_max_pp"]),
            "%.2f" % r["kendall_tau_random_vs_group"],
        ])
    path = R.write_tex(
        "tab_scene_grouped.tex",
        ["Dataset", "Images", "Groups", "Multi-image gr.\\ share",
         "Train/Test (random $\\to$ grouped)",
         "$\\Delta$Top-1 (pp), mean [min, max]", "Kendall $\\tau$"],
        body, colspec="lrrrcrr",
        caption=("Scene-level leakage check on the six classification benchmarks. "
                 "Grouped splitting puts all crops sharing a spatial group into the same "
                 "side of the split; $\\Delta$Top-1 = grouped $-$ random in percentage "
                 "points, reported as the mean over the frozen checkpoints with the "
                 "observed range. Kendall $\\tau$ is computed between the two partitions' "
                 "checkpoint rankings, i.e. it asks whether which model is better "
                 "survives the change of split."),
        label="tab:scene_grouped",
        note=("Multi-image share = fraction of images that share a spatial group with at "
              "least one other image. Images is the evaluated subsample (up to 200 per "
              "class); $\\tau$ near 1 means the ranking is preserved even where the "
              "absolute Top-1 drops."),
        caption_raw=True, header_raw=True)
    _fix_placeholders(path)
    return body


def _fix_placeholders(path):
    """把占位符换回真公式。只替换调用方显式写下的标记，不碰其它内容。"""
    with open(path, encoding="utf-8") as f:
        t = f.read()
    t = t.replace("@TO@", "$\\to$")
    with open(path, "w", encoding="utf-8", newline="\n") as f:
        f.write(t)


def part_judge(rows):
    print("\n=== 判据核对 ===")
    chk = []
    chk.append(R.check("行数（应为 6 个数据集）", len(rows), 6, tol=0))
    taus = [r["kendall_tau_random_vs_group"] for r in rows]
    lo, hi = min(taus), max(taus)
    ok = (lo >= 0.90) and (hi <= 1.0 + 1e-12)
    print("  %-46s got=[%.3f, %.3f] want=[0.90, 1.00] %s"
          % ("kendall_tau 区间", lo, hi, "PASS" if ok else "FAIL"))
    chk.append(ok)
    h = [r for r in rows if r["dataset"] == "HelloRS32"]
    if h:
        chk.append(R.check("HelloRS32.delta_min_pp（应≈-14.2）",
                           h[0]["delta_min_pp"], -14.2, tol=0.1))
    else:
        print("  [WARN] 没有 HelloRS32 行")
    # 一致性：delta_mean 必须落在 [min,max] 内（防止聚合错位）
    bad = [r["dataset"] for r in rows
           if not (r["delta_min_pp"] - 1e-9 <= r["delta_mean_pp"]
                   <= r["delta_max_pp"] + 1e-9)]
    print("  %-46s %s" % ("delta_mean ∈ [min,max]",
                          "PASS" if not bad else "FAIL " + ",".join(bad)))
    chk.append(not bad)
    n_pass, n_tot = R.result_block(chk)
    return n_pass, n_tot


def main(argv=None):
    ap = argparse.ArgumentParser(description="场景分组切分：逐数据集汇总表")
    ap.add_argument("--recompute", action="store_true",
                    help="T5 缺失时调用 r19_05_scene_grouped.py --reuse-hash 重算")
    args = ap.parse_args(argv)
    print("r20_02 场景分组表  源=%s" % T5)
    if not maybe_recompute(args):
        print("  [FATAL] T5 不可用，无法生成 T4")
        return 1
    rows, _ = build_rows(args)
    if not rows:
        return 1
    R.write_csv("T4_scene_grouped_perdataset.csv", rows,
                keys=["dataset", "n_images_evaluated", "n_groups", "largest_group",
                      "share_in_multi_group", "n_train_random", "n_test_random",
                      "n_train_group", "n_test_group", "delta_mean_pp",
                      "delta_min_pp", "delta_max_pp", "n_checkpoints", "n_negative",
                      "kendall_tau_random_vs_group", "top1_random_mean",
                      "top1_group_mean", "top1_random_sd", "top1_group_sd",
                      "n_images_full", "n_repeats"])
    write_tex(rows)
    n_pass, n_tot = part_judge(rows)
    return 0 if n_pass == n_tot else 1


if __name__ == "__main__":
    raise SystemExit(main())
