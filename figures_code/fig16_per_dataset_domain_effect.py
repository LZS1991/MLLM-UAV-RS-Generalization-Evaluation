# -*- coding: utf-8 -*-
from __future__ import annotations
import os as _os
import sys as _sys
_ROOT = _os.path.dirname(_os.path.dirname(_os.path.abspath(__file__)))
if _ROOT not in _sys.path:
    _sys.path.insert(0, _ROOT)
"""
Fig. 16  Per-dataset domain effect (matched-pair deltas in concentration ratio).

Layout target: 137.0 mm (the \\textwidth of the elsarticle preprint class) x
62.0 mm. Content, numbers, ordering and legend are unchanged with respect to the
190 mm build; only the page geometry and the resulting label placement differ.

Every number is computed from
    supporting_materials/tables/S10_PCA_per_model_per_dataset.csv
Nothing is hard-coded except (i) the four matched pairs, (ii) the GSD strings
(single source: supplementary.tex Table S23), (iii) the ordering rule.

Sign convention: B - A, where A is the natural-scene member of the pair
(positives => the RS/aerial member is more concentrated).

Run:
    python fig16_per_dataset_domain_effect.py
"""

from paths import PAPER_DATA_DIR, MANUSCRIPT_DIR, LEGACY_MANUSCRIPT_DIR
from result_saver import save_both

import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle
from matplotlib.lines import Line2D
from matplotlib.text import Text

# ----------------------------------------------------------------------------- paths
HERE = Path(__file__).resolve().parent
BASE = Path(MANUSCRIPT_DIR)
OUT = BASE / "images"
LOGDIR = HERE / "result"
CSV = BASE / "supporting_materials" / "tables" / "S10_PCA_per_model_per_dataset.csv"
LOG = []


def log(msg: str) -> None:
    print(msg)
    LOG.append(msg)


# ----------------------------------------------------------------------------- style
plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "axes.linewidth": 0.6,
    "figure.facecolor": "white",
    "savefig.facecolor": "white",
    "axes.facecolor": "white",
    "text.color": "black",
})
# Reset to matplotlib default font family and math font set
plt.rcParams["font.family"] = plt.rcParamsDefault["font.family"]
plt.rcParams["mathtext.fontset"] = plt.rcParamsDefault["mathtext.fontset"]

MM = 1.0 / 25.4
W_MM = 137.0                     # = \textwidth of elsarticle preprint, 12 pt, a4paper
H_MM = 62.0
W_IN = W_MM * MM
H_IN = H_MM * MM
DPI = 1200

# every font size in one place, so the >= 7 pt audit has a source
FS_TICK = 7.0
FS_LABEL = 8.0
FS_PANEL = 8.0
FS_MEAN = 7.0
FS_NOTE = 7.0
FS_LEGEND = 7.0

# ----------------------------------------------------------------------------- spec
# display name, CSV column stem, GSD string (Table S23)
DATASETS = [
    ("AID",           "AID",              "0.5\u20138 m"),
    ("HelloRS32",     "HelloRS32",        "0.3\u20133 m"),
    ("MLRSNet",       "MLRSNetDataset",   "0.1\u201310 m"),
    ("Million-AID",   "Million_AID",      "0.5\u2013153 m"),
    ("NWPU-RESISC45", "NWPU-RESISC45",    "0.2\u201330 m"),
    ("UCMerced",      "UCMerced_LandUse", "0.3 m"),
]

# key -> (A: natural-scene member, B: RS/aerial member, short label for the legend)
PAIRS = [
    ("D1", "DINOv3-ViT-Large-lvd1689m",  "DINOv3-ViT-Large-sat493m",
     "DINOv3-ViT-L sat493m",        "#0072B2", "o"),
    ("D2", "facebook-vit-mae-large",     "SelectiveMAE-ViT-Large-13M",
     "SelectiveMAE-ViT-L 13M",      "#D55E00", "s"),
    ("D3", "microsoft-swinv2-base",      "Sentinel2_SwinB_SI_RGB",
     "Sentinel-2-SwinB SI",          "#009E73", "^"),
    ("D4", "microsoft-swinv2-base",      "Aerial_SwinB_SI",
     "Aerial-SwinB SI",             "#CC79A7", "D"),
]

# independent check supplied by the coordinator; the script refuses to draw if
# the recomputation does not reproduce these to 1e-4.
EXPECTED_R3 = {"D1": +0.0277, "D2": -0.0165, "D3": +0.0314, "D4": +0.0862}
TOL = 1e-4


def load_deltas() -> dict[str, pd.DataFrame]:
    df = pd.read_csv(CSV)
    log(f"[csv] {CSV.name}: {df.shape[0]} rows x {df.shape[1]} cols, "
        f"{df['model_name'].nunique()} unique models")
    idx = df.set_index("model_name")
    missing = sorted({m for _, a, b, *_ in PAIRS for m in (a, b)} - set(idx.index))
    if missing:
        raise SystemExit(f"model name(s) not found in CSV: {missing}")

    out = {}
    for R in ("R1", "R3"):
        cols = {stem: f"{stem}_{R}" for _, stem, _ in DATASETS}
        absent = [c for c in cols.values() if c not in idx.columns]
        if absent:
            raise SystemExit(f"missing columns for {R}: {absent}")
        rows = {}
        for key, a, b, *_ in PAIRS:
            va = idx.loc[a, list(cols.values())].astype(float).values
            vb = idx.loc[b, list(cols.values())].astype(float).values
            rows[key] = vb - va
        out[R] = pd.DataFrame(rows, index=[d for d, _, _ in DATASETS])
    return out


def verify(deltas: dict[str, pd.DataFrame]) -> None:
    log("-" * 74)
    log("verification: six-dataset mean of (B - A), metric R3")
    ok = True
    for key in EXPECTED_R3:
        got = float(deltas["R3"][key].mean())
        exp = EXPECTED_R3[key]
        flag = "OK " if abs(got - exp) <= TOL else "FAIL"
        ok &= flag == "OK "
        log(f"  {key}  recomputed {got:+.6f}   expected {exp:+.4f}   "
            f"|diff|={abs(got - exp):.2e}  {flag}")
    if not ok:
        raise SystemExit("verification failed - sign convention or model names are "
                         "wrong; refusing to draw.")
    log("  all four pairs reproduce the expected means within 1e-4")
    log("-" * 74)


def declutter(means: dict[str, float], lo: float, hi: float,
              min_gap: float = 0.130) -> dict[str, float]:
    """Vertical dodge for the right-hand mean labels, in axes fraction."""
    span = hi - lo
    order = sorted(means, key=lambda k: (means[k] - lo) / span)
    pos = {k: (means[k] - lo) / span for k in order}
    for i in range(1, len(order)):                       # push up
        k, kp = order[i], order[i - 1]
        if pos[k] - pos[kp] < min_gap:
            pos[k] = pos[kp] + min_gap
    top = max(pos.values())
    if top > 0.94:                                        # shift the block down
        shift = top - 0.94
        for k in pos:
            pos[k] -= shift
    return pos


def draw_panel(ax, series: pd.DataFrame, panel_letter: str, ylab: str,
               note: str | None = None) -> dict[str, float]:
    n = len(DATASETS)
    xs = np.arange(n)
    dodge = np.array([-0.09, -0.03, 0.03, 0.09])
    vals = series.values.astype(float)
    lo, hi = float(np.nanmin(vals)), float(np.nanmax(vals))
    pad = 0.10 * (hi - lo)
    lo, hi = lo - pad, hi + pad
    if note is not None:
        hi += 0.30 * (hi - lo)                            # headroom for the note

    for i, (key, *_rest) in enumerate(PAIRS):
        color = _rest[3]
        marker = _rest[4]
        y = series[key].values.astype(float)
        ax.plot(xs + dodge[i], y, ls="none", marker=marker, ms=4.2,
                mfc=color, mec="white", mew=0.35, zorder=5,
                label=_rest[2])
        m = float(y.mean())
        ax.axhline(m, color=color, lw=0.6, ls=(0, (4, 2, 1, 2)) if i % 2 else
                   (0, (1, 1.6)), zorder=2, alpha=0.95)

    # zero line on top of the mean lines
    ax.axhline(0.0, color="black", lw=0.7, zorder=3)

    means = {k: float(series[k].mean()) for k, *_ in PAIRS}
    pos = declutter(means, lo, hi)
    for i, (key, *_rest) in enumerate(PAIRS):
        color = _rest[3]
        m = means[key]
        y_ax = (m - lo) / (hi - lo)
        # leader runs from the right end of the mean line out into the margin.
        # shrinkB leaves a 0.7 mm gap so the dashed mean line (collinear with the
        # leader) does not run into the glyph: without it the label reads "-+0.016".
        ax.annotate(f"{m:+.3f}", xy=(n - 0.45, y_ax), xycoords=("data", "axes fraction"),
                    xytext=(1.010, pos[key]),
                    textcoords=("axes fraction", "axes fraction"),
                    fontsize=FS_MEAN, color=color, va="center", ha="left", clip_on=False,
                    arrowprops=dict(arrowstyle="-", lw=0.5, color=color,
                                    shrinkA=0, shrinkB=2.0,
                                    alpha=0.95 if abs(pos[key] - y_ax) > 0.004 else 0.0))

    ax.set_xlim(-0.55, n - 0.45)
    ax.set_ylim(lo, hi)
    # keep only the y ticks that fall inside the window: the default locator also
    # emits the next round value beyond `hi` (e.g. 0.10 for a top of 0.0749), and
    # at 62 mm canvas height that phantom label is drawn above the panel and off
    # the page. No drawn value changes; only an invisible tick label is dropped.
    ax.set_yticks([t for t in ax.get_yticks() if lo <= t <= hi])
    ax.set_xticks(xs)
    # two stacked tick rows: dataset name (7 pt, horizontal) then its GSD range
    # (7 pt) on a second line. At 137 mm the six slots are 19.4 mm wide and the
    # widest name is 18.9 mm, so nothing collides - the run log prints the
    # measured gap for every adjacent pair.
    ax.set_xticklabels([f"{d}\n{g}" for d, _, g in DATASETS], fontsize=FS_TICK,
                       linespacing=1.30)
    ax.tick_params(axis="x", length=2.0, width=0.5, pad=2.0)
    ax.tick_params(axis="y", labelsize=FS_TICK, length=2.0, width=0.5, pad=2.0)
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.set_ylabel(ylab, fontsize=FS_LABEL, labelpad=2.0)
    ax.text(0.008, 0.985, panel_letter, transform=ax.transAxes, fontsize=FS_PANEL,
            fontweight="bold", ha="left", va="top")
    if note:
        ax.text(0.995, 0.985, note, transform=ax.transAxes, fontsize=FS_NOTE,
                ha="right", va="top")
    return means


def main() -> int:
    log("=" * 74)
    log("Fig. 16 - per-dataset domain effect (137 x 62 mm)")
    log("=" * 74)
    deltas = load_deltas()
    verify(deltas)

    # ---- geometry, millimetres; converted to axes fractions below
    x_left_mm = 10.6
    x_right_mm = W_MM - 10.4                 # reserve for the four mean labels
    axes_w = x_right_mm - x_left_mm
    pad_bottom = 0.6
    labels_h = 2 * FS_TICK * 1.30 * 25.4 / 72.0 + 0.9     # names row + GSD row
    gap_ab = 4.2
    legend_h = 3.8
    gap_legend = 1.2
    top_pad = 0.4
    h_panel = (H_MM - pad_bottom - labels_h - gap_ab - legend_h - gap_legend
               - top_pad) / 2.0
    y_b_mm = pad_bottom + labels_h
    y_a_mm = y_b_mm + h_panel + gap_ab
    log(f"[geom] canvas {W_MM:.1f} x {H_MM:.1f} mm; axes {axes_w:.2f} mm wide "
        f"(x {x_left_mm:.1f} -> {x_right_mm:.1f} mm, right margin "
        f"{W_MM - x_right_mm:.1f} mm for the mean labels); panel height "
        f"{h_panel:.2f} mm; x tick block {labels_h:.2f} mm")

    fig = plt.figure(figsize=(W_IN, H_IN))
    left, right = x_left_mm / W_MM, x_right_mm / W_MM
    h_frac = h_panel / H_MM
    y_b = y_b_mm / H_MM
    y_a = y_a_mm / H_MM
    ax_b = fig.add_axes([left, y_b, right - left, h_frac])
    ax_a = fig.add_axes([left, y_a, right - left, h_frac], sharex=ax_b)

    note = ("RS/aerial minus natural-scene counterpart; "
            "positive = higher concentration")
    m_a = draw_panel(ax_a, deltas["R1"], "(a)",
                     r"$\Delta\overline{R}_1$")
    m_b = draw_panel(ax_b, deltas["R3"], "(b)",
                     r"$\Delta\overline{R}_3$", note=note)
    plt.setp(ax_a.get_xticklabels(), visible=False)

    handles = [Line2D([0], [0], ls="none", marker=p[5], ms=4.2, mfc=p[4],
                      mec="white", mew=0.35, label=f"{p[0]}  {p[3]}") for p in PAIRS]
    leg = fig.legend(handles=handles, loc="upper left",
                     bbox_to_anchor=(left, (H_MM - top_pad) / H_MM), ncol=4,
                     frameon=False, fontsize=FS_LEGEND, handletextpad=0.32,
                     handlelength=1.0, columnspacing=0.55,
                     borderaxespad=0.0, borderpad=0.0)

    fig.add_artist(Rectangle((0, 0), 1, 1, transform=fig.transFigure,
                             fill=False, edgecolor="none", linewidth=0))

    # ---- audits, measured after a draw
    fig.canvas.draw()
    rend = fig.canvas.get_renderer()

    # legend must stay on the canvas
    lb = leg.get_window_extent(rend)
    log(f"[check] legend bbox = {lb.width / fig.dpi * 25.4:.2f} mm wide, "
        f"right edge at {lb.x1 / fig.dpi * 25.4:.2f} mm of {W_MM:.1f} mm")

    # adjacent x tick names must not touch
    ticks = [t for t in ax_b.get_xticklabels()]
    boxes = [t.get_window_extent(rend) for t in ticks]
    gaps = [(boxes[i + 1].x0 - boxes[i].x1) / fig.dpi * 25.4 for i in range(len(boxes) - 1)]
    names = [d for d, _, _ in DATASETS]
    for i, g in enumerate(gaps):
        log(f"[check] x-label gap {names[i]:>14s} | {names[i + 1]:<14s} = "
            f"{g:+.2f} mm {'OK' if g > 1.0 else 'TOO TIGHT'}")
    slot = axes_w / len(DATASETS)
    widest = max(b.width for b in boxes) / fig.dpi * 25.4
    log(f"[check] slot width = {slot:.2f} mm, widest two-line tick block = "
        f"{widest:.2f} mm, min adjacent gap = {min(gaps):+.2f} mm")

    # every text artist must be inside the canvas
    texts = [t for t in fig.findobj(Text) if t.get_visible() and t.get_text().strip()]
    fw, fh = fig.bbox.width, fig.bbox.height
    outside = 0
    for t in texts:
        bb = t.get_window_extent(rend)
        if bb.x0 < -0.5 or bb.y0 < -0.5 or bb.x1 > fw + 0.5 or bb.y1 > fh + 0.5:
            outside += 1
            log(f"  [canvas] '{t.get_text()[:40]}' outside canvas: "
                f"({bb.x0:.1f},{bb.y0:.1f})-({bb.x1:.1f},{bb.y1:.1f}) of "
                f"0-{fw:.0f} x 0-{fh:.0f} px")
    log(f"[check] text artists = {len(texts)}, outside canvas = {outside}")

    # GSD row of every dataset must be inside the canvas and below the axis
    gsd_out = 0
    for t in ticks:
        bb = t.get_window_extent(rend)
        inside = bb.x0 >= -0.5 and bb.x1 <= fw + 0.5 and bb.y0 >= -0.5
        gsd_out += (not inside)
        log(f"  [gsd] {t.get_text().replace(chr(10), ' / '):<28s} "
            f"x {bb.x0 / fig.dpi * 25.4:6.2f}..{bb.x1 / fig.dpi * 25.4:6.2f} mm  "
            f"y {bb.y0 / fig.dpi * 25.4:5.2f}..{bb.y1 / fig.dpi * 25.4:5.2f} mm  "
            f"{'IN' if inside else 'OUT'}")
    log(f"[check] GSD annotations outside the canvas = {gsd_out}")

    # mean labels must stay inside the reserved margin
    mlab = [t for ax in (ax_a, ax_b) for t in ax.texts
            if t.get_text().startswith(("+", "-"))]
    if mlab:
        edges = [t.get_window_extent(rend).x1 / fig.dpi * 25.4 for t in mlab]
        starts = [t.get_window_extent(rend).x0 / fig.dpi * 25.4 for t in mlab]
        log(f"[check] mean labels: {len(mlab)} drawn, x {min(starts):.2f} -> "
            f"{max(edges):.2f} mm; clearance to right edge = "
            f"{W_MM - max(edges):+.2f} mm; clearance to axes = "
            f"{min(starts) - x_right_mm:+.2f} mm")
    mean_fs = sorted({round(t.get_fontsize(), 2) for t in texts} |
                     {round(t.get_fontsize(), 2) for t in leg.get_texts()})
    log(f"[check] font sizes in use = {mean_fs} pt -> minimum = {min(mean_fs):.1f} pt")

    OUT.mkdir(parents=True, exist_ok=True)
    LOGDIR.mkdir(parents=True, exist_ok=True)
    jpg = OUT / "Fig_05_Per_Dataset_Domain_Effect.jpg"
    jpg = save_both(fig, jpg, dpi=DPI, bbox_inches="tight", pad_inches=0.0,
                    pil_kwargs={"quality": 95})
    plt.close(fig)

    # ---- self-check
    log("-" * 74)
    ok = outside == 0 and gsd_out == 0 and min(gaps) > 1.0
    with Image.open(jpg) as im:
        px = im.size
    exp_w = int(round(W_IN * DPI))
    log(f"[check] JPG {px[0]}x{px[1]} px (expected width {exp_w} px) "
        f"-> {px[0] / DPI * 25.4:.1f} x {px[1] / DPI * 25.4:.1f} mm")
    log(f"[check] JPG bytes = {jpg.stat().st_size:,}")
    ok &= abs(px[0] - exp_w) < 60

    log("-" * 74)
    log("recomputed six-dataset means (printed on the figure):")
    for (key, a, b, lbl, *_r) in PAIRS:
        log(f"  {key}  {lbl:<24s}  mean dR1 = {m_a[key]:+.4f}   "
            f"mean dR3 = {m_b[key]:+.4f}   ({b} - {a})")
    log("-" * 74)
    log("per-dataset values (R1 | R3):")
    for d in deltas["R1"].index:
        cells = "  ".join(f"{k}:{deltas['R1'].loc[d, k]:+.4f}|"
                          f"{deltas['R3'].loc[d, k]:+.4f}" for k, *_ in PAIRS)
        log(f"  {d:<16s} {cells}")

    (LOGDIR / "fig16_run_log.txt").write_text("\n".join(LOG),
                                                        encoding="utf-8")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
