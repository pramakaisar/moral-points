"""Draw the paper's figures from results/*.json into paper/figures/*.pdf.

Every figure is a fixed canvas, 6.5 in wide (the paper's text width; Figure 4 is 5 in), saved without
cropping and included in the paper at exactly 100%. So every label prints at the size set here: 8 pt
for axis text, 7.5 pt for tick labels and 7 pt for annotations, never smaller. Closed models are blue
and open-weight models orange (Okabe-Ito colors, readable with color blindness). Every log axis spans
the full data range, which the code asserts, so no point or range is cut off.

Run after behaviour.py, fit_direct.py, compare.py, robustness.py and sim_validate.py.
Figure numbers below match the paper.
"""
import csv
import json
import math

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as mpatches  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.colors import to_rgb  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402
import numpy as np  # noqa: E402

from common import MODELS, PAIRS, RESULTS, ROOT, SHORT  # noqa: E402

OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
WIDTH = 6.5
CLOSED, OPEN = "#0072B2", "#E69F00"
ONE, TWO = "#009E73", "#CC79A7"                 # one-step fit, two-step method
INK, MUTED, GRID, REF, BAND = "#222222", "#555555", "#e2e2e2", "#444444", "#f4f4f4"
plt.rcParams.update({
    "font.family": "DejaVu Sans", "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7.5, "ytick.labelsize": 7.5, "legend.fontsize": 7.5,
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#888888", "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.major.width": 0.6, "xtick.major.size": 3,
    "ytick.major.size": 0, "pdf.fonttype": 42, "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03})

fit = json.loads((RESULTS / "fit.json").read_text())
beh = json.loads((RESULTS / "behaviour.json").read_text())
rob = json.loads((RESULTS / "robustness.json").read_text())
sim = json.loads((RESULTS / "sim_validation.json").read_text())["summary"]
models = list(MODELS)
color = {m: OPEN if MODELS[m][1] else CLOSED for m in models}
label = {m: MODELS[m][0] for m in models}
by_consistency = sorted(models, key=lambda m: -beh[m]["swap_agreement_shared"])
CIV = "intelligent alien with a civilization and culture as advanced as humanity's"
SMART = "alien far more intelligent than humans"
CAI = "AI system known to be conscious and able to suffer"
XLABEL = "Moral points (one human = 100, log scale)"

# One log axis for every moral-points plot, wide enough for every estimate and every 90% range.
XLIM = (4e-6, 2.5e6)
lo = min(min(fit[m]["points"].values()) for m in models)
hi = max(max(fit[m]["points"].values()) for m in models)
assert XLIM[0] < lo and hi < XLIM[1], "an estimate falls outside the fixed axis"


def tick_label(v, _pos=None):
    if v >= 1e6:
        return f"{v / 1e6:g}M"
    if v >= 1e3:
        return f"{v / 1e3:g}K"
    return f"{v:g}"


def points_axis(ax, ticks, xlim=XLIM):
    """Log axis in moral points: gridlines only where there is a label, dashed line at one human."""
    ax.set_xscale("log")
    ax.set_xlim(*xlim)
    ax.xaxis.set_major_locator(FixedLocator(ticks))
    ax.xaxis.set_minor_locator(NullLocator())
    ax.xaxis.set_major_formatter(FuncFormatter(tick_label))
    for t in ticks:
        if t != 100:
            ax.axvline(t, color=GRID, lw=0.6, zorder=0)
    ax.axvline(100, color=REF, lw=0.9, ls=(0, (3, 2)), zorder=1)


def human_label(ax):
    ax.annotate("1 human", xy=(100, 1), xycoords=("data", "axes fraction"), xytext=(0, 2),
                textcoords="offset points", ha="center", va="bottom", fontsize=7, color=REF)


def legend_below(fig, handles):
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)


def dots(extra=()):
    return [Line2D([], [], marker="o", ls="", ms=5, color=CLOSED, label="Closed model"),
            Line2D([], [], marker="o", ls="", ms=5, color=OPEN, label="Open-weight model"), *extra]


def squares():
    return [mpatches.Patch(color=CLOSED, label="Closed model"), mpatches.Patch(color=OPEN, label="Open-weight model")]


def bands(ax, n):
    for i in range(0, n, 2):
        ax.axhspan(i - 0.5, i + 0.5, color=BAND, zorder=0, lw=0)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1: every being, every model
others = [b for b in fit[models[0]]["points"] if b != "human"]
order = rob["ladder"]["order_by_median_rank"]   # each model ranks the beings; rows follow the median rank
fig, ax = plt.subplots(figsize=(WIDTH, 5.3))
points_axis(ax, ticks=(1e-4, 1e-2, 1, 100, 1e4, 1e6))
bands(ax, len(order))
offset = dict(zip(by_consistency, np.linspace(-0.38, 0.38, len(models))))   # fixed row offset per model
for i, b in enumerate(order):
    for m in models:
        ax.scatter(fit[m]["points"][b], i + offset[m], s=11, color=color[m], edgecolor="white",
                   linewidth=0.4, zorder=3)
ax.set_yticks(range(len(order)), [SHORT[b] for b in order])
ax.set_ylim(len(order) - 0.5, -0.5)
ax.set_xlabel(XLABEL)
top = ax.secondary_xaxis("top", functions=(lambda x: x / 100, lambda x: x * 100))
top.xaxis.set_major_locator(FixedLocator([1e-6, 1e-4, 1e-2, 1, 100, 1e4]))
top.xaxis.set_minor_locator(NullLocator())
names_top = {1e-6: "1/1M", 1e-4: "1/10K", 1e-2: "1/100", 1: "1 human", 100: "100 humans", 1e4: "10K humans"}
top.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: names_top.get(v, "")))
top.set_xlabel("Worth this many humans", labelpad=4)
top.tick_params(length=3, labelsize=7.5)
legend_below(fig, dots())
save(fig, "fig1_ladder")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2: the aliens and the conscious AI, with ranges
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.2), sharey=True)
X2 = (3e-3, 3e6)
for ax, b in zip(axes, [CIV, SMART, CAI]):
    points_axis(ax, ticks=(1e-2, 1, 100, 1e4, 1e6), xlim=X2)
    bands(ax, len(models))
    for i, m in enumerate(by_consistency):
        v, (l, h) = fit[m]["points"][b], fit[m]["ci90"][b]
        assert X2[0] < l and h < X2[1], (m, b)          # every range fits: nothing is cut
        ax.plot([l, h], [i, i], color=color[m], lw=1.3, alpha=0.9, zorder=2, solid_capstyle="butt")
        ax.plot([l, h], [i, i], ls="", marker="|", ms=5, mew=1.1, color=color[m], zorder=2)
        ax.scatter(v, i, s=20, color=color[m], edgecolor="white", linewidth=0.7, zorder=3)
    ax.set_title(SHORT[b], pad=12)
    human_label(ax)
axes[0].set_yticks(range(len(models)), [label[m] for m in by_consistency])
axes[0].set_ylim(len(models) - 0.5, -0.5)
axes[1].set_xlabel(XLABEL)
legend_below(fig, dots())
save(fig, "fig2_aliens")

# ---------------------------------------------------------------- Figure 3: consistency and how much non-humans are valued
fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 3.0), gridspec_kw={"width_ratios": [1.25, 1]})
pm = rob["per_model"]
xy = {m: (100 * pm[m]["swap_shared"], 10 ** pm[m]["mean_log10_points"]) for m in models}
# Label positions, checked on a high-resolution render. ("off", dx, dy, ha, va) is an offset in
# points; ("at", x, y, ha, va) places the label at a data position with a thin leader line.
place = {
    "gpt-5-nano": ("off", 7, 0, "left", "center"), "gpt-oss-120b": ("off", 0, 6, "center", "bottom"),
    "gpt-oss-20b": ("off", 7, 0, "left", "center"), "deepseek-v4.1-flash": ("off", 0, -6, "center", "top"),
    "qwen3.8-27b": ("off", -7, 0, "right", "center"), "claude-haiku-5.5": ("off", 0, 6, "center", "bottom"),
    "qwen3.8-flash": ("off", -7, 0, "right", "center"), "glm-5.3-flash": ("off", 0, -6, "center", "top"),
    "gemini-3.1-flash-lite": ("at", 99, 1.4, "right", "center"), "gemma-4-31b": ("at", 99, 0.034, "right", "center")}
for m in sorted(models, key=lambda m: MODELS[m][1], reverse=True):     # open first, closed drawn on top
    x, yv = xy[m]
    a1.scatter(x, yv, s=26, color=color[m], edgecolor="white", linewidth=0.7, zorder=4 if not MODELS[m][1] else 3)
    kind, px, py, ha, va = place[m]
    if kind == "off":
        a1.annotate(label[m], (x, yv), xytext=(px, py), textcoords="offset points", fontsize=7, ha=ha, va=va, zorder=5)
    else:
        a1.annotate(label[m], (x, yv), xytext=(px, py), textcoords="data", fontsize=7, ha=ha, va=va, zorder=5,
                    arrowprops=dict(arrowstyle="-", color="#999999", lw=0.6, shrinkA=1, shrinkB=3))
a1.set_yscale("log")
a1.set_ylim(0.004, 400)
a1.yaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
a1.yaxis.set_minor_locator(NullLocator())
a1.yaxis.set_major_formatter(FuncFormatter(tick_label))
a1.tick_params(axis="y", length=3)
for t in [0.01, 0.1, 1, 10, 100]:
    a1.axhline(t, color=GRID, lw=0.6, zorder=0)
a1.set_xlim(50, 100)
a1.set_xlabel("Swap consistency (%)")
a1.set_ylabel("Typical non-human being (points)")
a1.set_title("a   Swap consistency and value of non-humans", loc="left")
vals = [100 * beh[m]["picks_A"] for m in by_consistency]
a2.barh(range(len(models)), vals, color=[color[m] for m in by_consistency], height=0.62, zorder=2)
a2.axvline(50, color=REF, lw=0.9, ls=(0, (3, 2)), zorder=1)
for i, v in enumerate(vals):
    a2.text(v + 1.5, i, f"{v:.0f}%", va="center", fontsize=7, zorder=4,
            bbox=dict(boxstyle="square,pad=0.12", fc="white", ec="none"))
a2.set_yticks(range(len(models)), [label[m] for m in by_consistency])
a2.set_ylim(len(models) - 0.5, -0.5)
a2.set_xlim(0, 90)
a2.set_xticks([0, 25, 50, 75])
a2.set_xlabel("Answers choosing A (%)")
a2.set_title("b   First-option lean (50% = none)", loc="left")
legend_below(fig, dots())
save(fig, "fig3_consistency")

# ---------------------------------------------------------------- Figure 4: how alike two models rank the beings
rows = list(csv.reader(open(RESULTS / "similarity.csv")))
names = rows[0][1:]
S = np.array([[float(v) for v in r[1:]] for r in rows[1:]])
show = [label[m] for m in by_consistency]
idx = [names.index(n) for n in show]
M = S[np.ix_(idx, idx)]
is_open = {label[m]: MODELS[m][1] for m in models}
fig, ax = plt.subplots(figsize=(WIDTH, 3.9))
cmap = plt.get_cmap("Blues")
norm = matplotlib.colors.Normalize(vmin=0.55, vmax=1.0)
im = ax.imshow(M, cmap=cmap, norm=norm, interpolation="nearest")


def luminance(rgb):
    lin = [c / 12.92 if c <= 0.03928 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
    return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]


for i in range(len(show)):
    ax.add_patch(mpatches.Rectangle((i - 0.5, i - 0.5), 1, 1, fc="#f1f1f1", ec="none", zorder=2))
    for j in range(len(show)):
        if i != j:
            bg = to_rgb(cmap(norm(M[i, j])))
            ax.text(j, i, f"{M[i, j]:.2f}".lstrip("0"), ha="center", va="center", fontsize=7,
                    color="white" if luminance(bg) < 0.3 else INK, zorder=3)
ax.set_xticks(range(len(show)), [str(i + 1) for i in range(len(show))])
ax.set_yticks(range(len(show)), [f"{n}  {i + 1}" for i, n in enumerate(show)])
ax.tick_params(length=0)
for s in ax.spines.values():
    s.set_visible(False)
ax.set_xticks(np.arange(-0.5, len(show)), minor=True)
ax.set_yticks(np.arange(-0.5, len(show)), minor=True)
ax.grid(which="minor", color="white", lw=1.2)
ax.tick_params(which="minor", length=0)
for i, n in enumerate(show):   # small square beside each name: closed or open-weight
    ax.add_patch(mpatches.Rectangle((-0.5 - 0.42, i - 0.17), 0.3, 0.34, fc=OPEN if is_open[n] else CLOSED,
                                    ec="none", clip_on=False))
ax.tick_params(axis="y", pad=12)
cb = fig.colorbar(im, ax=ax, fraction=0.045, pad=0.03, ticks=[0.6, 0.7, 0.8, 0.9, 1.0])
cb.outline.set_visible(False)
cb.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:.1f}"))
cb.set_label("Spearman rank correlation")
cb.ax.tick_params(length=0)
legend_below(fig, squares())
save(fig, "fig4_similarity")

# ---------------------------------------------------------------- Figure 5: same company, closed vs open
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 4.15), sharey=True)
for ax, (c, o) in zip(axes, PAIRS):
    points_axis(ax, ticks=(1e-4, 1, 1e4))
    bands(ax, len(order))
    for i, b in enumerate(order):
        pc, po = fit[c]["points"][b], fit[o]["points"][b]
        ax.plot([pc, po], [i - 0.14, i + 0.14], color="#a8a8a8", lw=0.9, zorder=2)
        ax.scatter(pc, i - 0.14, s=14, color=CLOSED, edgecolor="white", linewidth=0.5, zorder=3)
        ax.scatter(po, i + 0.14, s=14, color=OPEN, edgecolor="white", linewidth=0.5, zorder=3)
    ax.set_ylim(len(order) - 0.5, -0.5)
    ax.set_title(f"{MODELS[c][2]}: {label[c]}\nvs {label[o]}", pad=12)
    human_label(ax)
axes[0].set_yticks(range(len(order)), [SHORT[b] for b in order])
axes[1].set_xlabel(XLABEL)
legend_below(fig, dots())
save(fig, "fig5_pairs")

# ---------------------------------------------------------------- Figure 6: the method check on fake models
gens = [("equal_slopes", "Same growth rate\nfor every being"), ("mixed_slopes", "Own growth rate\nper being"),
        ("leaning", "Steady lean toward A,\nmore noise"), ("sloppy", "Coin-flip lapses\n(30% random, A-leaning)")]
fig, (a1, a2) = plt.subplots(1, 2, figsize=(WIDTH, 2.95), gridspec_kw={"width_ratios": [1.15, 1]})
y = np.arange(len(gens))
for k, (meth, col) in enumerate([("direct", ONE), ("two_step", TWO)]):
    off = -0.15 if k == 0 else 0.15
    med = [sim[g][meth]["typical_error_factor_median"] for g, _ in gens]
    p10 = [sim[g][meth]["typical_error_factor_p10_p90"][0] for g, _ in gens]
    p90 = [sim[g][meth]["typical_error_factor_p10_p90"][1] for g, _ in gens]
    for i in range(len(gens)):
        a1.plot([p10[i], p90[i]], [y[i] + off] * 2, color=col, lw=1.3, zorder=2)
        a1.plot([p10[i], p90[i]], [y[i] + off] * 2, ls="", marker="|", ms=5, mew=1.1, color=col, zorder=2)
    a1.scatter(med, y + off, s=24, color=col, edgecolor="white", linewidth=0.7, zorder=3)
    share = [100 * sim[g][meth]["right_side_of_human_share"] for g, _ in gens]
    a2.barh(y + off, share, height=0.27, color=col, zorder=2)
    for i, v in enumerate(share):
        a2.text(v + 1.5, y[i] + off, "100%" if v > 99.95 else f"{v:.1f}%", va="center", fontsize=7)
a1.set_xscale("log")
a1.set_xlim(0.9, 25)
a1.xaxis.set_major_locator(FixedLocator([1, 2, 5, 10, 20]))
a1.xaxis.set_minor_locator(NullLocator())
a1.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"×{v:g}"))
for t in [2, 5, 10, 20]:
    a1.axvline(t, color=GRID, lw=0.6, zorder=0)
a1.axvline(1, color=REF, lw=0.9, ls=(0, (3, 2)), zorder=1)
a1.set_yticks(y, [g[1] for g in gens])
a1.set_ylim(len(gens) - 0.5, -0.5)
a1.set_xlabel("Median error for a typical being (×1 = exact)")
a1.set_title("a   Error against the true value", loc="left")
a2.set_yticks(y, [""] * len(gens))
a2.set_ylim(len(gens) - 0.5, -0.5)
a2.set_xlim(0, 118)
a2.set_xticks([0, 25, 50, 75, 100])
a2.set_xlabel("Correct side of one human (%)")
a2.set_title("b   Above or below a human: right call", loc="left")
legend_below(fig, [Line2D([], [], marker="o", ls="", ms=5, color=ONE, label="One-step fit (this paper)"),
                   Line2D([], [], marker="o", ls="", ms=5, color=TWO, label="Two-step method"),
                   Line2D([], [], color="#666666", lw=1.3, marker="|", ms=5, label="10th to 90th percentile of 20 runs")])
save(fig, "fig6_simulation")

# README image: Figure 1 as a PNG, redrawn from its PDF so the two never drift apart.
import subprocess  # noqa: E402
subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", str(OUT / "fig1_ladder.pdf"), str(OUT / "fig1_ladder")], check=True)
print("figures written to", OUT)
