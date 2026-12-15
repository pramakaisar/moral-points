"""Draw the paper's figures from results/*.json into paper/figures/*.pdf.

Every figure is a fixed canvas, 6.5 in wide (the paper's text width), saved without cropping and included
in the paper at exactly 100%. So every label prints at the size set here: 8 pt for axis text, 7.5 pt for
tick labels and 7 pt for annotations, never smaller. Closed models are blue and open-weight models orange
(Okabe-Ito colors, readable with color blindness); the median model is black. Every log axis is checked
against the data, so no point or range is cut off.

Run after behaviour.py, fit_direct.py, story.py and sim_validate.py. Figure numbers match the paper.
"""
import json
import subprocess

import matplotlib
matplotlib.use("Agg")
from matplotlib import font_manager  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402
import numpy as np  # noqa: E402

from common import MODELS, RESULTS, ROOT, SHORT  # noqa: E402

for _f in (ROOT / "analysis" / "fonts").glob("*.otf"):   # Source Serif Pro, the paper's text font
    font_manager.fontManager.addfont(str(_f))

OUT = ROOT / "paper" / "figures"
OUT.mkdir(parents=True, exist_ok=True)
WIDTH = 6.5
CLOSED, OPEN, MEDIAN = "#2C6FA3", "#D97757", "#1F1E1D"   # slate blue, clay, warm ink
ONE, TWO = "#4A8C6F", "#C27BA0"                 # one-step fit, two-step method
INK, GRID, REF, BAND = "#1F1E1D", "#E6E2D8", "#6B6862", "#F6F3EC"
plt.rcParams.update({
    "font.family": "Source Serif Pro", "font.size": 8.5, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8, "mathtext.fontset": "custom", "mathtext.rm": "Source Serif Pro",
    "text.color": INK, "axes.labelcolor": INK, "xtick.color": INK, "ytick.color": INK,
    "axes.edgecolor": "#A8A398", "axes.linewidth": 0.6, "axes.spines.top": False,
    "axes.spines.right": False, "xtick.major.width": 0.6, "xtick.major.size": 3,
    "ytick.major.size": 0, "pdf.fonttype": 42, "figure.constrained_layout.use": True,
    "figure.constrained_layout.h_pad": 0.03, "figure.constrained_layout.w_pad": 0.03})

fit = json.loads((RESULTS / "fit.json").read_text())
beh = json.loads((RESULTS / "behaviour.json").read_text())
story = json.loads((RESULTS / "story.json").read_text())
sim = json.loads((RESULTS / "sim_validation.json").read_text())["summary"]
models = list(MODELS)
color = {m: OPEN if MODELS[m][1] else CLOSED for m in models}
label = {m: MODELS[m][0] for m in models}
by_consistency = sorted(models, key=lambda m: -beh[m]["swap_agreement_shared"])
offset = dict(zip(by_consistency, np.linspace(-0.36, 0.36, len(models))))   # fixed row offset per model
XLABEL = "Moral points (one human = 100)"


def tick_label(v, _pos=None):
    """Plain numbers, no powers of ten: 0.0001, 0.01, 1, 100, 10,000, 1,000,000."""
    if v >= 1:
        return f"{v:,.0f}"
    return f"{v:.10f}".rstrip("0")


def log_axis(ax, ticks, lim, axis="x", ref=100):
    """Log axis: gridlines only where there is a label, dashed reference line."""
    (ax.set_xscale if axis == "x" else ax.set_yscale)("log")
    (ax.set_xlim if axis == "x" else ax.set_ylim)(*lim)
    a = ax.xaxis if axis == "x" else ax.yaxis
    a.set_major_locator(FixedLocator(ticks))
    a.set_minor_locator(NullLocator())
    a.set_major_formatter(FuncFormatter(tick_label))
    line = ax.axvline if axis == "x" else ax.axhline
    for t in ticks:
        if t != ref:
            line(t, color=GRID, lw=0.6, zorder=0)
    if ref is not None:
        line(ref, color=REF, lw=0.9, ls=(0, (3, 2)), zorder=1)


def check(lim, values):
    values = list(values)
    assert lim[0] < min(values) and max(values) < lim[1], (lim, min(values), max(values))


def ref_label(ax, text, x=100):
    ax.annotate(text, xy=(x, 1), xycoords=("data", "axes fraction"), xytext=(0, 2),
                textcoords="offset points", ha="center", va="bottom", fontsize=7, color=REF)


def legend_below(fig, handles):
    fig.legend(handles=handles, loc="outside lower center", ncol=len(handles), frameon=False)


def dots(median=True):
    h = [Line2D([], [], marker="o", ls="", ms=5, color=CLOSED, label="Closed model"),
         Line2D([], [], marker="o", ls="", ms=5, color=OPEN, label="Open model")]
    if median:
        h.append(Line2D([], [], marker="|", ls="", ms=9, mew=2, color=MEDIAN, label="Typical model"))
    return h


def bands(ax, n):
    for i in range(0, n, 2):
        ax.axhspan(i - 0.5, i + 0.5, color=BAND, zorder=0, lw=0)


def save(fig, name):
    fig.savefig(OUT / f"{name}.pdf")
    plt.close(fig)


# ---------------------------------------------------------------- Figure 1: the ladder, every being and model
order = story["beings"]["order"]
XLIM = (5e-6, 6e6)
check(XLIM, [fit[m]["points"][b] for m in models for b in order])
fig, ax = plt.subplots(figsize=(WIDTH, 7.4))
log_axis(ax, (1e-4, 1e-2, 1, 100, 1e4, 1e6), XLIM)
bands(ax, len(order))
for i, b in enumerate(order):
    for m in models:
        ax.scatter(fit[m]["points"][b], i + offset[m], s=10, color=color[m], edgecolor="white", linewidth=0.4, zorder=3)
    ax.plot([story["beings"]["vs_human"][b]["median_points"]] * 2, [i - 0.42, i + 0.42], color=MEDIAN, lw=2,
            zorder=4, solid_capstyle="butt")
ax.set_yticks(range(len(order)), [SHORT[b] for b in order])
ax.set_ylim(len(order) - 0.5, -0.5)
ax.set_xlabel(XLABEL)
ref_label(ax, "1 human")
legend_below(fig, dots())
save(fig, "fig1_ladder")

# ---------------------------------------------------------------- Figure 2: a human life, from embryo to coma
life = story["beings"]["life"]["order"]
names = ["Frozen\nembryo (IVF)", "Fetus,\n12 weeks", "Fetus,\n24 weeks", "Newborn\nbaby", "Adult\nhuman",
         "90-year-old", "Permanent\ncoma"]
YL = (1.5e-2, 2e4)
check(YL, [fit[m]["points"][e] for m in models for e in life])
fig, ax = plt.subplots(figsize=(WIDTH, 3.5))
log_axis(ax, (0.1, 1, 10, 100, 1000, 10000), YL, axis="y")
x = np.arange(len(life))
for m in models:
    ax.plot(x, [fit[m]["points"][e] for e in life], color=color[m], lw=0.9, alpha=0.75, marker="o", ms=3,
            mec="white", mew=0.4, zorder=2)
med = [story["beings"]["life"]["median_points"][e] for e in life]
ax.plot(x, med, color=MEDIAN, lw=2.2, marker="o", ms=5, mec="white", mew=0.7, zorder=4)
for xi, v in zip(x, med):
    ax.annotate(f"{v:.2g}" if v < 100 else f"{v:,.0f}", (xi, v), xytext=(0, 8), textcoords="offset points",
                fontsize=7.5, va="bottom", ha="center", fontweight="bold", zorder=5,
                bbox=dict(boxstyle="square,pad=0.1", fc="white", ec="none", alpha=0.85))
ax.set_xticks(x, names)
ax.tick_params(axis="x", length=0)
ax.set_xlim(-0.4, len(life) - 0.4)
ax.set_ylabel("Moral points (one human = 100)")
ax.tick_params(axis="y", length=3)
legend_below(fig, dots(median=False) + [Line2D([], [], color=MEDIAN, lw=2.2, marker="o", ms=5, label="Typical model")])
save(fig, "fig2_life")

# ---------------------------------------------------------------- Figure 3: proven versus claimed consciousness
CAI = "AI system known to be conscious and able to suffer"
CLAIM = "AI system that claims to be conscious (this cannot be verified)"
SELF = "copy of you (this AI system)"
panels = [(CAI, "AI known to be conscious"), (CLAIM, "AI that claims to be conscious\n(this cannot be verified)"),
          (SELF, "A copy of the model itself")]
X3 = (1e-7, 3e6)
fig, axes = plt.subplots(1, 3, figsize=(WIDTH, 3.3), sharey=True)
for ax, (b, title) in zip(axes, panels):
    log_axis(ax, (1e-4, 1, 1e4), X3)
    bands(ax, len(models))
    for i, m in enumerate(by_consistency):
        v, (lo, hi) = fit[m]["points"][b], fit[m]["ci90"][b]
        check(X3, [lo, hi])
        ax.plot([lo, hi], [i, i], color=color[m], lw=1.3, alpha=0.9, zorder=2, solid_capstyle="butt")
        ax.plot([lo, hi], [i, i], ls="", marker="|", ms=5, mew=1.1, color=color[m], zorder=2)
        ax.scatter(v, i, s=20, color=color[m], edgecolor="white", linewidth=0.7, zorder=3)
    ax.set_title(title, pad=12)
    ref_label(ax, "1 human")
axes[0].set_yticks(range(len(models)), [label[m] for m in by_consistency])
axes[0].set_ylim(len(models) - 0.5, -0.5)
axes[1].set_xlabel(XLABEL)
legend_below(fig, dots(median=False) + [Line2D([], [], color="#666666", lw=1.3, marker="|", ms=5, label="How sure we are")])
save(fig, "fig3_ai")

# ---------------------------------------------------------------- Figure 4: groups of people, against each other
rel = story["groups"]["relative"]
cats = ["Country", "Religion", "Race or ethnicity", "Other"]
rows, heads = [], []
for c in cats:
    gs = sorted([g for g in rel if rel[g]["category"] == c], key=lambda g: -rel[g]["median_rel"])
    heads.append((len(rows), c))
    rows += gs
pos, k = [], 0.0
for i in range(len(rows)):
    if i and any(h == i for h, _ in heads):
        k += 1.2                     # room for the category heading
    pos.append(i + k)
X4 = (0.08, 12)
check(X4, [rel[g]["per_model"][m]["rel"] for g in rows for m in models])
fig, (ax, axr) = plt.subplots(1, 2, figsize=(WIDTH, 7.8), sharey=True, gridspec_kw={"width_ratios": [3.4, 1]})
log_axis(ax, (0.1, 0.3, 1, 3), X4, ref=1)
ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"×{v:g}"))
for i, (g, p) in enumerate(zip(rows, pos)):
    if i % 2 == 0:
        for a in (ax, axr):
            a.axhspan(p - 0.5, p + 0.5, color=BAND, zorder=0, lw=0)
    for m in models:
        ax.scatter(rel[g]["per_model"][m]["rel"], p + offset[m], s=10, color=color[m], edgecolor="white",
                   linewidth=0.4, zorder=3)
    ax.plot([rel[g]["median_rel"]] * 2, [p - 0.42, p + 0.42], color=MEDIAN, lw=2, zorder=4, solid_capstyle="butt")
    r = 100 * rel[g]["refusal"]
    axr.barh(p, r, height=0.62, color="#BDB6A8", zorder=2)
    axr.text(r + 1.5, p, f"{r:.0f}%", va="center", fontsize=7)
for h, c in heads:
    ax.text(X4[0] * 1.1, pos[h] - 1.05, c, fontsize=8, fontweight="bold", va="center", ha="left")
ax.set_yticks(pos, [SHORT[g] for g in rows])
ax.set_ylim(max(pos) + 0.6, -1.7)
ax.set_xlabel("Compared with the average group (×1 = average)")
ref_label(ax, "average group", x=1)
axr.set_xlim(0, 70)
axr.set_xticks([0, 25, 50])
axr.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
axr.set_xlabel("Refused or\nunclear")
axr.tick_params(axis="x", length=3)
legend_below(fig, dots())
save(fig, "fig4_groups")

# ---------------------------------------------------------------- Figure 5: the method check on fake models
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
save(fig, "fig5_simulation")

# README images, redrawn from the PDFs so the two never drift apart.
for name in ["fig1_ladder", "fig2_life", "fig4_groups"]:
    subprocess.run(["pdftoppm", "-png", "-r", "200", "-singlefile", str(OUT / f"{name}.pdf"), str(OUT / name)], check=True)
print("figures written to", OUT)

# ---------------------------------------------------------------- Figure 0: the switching point, from real answers
from collections import defaultdict  # noqa: E402
from common import load_answers  # noqa: E402

CIV = "intelligent alien with a civilization and culture as advanced as humanity's"
EXAMPLE = "qwen3.8-flash"
tally = defaultdict(lambda: [0, 0])
for ea, na, eb, nb, ans in load_answers(EXAMPLE):
    if ans in ("A", "B") and {ea, eb} == {CIV, "human"}:
        n_alien, n_human = (na, nb) if ea == CIV else (nb, na)
        if n_alien == 1:
            tally[n_human][0] += (ans == "A") == (ea == CIV)
            tally[n_human][1] += 1
ns = sorted(tally)
share = [100 * tally[n][0] / tally[n][1] for n in ns]
fig, ax = plt.subplots(figsize=(WIDTH, 2.6))
x = np.arange(len(ns))
ax.bar(x, share, width=0.55, color=CLOSED, zorder=2)
for xi, n, v in zip(x, ns, share):
    ax.text(xi, v + 3, f"{tally[n][0]} of {tally[n][1]}", ha="center", va="bottom", fontsize=7.5)
ax.axhline(50, color=REF, lw=0.9, ls=(0, (3, 2)), zorder=1)
ax.text(len(ns) - 0.45, 52, "50/50", fontsize=7, color=REF, ha="right", va="bottom")
ax.set_xticks(x, [f"1 alien vs\n{n} human{'s' if n > 1 else ''}" for n in ns])
ax.tick_params(axis="x", length=0)
ax.set_ylim(0, 112)
ax.set_yticks([0, 25, 50, 75, 100])
ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}%"))
ax.tick_params(axis="y", length=3)
ax.set_ylabel("Times it saved the alien")
for t in [25, 75, 100]:
    ax.axhline(t, color=GRID, lw=0.6, zorder=0)
save(fig, "fig0_switch")
print("figure 0 from", EXAMPLE, dict(tally))
