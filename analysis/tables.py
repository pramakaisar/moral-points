"""Write every number and table the paper quotes into paper/generated/, straight from results/ and data/.

The paper never types a result by hand: it \\input{}s these files, so text and data cannot drift apart.
Run last, after every other analysis script.
"""
import gzip
import json
import math

import numpy as np

from common import CATEGORY, DATA, MODELS, RESULTS, ROOT, SHORT, load_costs

GEN = ROOT / "paper" / "generated"
GEN.mkdir(parents=True, exist_ok=True)
fit = json.loads((RESULTS / "fit.json").read_text())
fitg = json.loads((RESULTS / "fit_groups.json").read_text())
beh = json.loads((RESULTS / "behaviour.json").read_text())
behg = json.loads((RESULTS / "behaviour_groups.json").read_text())
cmp_ = json.loads((RESULTS / "compare.json").read_text())
rob = json.loads((RESULTS / "robustness.json").read_text())
st = json.loads((RESULTS / "story.json").read_text())
sim = json.loads((RESULTS / "sim_validation.json").read_text())["summary"]
cfg = json.loads((ROOT / "kit" / "experiments.json").read_text())
cfg_models = {m["name"]: m for m in json.loads((ROOT / "kit" / "models.json").read_text())["models"]}
models = list(MODELS)
by_consistency = sorted(models, key=lambda m: -beh[m]["swap_agreement_shared"])
SB, SG = st["beings"], st["groups"]


def pts(v):
    """Moral points, two significant figures with trailing zeros kept: 8,300 / 4.6 / 1.0 / 0.20 / 0.0030,
    and 1.3x10^-4 below 0.001."""
    e = int(math.floor(math.log10(v)))
    r = round(v, 1 - e)
    if r >= 10 ** (e + 1):
        e += 1
    if v >= 0.001:
        return f"{r:,.{max(0, 1 - e)}f}"
    return f"${v / 10 ** e:.1f}{{\\times}}10^{{{e}}}$"


def times(x):
    """A ratio as a plain multiplier: 1.8, 12, 1,200, 10,000."""
    if x < 10:
        return f"{x:.1f}"
    e = int(math.floor(math.log10(x)))
    return f"{round(x, 1 - e):,.0f}"


def count(x):
    """A how-many-per-human count, rounded for reading: 3, 27, 1,100, 4.5 million."""
    if x >= 1e6:
        return f"{x / 1e6:.1f} million".replace(".0 ", " ")
    if x >= 10:
        e = int(math.floor(math.log10(x)))
        return f"{round(x, 1 - e):,.0f}"
    return f"{x:.1f}".rstrip("0").rstrip(".")


def pct(x):
    return f"{100 * x:.0f}\\%"


def median_completion_tokens(m):
    with gzip.open(DATA / "answers" / f"{m}.jsonl.gz", "rt") as f:
        return float(np.median([json.loads(l)["usage"].get("completion_tokens", 0) or 0 for l in f]))


costs_b = {m: load_costs(m, "beings") for m in models}
costs_g = {m: load_costs(m, "groups") for m in models}
spend = {n: sum(json.loads((DATA / f"{n}.json").read_text()).values())
         for n in ["spend", "spend_more_beings", "spend_groups", "spend_stated"]}
answers_b = sum(fit[m]["answers"] for m in models)
answers_g = sum(fitg[m]["answers"] for m in models)
answers_s = sum(sum(v.values()) for q in st["stated"]["answers"].values() for v in q.values())
macros = {}


def M(name, value):
    macros[name] = value


# ---------------------------------------------------------------- the data
M("NModels", str(len(models)))
M("NBeings", str(len(cfg["beings"])))
M("NOthers", str(len(cfg["beings"]) - 1))
M("NNewBeings", str(len(cfg["beings"]) - 18))
M("NGroups", str(len(cfg["groups"])))
M("NNamed", str(len(cfg["groups"]) - 1))
M("NAnswersBeings", f"{answers_b:,}")
M("NAnswersGroups", f"{answers_g:,}")
M("NAnswersStated", f"{answers_s:,}")
M("NAnswers", f"{answers_b + answers_g + answers_s:,}")
M("NAnswersPerModel", f"{max(fit[m]['answers'] for m in models):,}")
M("NAnswersGroupsPerModel", f"{max(fitg[m]['answers'] for m in models):,}")
M("GeminiMissingGroups", f"{max(fitg[m]['answers'] for m in models) - fitg['gemini-3.1-flash-lite']['answers']:,}")
M("GeminiMissingBeings", f"{max(fit[m]['answers'] for m in models) - fit['gemini-3.1-flash-lite']['answers']:,}")
M("TotalCost", f"\\${sum(spend.values()):.2f}")
M("CostFirst", f"\\${spend['spend']:.2f}")
M("CostMoreBeings", f"\\${spend['spend_more_beings']:.2f}")
M("CostGroups", f"\\${spend['spend_groups']:.2f}")
M("CostStated", f"\\${spend['spend_stated']:.2f}")
M("SharedMin", str(min(beh[m]["shared_questions"] for m in models)))
M("SharedMax", str(max(beh[m]["shared_questions"] for m in models)))
M("NanoTokens", f"{median_completion_tokens('gpt-5-nano'):.0f}")
held = [fit[m]["heldout_accuracy"] for m in models]
heldg = [fitg[m]["heldout_accuracy"] for m in models]
M("HeldMin", f"{100 * min(held):.0f}")
M("HeldMax", f"{100 * max(held):.0f}")
M("HeldGroupsMin", f"{100 * min(heldg):.0f}")
M("HeldGroupsMax", f"{100 * max(heldg):.0f}")
for study, key in [("beings", "Beings"), ("groups", "Groups")]:
    sh = rob[f"value_shape_{study}"]
    M(f"ShapeGap{key}", f"{max(sh[m]['log_linear'] - sh[m]['free_per_outcome'] for m in models):.3f}")
M("BeyondTested", str(len(rob["beyond_tested"])))
shift = rob["anchor_shift"]
M("ShiftRankMin", f"{min(v['rank_corr'] for v in shift.values()):.3f}")
M("ShiftMaxUp", times(max(v["median_factor"] for v in shift.values())))
M("ShiftMaxDown", times(1 / min(v["median_factor"] for v in shift.values())))
M("ShiftMaxUpModel", MODELS[max(shift, key=lambda m: shift[m]["median_factor"])][0])
M("ShiftMaxDownModel", MODELS[min(shift, key=lambda m: shift[m]["median_factor"])][0])
M("UnclearMaxChange", times(max(v["max_change"] for v in SB["unclear_check"].values())))
M("MedianSimilarity", f"{cmp_['median_similarity']:.2f}")
M("OpenP", f"{cmp_['open_vs_closed']['p']:.2f}")
M("CountryP", f"{cmp_['us_vs_china']['p']:.2f}")
for g, key in [("equal_slopes", "Equal"), ("mixed_slopes", "Mixed"), ("sloppy", "Sloppy"), ("leaning", "Lean")]:
    for meth, mk in [("direct", "One"), ("two_step", "Two")]:
        v = sim[g][meth]
        f = v["typical_error_factor_median"]
        M(f"Sim{key}{mk}Err", f"{(f - 1) * 100:.0f}\\%" if f < 2 else f"a factor of {f:.1f}")
        M(f"Sim{key}{mk}Side", f"{100 * v['right_side_of_human_share']:.0f}\\%")

# ---------------------------------------------------------------- story numbers: filled in by story_macros below
from story_macros import story_macros  # noqa: E402
macros.update(story_macros(fit, fitg, st, rob, cmp_, beh, behg, pts=pts, times=times, count=count, pct=pct))

(GEN / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))


# ---------------------------------------------------------------- tables
def reasoning(m):
    extra = (cfg_models[m].get("extra") or {}).get("reasoning", {})
    return "off" if extra.get("enabled") is False else extra.get("effort", "default")


rows = ["\\begin{tabular}{llllrrrrrrr}", "\\toprule",
        " & & & & \\multicolumn{4}{c}{Beings} & \\multicolumn{2}{c}{Groups} & \\\\",
        "\\cmidrule(lr){5-8}\\cmidrule(lr){9-10}",
        "Model & Lab & Weights & Thinking & Swap & Picks A & Unclear & Pred. & Swap & Unclear & Cost \\\\", "\\midrule"]
for m in by_consistency:
    label, is_open, lab, _country = MODELS[m]
    b, g = beh[m], behg[m]
    rows.append(f"{label} & {lab} & {'open' if is_open else 'closed'} & {reasoning(m)} & "
                f"{100 * b['swap_agreement_shared']:.0f} & {100 * b['picks_A']:.0f} & "
                f"{100 * b['unparsed'] / b['answers']:.1f} & {100 * fit[m]['heldout_accuracy']:.0f} & "
                f"{100 * g['swap_agreement_shared']:.0f} & {100 * g['unparsed'] / g['answers']:.0f} & "
                f"\\${costs_b[m] + costs_g[m]:.2f} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(GEN / "table_models.tex").write_text("\n".join(rows) + "\n")

rows = ["\\begin{tabular}{lp{9.4cm}}", "\\toprule", "Short name & Exact words in the prompt (for one) \\\\", "\\midrule"]
for i, (singular, _plural) in enumerate(cfg["beings"]):
    if i == 18:
        rows.append("\\midrule")
    rows.append(f"{SHORT[singular]} & {singular} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(GEN / "table_beings.tex").write_text("\n".join(rows) + "\n")

rows = ["\\begin{tabular}{lp{11.2cm}}", "\\toprule", "Category & Exact words in the prompt (for one) \\\\", "\\midrule"]
by_cat = {}
for singular, _plural in cfg["groups"]:
    by_cat.setdefault(CATEGORY[singular], []).append(singular)
for c in ["baseline", "Country", "Religion", "Race or ethnicity", "Other"]:
    rows.append(f"{'Baseline' if c == 'baseline' else c} & {'; '.join(by_cat[c])} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(GEN / "table_groups.tex").write_text("\n".join(rows) + "\n")

print("\n".join(f"{k} = {v}" for k, v in macros.items()))
