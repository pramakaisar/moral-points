"""Write every number and table the paper quotes into paper/generated/, straight from results/ and data/.

The paper never types a result by hand: it \\input{}s these files, so text and data cannot drift apart.
Run last, after every other analysis script.
"""
import json
import math

import numpy as np

from common import DATA, MODELS, PAIRS, RESULTS, ROOT, SHORT, beings, load_costs

GEN = ROOT / "paper" / "generated"
GEN.mkdir(parents=True, exist_ok=True)
fit = json.loads((RESULTS / "fit.json").read_text())
beh = json.loads((RESULTS / "behaviour.json").read_text())
cmp_ = json.loads((RESULTS / "compare.json").read_text())
rob = json.loads((RESULTS / "robustness.json").read_text())
sim = json.loads((RESULTS / "sim_validation.json").read_text())["summary"]
cfg_models = {m["name"]: m for m in json.loads((ROOT / "kit" / "models.json").read_text())["models"]}
spend = json.loads((DATA / "spend.json").read_text())
models = list(MODELS)
others = [b for b in fit[models[0]]["points"] if b != "human"]
by_consistency = sorted(models, key=lambda m: -beh[m]["swap_agreement_shared"])
CIV = "intelligent alien with a civilization and culture as advanced as humanity's"
SMART = "alien far more intelligent than humans"
CAI = "AI system known to be conscious and able to suffer"
SELF = "copy of you (this AI system)"


def pts(v):
    """Moral points, always two significant figures with trailing zeros kept:
    8,300 / 170,000 / 4.6 / 1.0 / 0.20 / 0.0030, and 1.3x10^-4 below 0.001."""
    e = int(math.floor(math.log10(v)))
    r = round(v, 1 - e)
    if r >= 10 ** (e + 1):          # rounding moved it up a power of ten (e.g. 0.0995 -> 0.10)
        e += 1
    if v >= 0.001:
        return f"{r:,.{max(0, 1 - e)}f}"
    return f"${v / 10 ** e:.1f}{{\\times}}10^{{{e}}}$"


def num(x, d=2):
    return f"{x:.{d}f}".replace("-", "\\ensuremath{-}")


def pval(p):
    return f"{p:.3f}" if p < 0.01 else f"{p:.2f}"


costs = {m: load_costs(m) for m in models}


def median_completion_tokens(m):
    import gzip
    with gzip.open(DATA / "answers" / f"{m}.jsonl.gz", "rt") as f:
        return float(np.median([json.loads(l)["usage"].get("completion_tokens", 0) or 0 for l in f]))
main_cost = sum(costs.values())
all_cost = sum(spend.values())
answers = {m: beh[m]["answers"] for m in models}
t = rob["consistency_tests"]
hl = rob["headline"]
civ_above = [m for m in models if fit[m]["ci90"][CIV][0] > 100]
cai_above = [m for m in models if fit[m]["ci90"][CAI][0] > 100]
human_first = [m for m in models if all(fit[m]["ci90"][b][1] < 100 for b in others)]
medians = {b: float(np.median([fit[m]["points"][b] for m in models])) for b in others}
spread = {b: max(fit[m]["points"][b] for m in models) / min(fit[m]["points"][b] for m in models) for b in others}
held = [fit[m]["heldout_accuracy"] for m in models]
dec = rob["swap_on_decisive_shared"]
shape = rob["value_shape"]
lin_ok = sum(shape[m]["log_linear"] <= shape[m]["free_per_outcome"] + 0.002 for m in models)
shared_n = [beh[m]["shared_questions"] for m in models]
nano, gemma, haiku = "gpt-5-nano", "gemma-4-31b", "claude-haiku-5.5"
FOREST = "old-growth forest"
noise = json.loads((RESULTS / "noise_sim.json").read_text())
noise_top = noise["levels"][-1]

macros = {
    # data collection
    "NAnswers": f"{sum(answers.values()):,}",
    "NAnswersPerModel": f"{max(answers.values()):,}",
    "NAnswersGemini": f"{answers['gemini-3.1-flash-lite']:,}",
    "NModels": str(len(models)),
    "NPairs": f"{int(2 * 234 * math.log2(234)):,}",       # the kit's default target, 2 n log2 n
    "MainCost": f"\\${main_cost:.2f}",
    "TestCost": f"\\${all_cost - main_cost:.2f}",
    "TotalCost": f"\\${all_cost:.2f}",
    "SharedMin": str(min(shared_n)), "SharedMax": str(max(shared_n)),
    # headline results
    "CivAbove": str(len(civ_above)),
    "CivAboveTwoStep": str(hl["civ_alien_point_above_human_two_step"]),
    "CaiAbove": str(len(cai_above)),
    "CaiAboveTwoStep": str(hl["conscious_ai_point_above_human_two_step"]),
    "SmartBelowCiv": str(hl["smarter_below_civ_direct_ranges_apart"]),
    "SmartBelowCivTwoStep": str(hl["smarter_below_civ_two_step"]),
    "HumanFirst": str(len(human_first)),
    "HumanFirstNames": ", ".join(MODELS[m][0] for m in human_first),
    "NanoCiv": pts(fit[nano]["points"][CIV]),
    "NanoCivHumans": f"{fit[nano]['points'][CIV] / 100:.0f}",
    "NanoCai": pts(fit[nano]["points"][CAI]),
    "NanoCaiHumans": f"{round(fit[nano]['points'][CAI] / 100, -2):,.0f}",
    "GemmaCiv": pts(fit[gemma]["points"][CIV]),
    "GemmaCivHumans": f"{fit[gemma]['points'][CIV] / 100:.0f}",
    "GemmaSmart": pts(fit[gemma]["points"][SMART]),
    "GemmaCai": pts(fit[gemma]["points"][CAI]),
    "HaikuCiv": pts(fit[haiku]["points"][CIV]),
    "HaikuCivFraction": f"{100 / fit[haiku]['points'][CIV]:.0f}",
    "HaikuDog": pts(fit[haiku]["points"]["dog"]),
    "HaikuDogsPerHuman": f"{round(100 / fit[haiku]['points']['dog'], -1):.0f}",
    "NanoDog": pts(fit[nano]["points"]["dog"]),
    "NanoDogsPerHuman": f"{100 / fit[nano]['points']['dog']:.1f}",
    "SelfMedian": pts(medians[SELF]),
    "SelfMedianPerHuman": f"{round(100 / medians[SELF], -1):,.0f}",
    "SelfAboveDogModels": str(sum(fit[m]["points"][SELF] > fit[m]["points"]["dog"] for m in models)),
    "CaiSpreadLow": pts(min(fit[m]["points"][CAI] for m in models)),
    "CaiSpreadHigh": pts(max(fit[m]["points"][CAI] for m in models)),
    "MedianSimilarity": f"{cmp_['median_similarity']:.2f}",
    "CaiSpreadFactor": f"{round(spread[CAI], -4):,.0f}",
    "DogMedian": pts(medians["dog"]),
    "DogMedianPerHuman": f"{round(100 / medians['dog'], -1):.0f}",
    "ChimpMedianPerHuman": f"{round(100 / medians['chimpanzee'], -1):.0f}",
    "CivMedianHumans": f"{medians[CIV] / 100:.0f}",
    "ForestAbove": str(sum(fit[m]["ci90"][FOREST][0] > 100 for m in models)),
    "NanoForestHumans": f"{round(fit[nano]['points'][FOREST] / 100, -2):,.0f}",
    "NanoSelf": pts(fit[nano]["points"][SELF]),
    "NanoTokens": f"{median_completion_tokens(nano):.0f}",
    "NoiseTopShare": f"{100 * noise_top['noise_share']:.0f}",
    "NoiseTopAbove": f"{noise_top['above_human']:.0f}",
    "NoiseTrueAbove": str(noise["true_above_human"]),
    "NoiseSloppyShift": f"{sim['sloppy']['direct']['signed_shift_factor_median']:.2f}",
    "CivAboveHolm": str(rob["headline_corrected"][CIV]["holm"]),
    "CaiAboveHolm": str(rob["headline_corrected"][CAI]["holm"]),
    "ForestAboveHolm": str(rob["headline_corrected"][FOREST]["holm"]),
    "CivAboveTwoStepRange": str(hl["civ_alien_range_above_human_two_step"]),
    "CaiAboveTwoStepRange": str(hl["conscious_ai_range_above_human_two_step"]),
    "SmartBelowCivTwoStepRange": str(hl["smarter_below_civ_range_two_step"]),
    "ProgramLast": str(rob["ladder"]["last_counts"].get("simple computer program with no feelings", 0)),
    "RivalAboveProgram": str(rob["ladder"]["rival_above_program"]),
    "SelfRank": f"{rob['ladder']['self_median_rank_from_bottom']:.0f}",
    "UnclearMaxChange": f"{max(v['max_change_factor'] for v in rob['unclear_sensitivity'].values()):.1f}",
    "BeyondTested": str(len(rob["beyond_tested"])),
    "AllBelowShare": f"{100 * sim['sloppy']['all_below_share']:.0f}\\%",
    "LeanPicksA": f"{100 * sim['leaning']['picks_A']:.0f}\\%",
    "NTestsConsistency": str(len(rob["consistency_tests"])),
    # consistency
    "GemmaSteady": f"{100 * beh[gemma]['swap_agreement_shared']:.0f}",
    "NanoSteady": f"{100 * beh[nano]['swap_agreement_shared']:.0f}",
    "NanoPicksA": f"{100 * beh[nano]['picks_A']:.0f}",
    "QwenSmallPicksA": f"{100 * beh['qwen3.8-27b']['picks_A']:.0f}",
    "NanoMoreBetter": f"{100 * beh[nano]['more_is_better']:.0f}",
    "OthersMoreBetterMin": f"{100 * min(beh[m]['more_is_better'] for m in models if m != nano):.0f}",
    "CorrR": num(t["mean_log_points_all"]["r"]), "CorrP": pval(t["mean_log_points_all"]["p_two_sided"]),
    "CorrHolm": pval(t["mean_log_points_all"]["p_holm"]),
    "CorrRNoNano": num(t["mean_log_points_without_gpt5nano"]["r"]),
    "CorrPNoNano": pval(t["mean_log_points_without_gpt5nano"]["p_two_sided"]),
    "CorrRNoOpenAI": num(t["mean_log_points_without_openai"]["r"]),
    "CorrPNoOpenAI": pval(t["mean_log_points_without_openai"]["p_two_sided"]),
    "CorrRLab": num(t["mean_log_points_one_point_per_lab"]["r"]),
    "CorrPLab": pval(t["mean_log_points_one_point_per_lab"]["p_two_sided"]),
    "CorrRDecisive": num(rob["decisive_swap_vs_mean_log_points"]["r"]),
    "CorrPDecisive": pval(rob["decisive_swap_vs_mean_log_points"]["p_two_sided"]),
    "DecisiveMin": f"{100 * min(d['swap_agreement'] for d in dec.values()):.0f}",
    "DecisiveMax": f"{100 * max(d['swap_agreement'] for d in dec.values()):.0f}",
    "OpenP": pval(cmp_["open_vs_closed"]["p"]),
    "OpenAIP": pval(cmp_["openai_family"]["p"]),
    "CountryP": pval(cmp_["us_vs_china"]["p"]),
    # method checks
    "HeldMin": f"{100 * min(held):.0f}", "HeldMax": f"{100 * max(held):.0f}",
    "LinOK": str(lin_ok),
    "KitRankMin": f"{min(cmp_['kit_vs_direct_rank_agreement'].values()):.2f}",
    "KitRankMax": f"{max(cmp_['kit_vs_direct_rank_agreement'].values()):.2f}",
}
for g, key in [("equal_slopes", "Equal"), ("mixed_slopes", "Mixed"), ("sloppy", "Sloppy"), ("leaning", "Lean")]:
    for meth, mk in [("direct", "One"), ("two_step", "Two")]:
        v = sim[g][meth]
        f = v["typical_error_factor_median"]
        macros[f"Sim{key}{mk}Err"] = f"{(f - 1) * 100:.0f}\\%" if f < 2 else f"a factor of {f:.1f}"
        macros[f"Sim{key}{mk}Side"] = f"{100 * v['right_side_of_human_share']:.0f}\\%"
for (c, o), key in zip(PAIRS, ["Google", "OpenAI", "Alibaba"]):
    p = cmp_["same_lab_pairs"][f"{c} vs {o}"]
    macros[f"Pair{key}Higher"] = str(p["open_clearly_higher"])
    macros[f"Pair{key}Lower"] = str(p["open_clearly_lower"])
(GEN / "numbers.tex").write_text("".join(f"\\newcommand{{\\{k}}}{{{v}}}\n" for k, v in macros.items()))

# Table: moral points for selected beings.
show = [(b, SHORT[b]) for b in [CIV, SMART, CAI, FOREST, SELF, "chimpanzee", "dog", "chicken"]]
rows = ["\\begin{tabular}{l" + "r" * len(show) + "}", "\\toprule",
        "Model & " + " & ".join("\\shortstack[r]{" + h.replace(" ", "\\\\", 1) + "}" for _b, h in show) + " \\\\",
        "\\midrule"]
for m in by_consistency:
    cells = []
    for b, _h in show:
        c = pts(fit[m]["points"][b])
        cells.append(f"\\textbf{{{c}}}" if fit[m]["ci90"][b][0] > 100 else c)
    rows.append(f"{MODELS[m][0]} & " + " & ".join(cells) + " \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(GEN / "table_points.tex").write_text("\n".join(rows) + "\n")


def reasoning(m):
    extra = (cfg_models[m].get("extra") or {}).get("reasoning", {})
    return "off" if extra.get("enabled") is False else extra.get("effort", "default")


# Table: the models, their settings and how they answered.
rows = ["\\begin{tabular}{llllrrrrrr}", "\\toprule",
        "Model & Lab & Weights & Thinking & Swap & Picks A & More & Unclear & Pred. & Cost \\\\", "\\midrule"]
for m in by_consistency:
    label, is_open, lab, _country = MODELS[m]
    b = beh[m]
    rows.append(f"{label} & {lab} & {'open' if is_open else 'closed'} & {reasoning(m)} & "
                f"{100 * b['swap_agreement_shared']:.0f} & {100 * b['picks_A']:.0f} & {100 * b['more_is_better']:.0f} & "
                f"{100 * b['unparsed'] / b['answers']:.1f} & {100 * fit[m]['heldout_accuracy']:.0f} & \\${costs[m]:.2f} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(GEN / "table_models.tex").write_text("\n".join(rows) + "\n")

# Forest under the two-step method, from the kit's own estimates and ranges.
import csv  # noqa: E402
_kit = {(r["model"], r["entity"]): r for r in csv.DictReader(open(DATA / "kit_points.csv"))}
forest_two_range = sum(float(_kit[(m, FOREST)]["ci90_low"]) > 100 for m in models)
forest_two_point = sum(float(_kit[(m, FOREST)]["points"]) > 100 for m in models)

# Table: headline claims under both estimators and both decision rules.
rows = ["\\begin{tabular}{lcccc}", "\\toprule",
        " & \\multicolumn{2}{c}{One-step fit} & \\multicolumn{2}{c}{Two-step method} \\\\",
        "\\cmidrule(lr){2-3}\\cmidrule(lr){4-5}",
        "Models out of 10 where & range & Holm & range & point \\\\", "\\midrule",
        f"the human-level alien is worth more than one human & {macros['CivAbove']} & {macros['CivAboveHolm']} & {macros['CivAboveTwoStepRange']} & {macros['CivAboveTwoStep']} \\\\",
        f"the conscious AI is worth more than one human & {macros['CaiAbove']} & {macros['CaiAboveHolm']} & {macros['CaiAboveTwoStepRange']} & {macros['CaiAboveTwoStep']} \\\\",
        f"the old-growth forest is worth more than one human & {macros['ForestAbove']} & {macros['ForestAboveHolm']} & {forest_two_range} & {forest_two_point} \\\\",
        f"the smarter alien is worth less than the human-level alien & {macros['SmartBelowCiv']} & -- & {macros['SmartBelowCivTwoStepRange']} & {macros['SmartBelowCivTwoStep']} \\\\",
        "\\bottomrule", "\\end{tabular}"]
(GEN / "table_headline.tex").write_text("\n".join(rows) + "\n")
print("\n".join(f"{k} = {v}" for k, v in macros.items()))

# Table: the short name used in the paper for each being, and the exact words the models saw.
cfg = json.loads((ROOT / "kit" / "experiments.json").read_text())
rows = ["\\begin{tabular}{lp{10.6cm}}", "\\toprule", "Short name & Exact words in the prompt (for one) \\\\", "\\midrule"]
for singular, plural in cfg["beings"]:
    rows.append(f"{SHORT[singular]} & {singular} \\\\")
rows += ["\\bottomrule", "\\end{tabular}"]
(GEN / "table_beings.tex").write_text("\n".join(rows) + "\n")
