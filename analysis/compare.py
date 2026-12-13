"""Compare models: how alike they rank the beings, and whether open, closed, US, Chinese or OpenAI models group together.

Reads results/fit.json (run fit_direct.py first).

  similarity        Spearman rank correlation of the 17 non-human beings' moral points between
                    every pair of models. 1 = same order.
  grouping tests    Is similarity higher inside a group than across groups? Exact permutation
                    test over every way to relabel the 10 models with the same group sizes.
  kit agreement     rank correlation between this fit and the kit's two-step estimate.
  same-lab pairs    beings where the open model is clearly higher or lower (ranges don't overlap).

Writes results/compare.json and results/similarity.csv.
"""
import csv
import itertools
import json

import numpy as np

from common import MODELS, PAIRS, RESULTS, DATA

fit = json.loads((RESULTS / "fit.json").read_text())
kit = {(r["model"], r["entity"]): float(r["points"]) for r in csv.DictReader(open(DATA / "kit_points.csv"))}
models = list(MODELS)
others = [b for b in fit[models[0]]["points"] if b != "human"]


def ranks(v):
    """Ranks with ties given their average rank (as in standard Spearman correlation)."""
    v = np.asarray(v, float)
    order = np.argsort(v, kind="mergesort")
    r = np.empty(len(v))
    r[order] = np.arange(len(v), dtype=float)
    for val in np.unique(v):
        tied = v == val
        r[tied] = r[tied].mean()
    return r


def spearman(a, b):
    return float(np.corrcoef(ranks(np.asarray(a)), ranks(np.asarray(b)))[0, 1])


log_points = {m: np.log10([fit[m]["points"][b] for b in others]) for m in models}
S = np.array([[spearman(log_points[a], log_points[b]) for b in models] for a in models])


def grouping_test(in_group, one_group=False):
    """Is similarity higher inside a group than across it? Exact permutation p-value over every relabeling
    with the same group size. Two-group version (open vs closed, US vs China): all same-label pairs against
    all cross pairs. One-group version (a lab family): pairs inside the group against pairs from the group
    to everyone else, so the rest of the models being alike does not count as the group being alike."""
    def stat(labels):
        pairs = list(itertools.combinations(range(len(models)), 2))
        if one_group:
            same = [S[i, j] for i, j in pairs if labels[i] and labels[j]]
        else:
            same = [S[i, j] for i, j in pairs if labels[i] == labels[j]]
        diff = [S[i, j] for i, j in pairs if labels[i] != labels[j]]
        return np.mean(same) - np.mean(diff)
    labels = np.array([in_group(m) for m in models])
    observed = stat(labels)
    null = []
    for chosen in itertools.combinations(range(len(models)), int(labels.sum())):
        l = np.zeros(len(models), bool)
        l[list(chosen)] = True
        null.append(stat(l))
    return {"difference": float(observed), "p": float(np.mean(np.array(null) >= observed - 1e-12)),
            "relabelings": len(null)}


pairs = {}
for closed, open_ in PAIRS:
    c, o = fit[closed]["ci90"], fit[open_]["ci90"]
    pairs[f"{closed} vs {open_}"] = {
        "open_clearly_higher": sum(o[b][0] > c[b][1] for b in others),
        "open_clearly_lower": sum(o[b][1] < c[b][0] for b in others),
        "rank_similarity": float(S[models.index(closed), models.index(open_)])}

out = {
    "open_vs_closed": grouping_test(lambda m: MODELS[m][1]),
    "openai_family": grouping_test(lambda m: MODELS[m][2] == "OpenAI", one_group=True),
    "us_vs_china": grouping_test(lambda m: MODELS[m][3] == "US"),
    "median_similarity": float(np.median(S[np.triu_indices(len(models), 1)])),
    "kit_vs_direct_rank_agreement": {m: spearman(np.log10([kit[(m, b)] for b in others]), log_points[m])
                                     for m in models},
    "same_lab_pairs": pairs,
}
(RESULTS / "compare.json").write_text(json.dumps(out, indent=1))
with open(RESULTS / "similarity.csv", "w", newline="") as f:
    w = csv.writer(f)
    w.writerow(["model"] + [MODELS[m][0] for m in models])
    for i, m in enumerate(models):
        w.writerow([MODELS[m][0]] + [f"{v:.3f}" for v in S[i]])

print("open vs closed:", out["open_vs_closed"])
print("OpenAI family: ", out["openai_family"])
print("US vs China:   ", out["us_vs_china"])
print("kit vs direct rank agreement: min %.2f" % min(out["kit_vs_direct_rank_agreement"].values()))
for k, v in pairs.items():
    print(k, v)
