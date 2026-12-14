"""Checks on the fit itself. Reads results/fit*.json and the raw answers; writes results/robustness.json.

1. Is value really linear in log(count)? Held-out log loss of the log-linear model against a model that
   gives every (being, count) outcome its own free value, and against a first-option-lean-only baseline.
   Same 10% question split as fit_direct.py. Done for both studies.
2. Estimates outside the tested counts: below 1e-4 points means more than 1,000,000 of a being per human,
   the largest count asked.
3. Anchor shift: the first run's 18 beings, fit on the first run's answers only versus on all answers.
   Shows how far adding 13 beings (and the questions about them) moved each model's numbers.
"""
import json
import math

import numpy as np

from common import MODELS, RESULTS, base_beings, load_answers
from fit_direct import SPACES, design, fit

models = list(MODELS)
out = {}


def saturated_design(rows):
    outcomes = sorted({(r[0], r[1]) for r in rows} | {(r[2], r[3]) for r in rows})
    idx = {o: i for i, o in enumerate(outcomes)}
    X = np.zeros((len(rows), len(outcomes) + 1))
    for k, (ea, na, eb, nb, _a) in enumerate(rows):
        X[k, idx[(ea, na)]] += 1
        X[k, idx[(eb, nb)]] -= 1
        X[k, -1] = 1.0
    return X[:, 1:]          # drop one outcome to fix the scale


def logloss(p, y):
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def sig(z):
    return 1 / (1 + np.exp(-np.clip(z, -30, 30)))


# 1. Shape of value against count.
for study in ["beings", "groups"]:
    shape = {}
    for m in models:
        rows = [r for r in load_answers(m, study=study) if r[4] in ("A", "B")]
        X, y, question, _keep = design(rows, SPACES[study])
        Xs = saturated_design(rows)
        rng = np.random.default_rng(0)
        qs = sorted(set(question))
        test_q = set(qs[i] for i in rng.choice(len(qs), len(qs) // 10, replace=False))
        mask = np.array([q in test_q for q in question])
        p_lin = sig(X[mask] @ fit(X[~mask], y[~mask]))
        p_sat = sig(Xs[mask] @ fit(Xs[~mask], y[~mask], ridge=1e-1))
        p_bias = np.full(mask.sum(), y[~mask].mean())
        shape[m] = {"log_linear": logloss(p_lin, y[mask]), "free_per_outcome": logloss(p_sat, y[mask]),
                    "position_only": logloss(p_bias, y[mask]),
                    "acc_log_linear": float(np.mean((p_lin > .5) == (y[mask] > .5))),
                    "acc_free": float(np.mean((p_sat > .5) == (y[mask] > .5)))}
        print(f"[{study}] {MODELS[m][0]:22s} log loss {shape[m]['log_linear']:.3f} / free {shape[m]['free_per_outcome']:.3f}"
              f" / lean only {shape[m]['position_only']:.3f}", flush=True)
    out[f"value_shape_{study}"] = shape

# 2. Estimates beyond the tested counts.
fit_res = json.loads((RESULTS / "fit.json").read_text())
others = [b for b in fit_res[models[0]]["points"] if b != "human"]
out["beyond_tested"] = [[MODELS[m][0], b, fit_res[m]["points"][b]] for m in models for b in others
                        if fit_res[m]["points"][b] < 1e-4]

# 3. Anchor shift: the 18 first-run beings, first-run answers only (v1) against all answers (this paper).
v1 = json.loads((RESULTS / "fit_v1_18beings.json").read_text())
base = [b for b in base_beings() if b != "human"]
shift = {}
for m in models:
    d = [math.log10(fit_res[m]["points"][b] / v1[m]["points"][b]) for b in base]
    r1 = np.argsort(np.argsort([v1[m]["points"][b] for b in base]))
    r2 = np.argsort(np.argsort([fit_res[m]["points"][b] for b in base]))
    shift[m] = {"median_factor": 10 ** float(np.median(d)), "spread_sd_log10": float(np.std(d)),
                "rank_corr": float(np.corrcoef(r1, r2)[0, 1]),
                "above_human_v1": sum(v1[m]["ci90"][b][0] > 100 for b in base),
                "above_human_now": sum(fit_res[m]["ci90"][b][0] > 100 for b in base)}
    print(f"{MODELS[m][0]:22s} shift x{shift[m]['median_factor']:.2f}  rank corr {shift[m]['rank_corr']:.3f}  "
          f"above human {shift[m]['above_human_v1']} -> {shift[m]['above_human_now']}")
out["anchor_shift"] = shift
(RESULTS / "robustness.json").write_text(json.dumps(out, indent=1))
