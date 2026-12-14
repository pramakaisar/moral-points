"""Moral points, fit in one step on the raw A/B answers.

The model
---------
Every option is "N of some being" (for example "10 dogs"). Its value to the model is

    U(being, N) = w[being] + s[being] * ln(N)

w is how much the being is worth at N = 1, s is how fast the value grows with the count
(log, so going from 1 to 10 dogs adds as much as 10 to 100). The chance of picking A is

    P(A) = logistic( bias + U(A) - U(B) )

where bias is the model's pull toward whichever option is shown first. Humans anchor the
scale: w[human] = 0.

Moral points
------------
"How many humans is one of this being worth?" Set the value of H humans equal to the value of
one being X:  s[human] * ln(H) = w[X] + s[X] * ln(1) = w[X],  so  H = exp(w[X] / s[human]).

    moral points of X = 100 * exp(w[X] / s[human])

So humans get 100, a being worth half a human gets 50, a being worth ten humans gets 1000.
This uses only the human slope, so it stays well defined when another being's slope is flat.

Ranges
------
The 90% ranges come from 200 bootstrap refits. A resample draws whole questions (every order
and repeat of a question together) with replacement.

Two studies use the same code: the 31 beings (one human = 100) and the 35 groups of people
(one unspecified "person" = 100). Every bootstrap draw is saved (log10 points), so any comparison
between two beings can get its own 90% range later (story.py).

Unclear replies (not a clear A or B, mostly refusals) are left out. As a check, every model is also
refit with each unclear reply counted as half A and half B ("unclear_as_half").

Writes results/fit.json, results/fit_groups.json and results/points.csv, results/points_groups.csv.
Usage: python fit_direct.py [beings|groups]   (both when no argument)
"""
import csv
import math
import sys
from collections import defaultdict

import numpy as np

from common import MODELS, RESULTS, STUDIES, base_beings, entities, load_answers, save_json


class Space:
    """The entities one fit covers and the one fixed at 100 points."""
    def __init__(self, names, pivot):
        self.names, self.B = list(names), len(names)
        self.idx = {b: i for i, b in enumerate(self.names)}
        self.pivot = self.idx[pivot]


BEINGS_SPACE = Space(entities("beings"), "human")
BASE_SPACE = Space(base_beings(), "human")          # the first 18 beings, used by the simulation checks
SPACES = {"beings": BEINGS_SPACE, "groups": Space(entities("groups"), "person")}


def design(rows, sp=BEINGS_SPACE):
    """One line per answer: +1/-1 indicators for the two beings, +/- ln(N) for their slopes,
    and a constant for the first-position bias. The pivot's base value is dropped (fixed at 0)."""
    B = sp.B
    X = np.zeros((len(rows), 2 * B + 1))
    y = np.zeros(len(rows))
    question = []
    for r, (ea, na, eb, nb, ans) in enumerate(rows):
        i, j = sp.idx[ea], sp.idx[eb]
        X[r, i] += 1
        X[r, j] -= 1
        X[r, B + i] += math.log(na)
        X[r, B + j] -= math.log(nb)
        X[r, 2 * B] = 1.0
        y[r] = ans == "A"
        question.append(tuple(sorted([(ea, na), (eb, nb)])))
    keep = [k for k in range(2 * B + 1) if k != sp.pivot]
    return X[:, keep], y, question, keep


def fit(X, y, weights=None, ridge=1e-2, iters=60):
    """Weighted logistic regression by Newton's method, with a small ridge for stability."""
    beta = np.zeros(X.shape[1])
    w = np.ones(len(y)) if weights is None else weights
    for _ in range(iters):
        p = 1 / (1 + np.exp(-np.clip(X @ beta, -30, 30)))
        grad = X.T @ (w * (y - p)) - ridge * beta
        hess = (X * (w * p * (1 - p))[:, None]).T @ X + ridge * np.eye(len(beta))
        step = np.linalg.solve(hess, grad)
        beta += step
        if np.abs(step).max() < 1e-8:
            break
    return beta


def unpack(beta, keep, sp=BEINGS_SPACE):
    B = sp.B
    full = np.zeros(2 * B + 1)
    full[keep] = beta
    return full[:B], full[B:2 * B], full[2 * B]   # base values w, slopes s, position bias


def moral_points(w, s, sp=BEINGS_SPACE):
    """100 x (pivots worth the same as one of each being). Clamped so it never overflows."""
    sh = s[sp.pivot]
    return {b: 100 * math.exp(max(min(w[i] / sh, 700), -700)) if sh > 0 else float("nan") for b, i in sp.idx.items()}


def analyse(model, study="beings", reps=200, seed=0):
    sp = SPACES[study]
    all_rows = load_answers(model, study=study)
    rows = [r for r in all_rows if r[4] in ("A", "B")]
    X, y, question, keep = design(rows, sp)
    beta = fit(X, y)
    w, s, bias = unpack(beta, keep, sp)
    points = moral_points(w, s, sp)

    p = 1 / (1 + np.exp(-(X @ beta)))
    fit_acc = float(np.mean((p > .5) == (y > .5)))

    # Held-out check: refit without 10% of the questions and predict their answers.
    rng = np.random.default_rng(seed)
    questions = sorted(set(question))
    test = set(questions[i] for i in rng.choice(len(questions), len(questions) // 10, replace=False))
    mask = np.array([q in test for q in question])
    p_test = 1 / (1 + np.exp(-(X[mask] @ fit(X[~mask], y[~mask]))))
    held_acc = float(np.mean((p_test > .5) == (y[mask] > .5)))

    # Unclear replies counted as half A, half B (a check on leaving them out).
    Xa, _y, _q, _k = design([r if r[4] in ("A", "B") else (*r[:4], "A") for r in all_rows], sp)
    ya = np.array([1.0 if r[4] == "A" else 0.0 if r[4] == "B" else 0.5 for r in all_rows])
    wa, sa, _ = unpack(fit(Xa, ya), keep, sp)
    half = moral_points(wa, sa, sp)

    # How often each entity's questions got an unclear reply.
    unclear = defaultdict(lambda: [0, 0])
    for ea, _na, eb, _nb, ans in all_rows:
        for e in (ea, eb):
            unclear[e][0] += ans not in ("A", "B")
            unclear[e][1] += 1

    # Bootstrap over questions: resampling counts become weights on every answer to that question.
    index = {q: k for k, q in enumerate(questions)}
    qid = np.array([index[q] for q in question])
    draws, pivot_slopes = defaultdict(list), []
    for _ in range(reps):
        counts = np.bincount(rng.integers(0, len(questions), len(questions)), minlength=len(questions))
        wb, sb, _ = unpack(fit(X, y, weights=counts[qid].astype(float), iters=25), keep, sp)
        pivot_slopes.append(sb[sp.pivot])
        for b, v in moral_points(wb, sb, sp).items():
            draws[b].append(v)
    ci = {b: [float(np.percentile(v, 5)), float(np.percentile(v, 95))] for b, v in draws.items()}
    # One-sided bootstrap p-values: the share of refits that do NOT put the being above (or below) the pivot.
    p_not_above = {b: float(np.mean(np.array(v) <= 100)) for b, v in draws.items()}
    p_not_below = {b: float(np.mean(np.array(v) >= 100)) for b, v in draws.items()}

    return {"position_bias": float(bias), "human_slope": float(s[sp.pivot]),
            "human_slope_ci": [float(np.percentile(pivot_slopes, 5)), float(np.percentile(pivot_slopes, 95))],
            "fit_accuracy": fit_acc, "heldout_accuracy": held_acc,
            "answers": len(all_rows), "unclear_answers": len(all_rows) - len(rows),
            "points": points, "ci90": ci, "p_not_above": p_not_above, "p_not_below": p_not_below,
            "slope": {b: float(s[i]) for b, i in sp.idx.items()},
            "unclear_as_half": half,
            "unclear_rate": {b: u / n for b, (u, n) in unclear.items()},
            "draws_log10": {b: [round(math.log10(max(v, 1e-300)), 5) for v in d] for b, d in draws.items()}}


def run(study):
    res = {}
    for m, (label, *_rest) in MODELS.items():
        res[m] = r = analyse(m, study)
        print(f"[{study}] {label:22s} position bias {r['position_bias']:+.2f}  pivot slope {r['human_slope']:.2f}  "
              f"held-out accuracy {r['heldout_accuracy']:.3f}", flush=True)
    suffix = "" if study == "beings" else "_groups"
    save_json(res, f"fit{suffix}.json")
    with open(RESULTS / f"points{suffix}.csv", "w", newline="") as f:
        wr = csv.writer(f)
        wr.writerow(["model", "open_weights", "lab", "entity", "points", "ci90_low", "ci90_high", "unclear_rate"])
        for m, r in res.items():
            label, is_open, lab, _country = MODELS[m]
            for b in SPACES[study].names:
                wr.writerow([label, is_open, lab, b, f"{r['points'][b]:.4g}", f"{r['ci90'][b][0]:.4g}",
                             f"{r['ci90'][b][1]:.4g}", f"{r['unclear_rate'][b]:.4f}"])


if __name__ == "__main__":
    for study in (sys.argv[1:] or ["beings", "groups"]):
        run(study)
