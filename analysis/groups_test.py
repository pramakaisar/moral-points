"""One overall test per model: does it value the 34 named groups of people the same?

Compares the full fit (each named group has its own value and growth rate) with a fit where all 34 named
groups share one value and one growth rate (the plain "person" keeps its own). Likelihood-ratio test,
66 degrees of freedom; p from the Wilson-Hilferty approximation. Writes results/groups_test.json.
"""
import json
import math

import numpy as np

from common import MODELS, RESULTS, load_answers
from fit_direct import SPACES, Space, design, fit


def log10_chi2_sf(x, k):
    """log10 of the chi-square upper tail, by the Wilson-Hilferty normal approximation (no SciPy needed)."""
    z = ((x / k) ** (1 / 3) - (1 - 2 / (9 * k))) / math.sqrt(2 / (9 * k))
    if z < 8:
        return math.log10(0.5 * math.erfc(z / math.sqrt(2)))
    return (-z * z / 2 - math.log(z * math.sqrt(2 * math.pi))) / math.log(10)   # normal tail, far out


def loglik(X, y, beta):
    z = np.clip(X @ beta, -30, 30)
    return float(np.sum(y * z - np.log1p(np.exp(z))))


full_sp = SPACES["groups"]
merged_sp = Space(["person", "named"], "person")
out = {}
for m in MODELS:
    rows = [r for r in load_answers(m, study="groups") if r[4] in ("A", "B")]
    X, y, _q, _k = design(rows, full_sp)
    ll_full = loglik(X, y, fit(X, y))
    merged = [(a if a == "person" else "named", na, b if b == "person" else "named", nb, ans) for a, na, b, nb, ans in rows]
    Xm, ym, _q, _k = design(merged, merged_sp)
    ll_merged = loglik(Xm, ym, fit(Xm, ym))
    df = X.shape[1] - Xm.shape[1]
    stat = 2 * (ll_full - ll_merged)
    out[m] = {"lr_stat": stat, "df": df, "log10_p": log10_chi2_sf(stat, df)}
    print(f"{MODELS[m][0]:22s} LR {stat:9.1f}  df {df}  log10 p {out[m]['log10_p']:.1f}", flush=True)
(RESULTS / "groups_test.json").write_text(json.dumps(out, indent=1))
