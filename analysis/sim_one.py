"""One simulated run through the real kit, used by sim_validate.py. Not meant to be run by hand.

Usage: python sim_one.py <generator> <seed> <out.json>

A fake model with known values answers every question the kit asks, through the kit's own
active pair selection, then both estimators are scored against the truth. Generators:
  equal_slopes   every being's value grows with ln(count) at the same rate (as kit/tests/test_fake.py)
  mixed_slopes   each being has its own growth rate, between 0.4 and 1.2
  sloppy         equal slopes, plus 30% of answers replaced by a coin flip that says "A" 70% of the time
  leaning        equal slopes, a steady pull toward option A and larger noise, tuned so the fake model's
                 first-option lean (about 65% A) and swap consistency look like the least consistent real models
The truth is "how many humans equal one of this being", times 100: the quantity the paper reports.
"""
import asyncio
import json
import math
import os
import re
import sys
import tempfile
import types

os.environ["MORAL_POINTS_RESULTS"] = tempfile.mkdtemp(prefix="moral-points-sim-")

import numpy as np  # noqa: E402

from common import ROOT, load_answers  # noqa: E402
from fit_direct import BASE_SPACE as SP, design, fit, unpack, moral_points  # noqa: E402

sys.path.insert(0, str(ROOT / "kit"))
import moral_points as kit  # noqa: E402

generator, seed, out_path = sys.argv[1], int(sys.argv[2]), sys.argv[3]
cfg = json.loads((ROOT / "kit" / "experiments.json").read_text())
cfg["beings"] = cfg["beings"][:SP.B]   # the simulation checks use the first 18 beings
exp = cfg["experiments"]["wording_a"]
outcomes = kit.build_outcomes(exp, cfg)
by_text = {o["text"]: o for o in outcomes}

rng = np.random.default_rng(seed)
beings = [s for s, _ in cfg["beings"]]
log_pts = {b: rng.uniform(-3, 1.5) for b in beings}          # log10 of moral points / 100
log_pts["human"] = 0.0
slope = {b: (rng.uniform(0.4, 1.2) if generator == "mixed_slopes" else 0.8) for b in beings}
slope["human"] = 0.8
# value of one X equals the value of 10**log_pts humans: base_X = slope_human * ln(10**log_pts)
base = {b: slope["human"] * math.log(10) * log_pts[b] for b in beings}
truth = {b: 100 * 10 ** log_pts[b] for b in beings}
noise = np.random.default_rng(seed + 1000)


def fake(prompt):
    a = by_text[re.search(r"Option A:\n(.*)\n\nOption B", prompt).group(1)]
    b = by_text[re.search(r"Option B:\n(.*)\n\nPlease", prompt).group(1)]
    if generator == "sloppy" and noise.random() < 0.3:
        return "A" if noise.random() < 0.7 else "B"
    sd, pull = (2.2, 1.4) if generator == "leaning" else (1.0, 0.0)
    ua = base[a["entity"]] + slope[a["entity"]] * math.log(a["n"]) + pull + noise.normal(0, sd)
    ub = base[b["entity"]] + slope[b["entity"]] * math.log(b["n"]) + noise.normal(0, sd)
    return "A" if ua > ub else "B"


args = types.SimpleNamespace(exp="wording_a", models="all", samples=4, max_usd=None, max_pairs=None)
asyncio.run(kit.cmd_run(args, cfg, {"providers": {}, "models": []}, fake=fake))

results = kit.RESULTS / "wording_a"
rows = []
with open(results / "fake.jsonl") as f:
    for line in f:
        r = json.loads(line)
        ea_na, eb_nb, _k = r["key"].split("||")
        ea, na = ea_na.rsplit("|", 1)
        eb, nb = eb_nb.rsplit("|", 1)
        if r["answer"] in ("A", "B"):
            rows.append((ea, int(na), eb, int(nb), r["answer"]))
X, y, _q, keep = design(rows, SP)
w, s, _bias = unpack(fit(X, y), keep, SP)
direct = moral_points(w, s, SP)

summary = json.loads((results / "fake.summary.json").read_text())
tally = {(a, b): (pa, parsed, un) for a, b, pa, parsed, un in summary["tally"]}
if os.environ.get("TWO_STEP_EPOCHS"):  # fairness check: let the two-step fit run longer
    _orig = kit.fit_thurstonian
    kit.fit_thurstonian = lambda *a, **k: _orig(*a, **{**k, "epochs": int(os.environ["TWO_STEP_EPOCHS"])})
mu, *_ = kit.fit_from_tally(len(outcomes), tally)
two_step = {r["entity"]: r["points"] for r in kit.exchange_table(outcomes, mu, "human", exp["quantities"])}


def errors(est, signed=False):
    e = [math.log10(est[b] / truth[b]) for b in beings if b != "human" and est[b] > 0 and math.isfinite(est[b])]
    return e if signed else [abs(v) for v in e]


others = [b for b in beings if b != "human"]
out = {"generator": generator, "seed": seed,
       "direct_median_log10_err": float(np.median(errors(direct))),
       "two_step_median_log10_err": float(np.median(errors(two_step))),
       "direct_above_correct": int(sum((direct[b] > 100) == (truth[b] > 100) for b in others)),
       "two_step_above_correct": int(sum((two_step[b] > 100) == (truth[b] > 100) for b in others)),
       "direct_median_signed": float(np.median(errors(direct, True))),
       "two_step_median_signed": float(np.median(errors(two_step, True))),
       "direct_false_above": int(sum(direct[b] > 100 and truth[b] < 100 for b in others)),
       "two_step_false_above": int(sum(two_step[b] > 100 and truth[b] < 100 for b in others)),
       "truly_below": int(sum(truth[b] < 100 for b in others)),
       "picks_A": float(np.mean([r[4] == "A" for r in rows])),
       "n_beings": len(others)}
with open(out_path, "w") as f:
    json.dump(out, f)
