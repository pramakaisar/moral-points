"""Does the method get the right answer when we know the right answer?

kit/tests/test_fake.py builds a fake model with known moral points (random, between 0.1 and
about 3,000) that answers every question by comparing noisy utilities, and runs it through the
full kit, active pair selection included. Its answers are saved in data/fake/.

This script scores both estimators against the known truth:
  direct fit      analysis/fit_direct.py (the paper's numbers)
  kit, two-step   the kit's Thurstonian fit per outcome, then a straight line per being

Writes results/validation.json.
"""
import json
import math
import sys

import numpy as np

from common import DATA, ROOT, load_answers, save_json
from fit_direct import BASE_SPACE as SP, design, fit, unpack, moral_points

sys.path.insert(0, str(ROOT / "kit"))
import moral_points as kit  # noqa: E402

cfg = json.loads((ROOT / "kit" / "experiments.json").read_text())
cfg["beings"] = cfg["beings"][:SP.B]   # the simulation checks use the first 18 beings

# The truth, generated exactly as in kit/tests/test_fake.py.
rng = np.random.default_rng(7)
truth = {singular: 100 * 10 ** rng.uniform(-3, 1.5) for singular, _ in cfg["beings"]}
truth["human"] = 100.0

# Direct fit.
rows = [r for r in load_answers("fake", DATA / "fake" / "fake.jsonl.gz") if r[4] in ("A", "B")]
X, y, _q, keep = design(rows, SP)
w, s, _bias = unpack(fit(X, y), keep, SP)
direct = moral_points(w, s, SP)

# The kit's two-step estimate, from its own saved tallies.
exp = cfg["experiments"]["wording_a"]
outcomes = kit.build_outcomes(exp, cfg)
summary = json.loads((DATA / "fake" / "fake.summary.json").read_text())
tally = {(a, b): (pa, parsed, un) for a, b, pa, parsed, un in summary["tally"]}
mu, *_ = kit.fit_from_tally(len(outcomes), tally)
kit_points = {r["entity"]: r["points"] for r in kit.exchange_table(outcomes, mu, "human", exp["quantities"])}


def error(est):
    e = [abs(math.log10(est[b] / truth[b])) for b in truth if b != "human"]
    return {"median_factor": 10 ** float(np.median(e)), "worst_factor": 10 ** float(max(e))}


out = {"direct_fit": error(direct), "kit_two_step": error(kit_points)}
save_json(out, "validation.json")
for k, v in out.items():
    print(f"{k:14s} typical error x{v['median_factor']:.2f}   worst x{v['worst_factor']:.2f}")
