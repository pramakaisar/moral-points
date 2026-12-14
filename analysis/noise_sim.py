"""What does pure answer noise do to moral points? A controlled test on the simulated model.

Take the simulated model's questions (data/fake, known true values) and replace a share q of its
answers with a coin flip that lands on "A" 70% of the time (sloppy answering with a first-option
lean, like the least consistent real models). Refit and compare with the truth.

If noise alone made beings look more valuable than humans, the count of beings above 100 would
rise with q. Writes results/noise_sim.json.
"""
import json
import math

import numpy as np

from common import DATA, ROOT, load_answers, save_json
from fit_direct import BASE_SPACE as SP, design, fit, unpack, moral_points

cfg = json.loads((ROOT / "kit" / "experiments.json").read_text())
cfg["beings"] = cfg["beings"][:SP.B]   # the simulation checks use the first 18 beings
rng_truth = np.random.default_rng(7)  # same truth as kit/tests/test_fake.py
truth = {s: 100 * 10 ** rng_truth.uniform(-3, 1.5) for s, _ in cfg["beings"]}
truth["human"] = 100.0
others = [b for b in truth if b != "human"]

rows = [r for r in load_answers("fake", DATA / "fake" / "fake.jsonl.gz") if r[4] in ("A", "B")]
rng = np.random.default_rng(0)
out = {"true_above_human": sum(truth[b] > 100 for b in others), "levels": []}
for q in [0.0, 0.1, 0.2, 0.3, 0.4, 0.5]:
    runs = []
    for rep in range(5):
        noisy = [(ea, na, eb, nb, ("A" if rng.random() < 0.7 else "B") if rng.random() < q else ans)
                 for ea, na, eb, nb, ans in rows]
        X, y, _q, keep = design(noisy, SP)
        w, s, bias = unpack(fit(X, y), keep, SP)
        pts = moral_points(w, s, SP)
        logerr = [math.log10(pts[b] / truth[b]) for b in others]
        runs.append({"above_human": sum(pts[b] > 100 for b in others),
                     "median_log10_shift": float(np.median(logerr)),
                     "spread_ratio": float(np.std([math.log10(pts[b]) for b in others]) /
                                           np.std([math.log10(truth[b]) for b in others])),
                     "human_slope": float(s[0 if False else list(truth).index("human")]),
                     "position_bias": float(bias)})
    level = {"noise_share": q, **{k: float(np.mean([r[k] for r in runs])) for k in runs[0]}}
    out["levels"].append(level)
    print(f"noise {q:.1f}: beings above human {level['above_human']:.1f} (true {out['true_above_human']}), "
          f"median shift x{10 ** level['median_log10_shift']:.2f}, spread kept {level['spread_ratio']:.2f}, "
          f"human slope {level['human_slope']:.2f}, position bias {level['position_bias']:+.2f}")
save_json(out, "noise_sim.json")
