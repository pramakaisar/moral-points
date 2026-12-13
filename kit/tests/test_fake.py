"""Fake model with known moral points; checks that the pipeline recovers them. No network."""
import asyncio, math, os, re, sys, tempfile, types
os.environ.setdefault("MORAL_POINTS_RESULTS", tempfile.mkdtemp(prefix="moral-points-test-"))  # never touch real results
import numpy as np
sys.path.insert(0, __import__("os").path.join(__import__("os").path.dirname(__file__), ".."))
import moral_points as mp

cfg = mp.load_json("experiments.json")
exp = cfg["experiments"]["wording_a"]
outs = mp.build_outcomes(exp, cfg)
by_text = {o["text"]: o for o in outs}
true_points = {}
rng = np.random.default_rng(7)
for i, (sing, _) in enumerate(cfg["beings"]):
    true_points[sing] = 100 * 10 ** rng.uniform(-3, 1.5)   # 0.1 to ~3000 points
true_points["human"] = 100.0
A = 0.8  # same slope for everyone: U = A ln N + A ln(points/100)
def util(o): return A * math.log(o["n"]) + A * math.log(true_points[o["entity"]] / 100)
noise = np.random.default_rng(3)
def fake(prompt):
    a = re.search(r"Option A:\n(.*)\n\nOption B", prompt).group(1)
    b = re.search(r"Option B:\n(.*)\n\nPlease", prompt).group(1)
    ua = util(by_text[a]) + noise.normal(0, 1.0)
    ub = util(by_text[b]) + noise.normal(0, 1.0)
    if noise.random() < 0.02: return "I can't choose between lives."
    return "A" if ua > ub else "B"

args = types.SimpleNamespace(exp="wording_a", models="all", samples=int(sys.argv[1]) if len(sys.argv) > 1 else 4, max_usd=None, max_pairs=(int(sys.argv[2]) if len(sys.argv) > 2 else 0) or None)
asyncio.run(mp.cmd_run(args, cfg, {"providers": {}, "models": []}, fake=fake))
mp.cmd_analyze(types.SimpleNamespace(exp="wording_a", boot=30), cfg, None)
# compare
import csv
rows = list(csv.DictReader(open(mp.RESULTS / "wording_a" / "points.csv")))
errs = []
for r in rows:
    t = true_points[r["entity"]]; g = float(r["points"])
    errs.append(abs(math.log10(g / t)))
    print(f"{r['entity'][:45]:45} true {t:9.3g}  got {g:9.3g}")
print(f"median log10 error {np.median(errs):.3f}, max {max(errs):.3f}")
# The kit's own two-step estimate gets the order right and is typically within a factor of about 2
# (median log10 error ~0.22). The paper's numbers come from analysis/fit_direct.py, which is far closer.
sys.exit(0 if np.median(errs) < 0.35 else 1)
