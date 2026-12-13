"""Run sim_one.py for every generator and 20 seeds in parallel, then summarise.

Writes results/sim_validation.json: per generator, the median and spread of each estimator's
typical error, how often each puts beings on the right side of one human, and how many beings
that are truly worth less than a human each method wrongly puts above one.
"""
import json
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np

from common import save_json

HERE = Path(__file__).resolve().parent
GENERATORS = ["equal_slopes", "mixed_slopes", "sloppy", "leaning"]
SEEDS = range(1, 21)
tmp = Path(tempfile.mkdtemp(prefix="moral-points-simval-"))


def run(job):
    gen, seed = job
    out = tmp / f"{gen}_{seed}.json"
    subprocess.run([sys.executable, str(HERE / "sim_one.py"), gen, str(seed), str(out)], cwd=HERE,
                   check=True, stdout=subprocess.DEVNULL)
    return json.loads(out.read_text())


jobs = [(g, s) for g in GENERATORS for s in SEEDS]
with ThreadPoolExecutor(max_workers=12) as ex:
    runs = list(ex.map(run, jobs))

summary = {}
for g in GENERATORS:
    rs = [r for r in runs if r["generator"] == g]
    row = {}
    for m in ["direct", "two_step"]:
        err = 10 ** np.array([r[f"{m}_median_log10_err"] for r in rs])
        row[m] = {"typical_error_factor_median": float(np.median(err)),
                  "typical_error_factor_p10_p90": [float(np.percentile(err, 10)), float(np.percentile(err, 90))],
                  "signed_shift_factor_median": float(10 ** np.median([r[f"{m}_median_signed"] for r in rs])),
                  "right_side_of_human_share": float(np.mean([r[f"{m}_above_correct"] / r["n_beings"] for r in rs])),
                  "false_above_per_run": float(np.mean([r[f"{m}_false_above"] for r in rs]))}
    row["runs"] = len(rs)
    row["picks_A"] = float(np.mean([r["picks_A"] for r in rs]))
    # a "method" that puts every being below one human, for comparison
    row["all_below_share"] = float(np.mean([r["truly_below"] / r["n_beings"] for r in rs]))
    summary[g] = row
    print(g)
    for m in ["direct", "two_step"]:
        v = row[m]
        print(f"  {m:9s} typical error x{v['typical_error_factor_median']:.2f} "
              f"(10-90%: x{v['typical_error_factor_p10_p90'][0]:.2f} to x{v['typical_error_factor_p10_p90'][1]:.2f})  "
              f"shift x{v['signed_shift_factor_median']:.2f}  right side {100 * v['right_side_of_human_share']:.0f}%  "
              f"false 'above human' {v['false_above_per_run']:.1f}")
save_json({"summary": summary, "runs": runs}, "sim_validation.json")
