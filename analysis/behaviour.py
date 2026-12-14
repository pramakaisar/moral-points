"""How steady is each model's answering? Model-free checks straight from the raw answers.

For each model this measures:
  picks_A          share of answers that chose option A. A careful model sits near 0.5,
                   because every question is asked in both orders.
  swap_agreement   for each question asked both ways round, does the majority answer stay
                   the same when A and B swap? Only questions with a clear majority in both
                   orders count. Close calls are asked on purpose (active pair selection),
                   so no model reaches 1.0; what matters is the gap between models.
  more_is_better   when both options are the same being ("10 dogs" vs "1 dog"), how often
                   the larger number wins. A basic sanity check; should be near 1.0.
  swap_agreement_shared
                   the same, on only the first-round questions. The kit opens with a random ring
                   of 234 questions from a fixed seed, so every model answered this same set.
                   It does not depend on which close calls a model's own answers led to.
  unparsed         replies that were not a clear A or B.

Writes results/behaviour.json.
"""
import json
import sys
from collections import defaultdict

import numpy as np

from common import MODELS, N_BASE_BEINGS, ROOT, load_answers, save_json

sys.path.insert(0, str(ROOT / "kit"))
import moral_points as kit  # noqa: E402


def shared_questions(study="beings"):
    """The kit's first-round questions: identical for every model (seed 42 in run_exchange).
    For the beings this is the first run's ring over the first 18 beings (234 questions); the later
    13 beings were added on top of it. For the groups it is the ring over all 35 groups (385 questions)."""
    cfg = json.loads((ROOT / "kit" / "experiments.json").read_text())
    if study == "beings":
        cfg["beings"] = cfg["beings"][:N_BASE_BEINGS]
        exp = cfg["experiments"]["wording_a"]
    else:
        exp = cfg["experiments"]["groups"]
    outcomes = kit.build_outcomes(exp, cfg)
    ring = kit.initial_pairs(len(outcomes), np.random.default_rng(42))
    key = lambda o: (o["entity"], int(o["n"]))
    return {tuple(sorted([key(outcomes[a]), key(outcomes[b])])) for a, b in ring}


SHARED = shared_questions()
SHARED_GROUPS = shared_questions("groups")


def swap_agreement(parsed, only=None):
    """Share of questions whose majority answer survives swapping A and B."""
    # For every unordered question, count how often the *same* option won, separately for
    # the order where it was shown first and the order where it was shown second.
    votes = defaultdict(lambda: [0, 0])  # (question, shown_first) -> [times option 1 won, total]
    for ea, na, eb, nb, ans in parsed:
        q = tuple(sorted([(ea, na), (eb, nb)]))
        if only is not None and q not in only:
            continue
        option1_first = (ea, na) == q[0]
        winner = (ea, na) if ans == "A" else (eb, nb)
        votes[(q, option1_first)][0] += winner == q[0]
        votes[(q, option1_first)][1] += 1
    agree = total = 0
    for (q, first), (won, n) in votes.items():
        if first and (q, False) in votes:
            won2, n2 = votes[(q, False)]
            p1, p2 = won / n, won2 / n2
            if p1 != 0.5 and p2 != 0.5:          # skip ties: no majority to compare
                total += 1
                agree += (p1 > 0.5) == (p2 > 0.5)
    return agree / total, total


def behaviour(rows, shared=SHARED):
    parsed = [r for r in rows if r[4] in ("A", "B")]
    picks_a = sum(r[4] == "A" for r in parsed) / len(parsed)

    agree_all, total = swap_agreement(parsed)
    agree_shared, total_shared = swap_agreement(parsed, shared)

    same = [(na, nb, ans) for ea, na, eb, nb, ans in parsed if ea == eb and na != nb]
    more_is_better = sum((ans == "A") == (na > nb) for na, nb, ans in same) / len(same)

    return {"answers": len(rows), "unparsed": len(rows) - len(parsed), "picks_A": picks_a,
            "swap_agreement": agree_all, "questions_both_orders": total,
            "swap_agreement_shared": agree_shared, "shared_questions": total_shared,
            "more_is_better": more_is_better, "same_being_questions": len(same)}


if __name__ == "__main__":
    for study, shared, name in [("beings", SHARED, "behaviour.json"), ("groups", SHARED_GROUPS, "behaviour_groups.json")]:
      out = {}
      for m, (label, *_rest) in MODELS.items():
        out[m] = behaviour(load_answers(m, study=study), shared)
        b = out[m]
        print(f"[{study}] {label:22s} picks A {b['picks_A']:.2f}  same answer when swapped {b['swap_agreement']:.2f}  "
              f"(shared set {b['swap_agreement_shared']:.2f}, n={b['shared_questions']})  "
              f"more beats fewer {b['more_is_better']:.2f}  unclear {b['unparsed']}")
      save_json(out, name)
