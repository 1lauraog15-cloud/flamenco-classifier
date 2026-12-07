"""Draw the recordings for the self-consistency pass (protocol §6 and §9).

One recording per palo, drawn at random among the five annotated, and one
more drawn at random among the remaining fifteen. The seed is fixed so that
the draw can be checked; it writes second_pass.csv.

    python annotations/draw_second_pass.py
"""

import csv

import numpy as np

from clean_annotations import ANN_DIR

SEED = 20261207
NOT_BEFORE = "2026-12-21"
SAMPLE = {  # protocol §1, without 027 (§9.8)
    "soleares": ["021", "022", "026", "028", "029"],
    "seguiriyas": ["031", "032", "036", "038", "039"],
    "alegrias": ["041", "042", "046", "048", "049"],
    "bulerias": ["051", "052", "056", "058", "059"],
}


def draw(seed=SEED):
    rng = np.random.default_rng(seed)
    chosen = [str(rng.choice(SAMPLE[palo])) for palo in sorted(SAMPLE)]
    rest = sorted(t for ids in SAMPLE.values() for t in ids if t not in chosen)
    chosen.append(str(rng.choice(rest)))
    return sorted(chosen)


if __name__ == "__main__":
    with open(ANN_DIR / "second_pass.csv", "w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["track_id", "not_before", "seed"])
        for t in draw():
            w.writerow([t, NOT_BEFORE, SEED])
