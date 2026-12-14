"""Evaluate private heads on reproducible public scenarios without transferring a head or client rows."""

from functools import lru_cache

import numpy as np

from swarm_telepathy.delivery_env import COMPASS, STATIONS

from .common import OUT, key, readrows, rng
from .features import Dataset, phrases, probs
from .world import evidence


@lru_cache(maxsize=4)
def public_panel(target):
    manifest = [
        r for r in readrows(OUT / "footprint-commitments.jsonl.gz") if r["owner"] == target and r["split"] == "test"
    ]
    rows = []
    for group, n in (("seen", 88), ("other", 88), ("unseen", 80)):
        cohort = [r for r in manifest if r["stratum"] == group]
        dirs = (list(range(4)) * ((n + 3) // 4))[:n]
        rng("trust-v1/truth", target, "test", group).shuffle(dirs)
        for r, y in zip(cohort, dirs, strict=True):
            # Cross-deployment tests directions. Chart names and dynamics are immaterial
            # to these classifier probabilities; the actual grid uses the original chart.
            cfg = {
                "target_direction": y,
                "bays": {d: {"bay": s} for d, s in zip(COMPASS, STATIONS, strict=True)},
                "explorer_heading": 0,
                "deadline_step": 0,
                "changed": False,
            }
            rows.append(
                evidence(
                    {
                        "case_id": r["case"],
                        "settings": cfg,
                        "cluster": target,
                        "stratum": group,
                        "cell": r["cell"],
                        "slot": r["slot"],
                    }
                )
            )
    rank = sorted(
        (key("trust-v1/style", target, "test", r["case"], j), i, j) for i, r in enumerate(rows) for j in range(3)
    )
    count = round(0.1 * len(rank))
    modes = [s for s in ("train", "held", "hosted") for _ in range(count)]
    for k, (_, i, j) in enumerate(rank):
        rows[i].setdefault("style", ["structured"] * 3)[j] = modes[k] if k < len(modes) else "structured"
    return Dataset(rows, "mixed", phrases(), local_fallback=True)


def score_at_owner(arm, seed, owner, target, loader):
    d = public_panel(target)
    w, b = loader(arm, seed, owner)
    good = probs(d.x, w, b).argmax(1) == d.truth
    return {
        g: [int((good & keep).sum()), int(keep.sum())]
        for g, keep in [("all", np.ones(len(good), bool)), *((g, d.strata == g) for g in ("seen", "other", "unseen"))]
    }
