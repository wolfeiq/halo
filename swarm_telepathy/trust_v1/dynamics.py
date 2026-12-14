"""Descriptive test learning curves for validation-locked configurations."""

import json

import numpy as np

from .common import CLUSTERS, OUT, P, lines, readrows
from .features import Dataset, phrases, probs
from .fit import paths
from .world import datapath


def run():
    lock = json.loads((OUT / "validation-lock.json").read_bytes())
    host = phrases()
    ds = {c: Dataset(list(readrows(datapath(c, "test"))), "mixed", host, True) for c in CLUSTERS}
    rows = []
    for arm in lock["arms"]:
        for seed in P["seeds"]["classifiers"]:
            folder, private = paths(arm["family"], seed, arm["tag"])
            rec = json.loads((folder / "receipt.json").read_bytes())
            with np.load(folder / "shared.npz") as f:
                shared = f["weights"]
            hist = {}
            if arm["conf"][0] == "local" or arm["conf"][1]:
                for c in CLUSTERS:
                    with np.load(private[c]) as f:
                        hist[c] = f["weights"]
            values = []
            for j, point in enumerate(rec["curve"]):
                counts = {}
                for c, d in ds.items():
                    w = hist[c][j] if arm["conf"][0] == "local" else shared[j]
                    b = hist[c][j] if arm["conf"][1] else 0
                    ok = probs(d.x, w, b).argmax(1) == d.truth
                    counts[c] = [int(ok[d.strata == g].sum()) for g in ("seen", "other", "unseen")]
                values.append({**{k: point[k] for k in ("version", "time", "steps", "bytes")}, "test": counts})
            rows.append({"family": arm["family"], "tag": arm["tag"], "seed": seed, "curve": values})
    lines(OUT / "test-trajectories.jsonl.gz", rows)


if __name__ == "__main__":
    run()
