"""Compare prose and structured observations on exactly the same hosted-complete cases."""

import json

from .common import CLUSTERS, OUT, P, lines, readrows
from .features import Dataset, phrases, probs
from .scoring import params
from .world import datapath


def run():
    lock = json.loads((OUT / "validation-lock.json").read_bytes())
    host = phrases()
    pairs = []
    for c in CLUSTERS:
        rec = list(readrows(datapath(c, "test")))
        s = Dataset(rec, "structured")
        h = Dataset(rec, "hosted", host)
        for arm in lock["arms"]:
            for seed in P["seeds"]["classifiers"]:
                w, b = params(arm, seed, c)
                subset = h.available
                a = (probs(s.x, w, b).argmax(1) == s.truth)[subset]
                z = (probs(h.x, w, b).argmax(1) == h.truth)[subset]
                pairs.append(
                    {
                        "family": arm["family"],
                        "method": arm["method"],
                        "seed": seed,
                        "cluster": c,
                        "n": len(a),
                        "structured": int(a.sum()),
                        "hosted": int(z.sum()),
                        "broken": int((a & ~z).sum()),
                        "rescued": int((~a & z).sum()),
                    }
                )
    lines(OUT / "matched-phrasing.jsonl.gz", pairs)


if __name__ == "__main__":
    run()
