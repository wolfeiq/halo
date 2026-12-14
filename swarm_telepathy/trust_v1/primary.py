"""Score once the registered primary test renderings have final acceptance decisions."""

import json

from .common import CLUSTERS, LOCAL, OUT, P, key, readrows, write
from .features import Dataset, probs
from .scoring import params
from .world import datapath


def run():
    logs = [json.loads(path.read_bytes()) for path in sorted((LOCAL / "hosted").glob("*.json"))]
    if not logs:
        logs = list(readrows(OUT / "hosted-calls.jsonl.gz"))
    accepted = {i: s for row in logs for i, s in row["accepted"].items()}
    exhausted = {i for row in logs if row["attempt"] == 2 for i in row["batch"] if i not in row["accepted"]}
    stopped = any(r["http"] in (401, 402, 403) for r in logs)
    lock = json.loads((OUT / "validation-lock.json").read_bytes())
    selected = lock["selected"]
    arms = [
        r
        for r in lock["arms"]
        if r["family"] == selected["family"] and r["method"] in ("pooled", "local", selected["method"])
    ]
    scores = []
    ids = set()
    incomplete = []
    for c in CLUSTERS:
        rec = list(readrows(datapath(c, "test")))
        needed = {
            key("heldout-fact", p)
            for r in rec
            for p, st in zip(r["packets"], r["style"], strict=True)
            if st == "hosted"
        }
        assert not (needed - accepted.keys() - exhausted) or stopped
        ids |= needed
        d = Dataset(rec, "mixed", accepted, True)
        cc = Dataset(rec, "mixed", accepted, False)
        other = d.strata == "other"
        incomplete.extend(r["case"] for r, mask in zip(rec, other & ~cc.available, strict=True) if mask)
        for arm in arms:
            for seed in P["seeds"]["classifiers"]:
                q = probs(d.x, *params(arm, seed, c))
                correct = q.argmax(1) == d.truth
                complete = other & cc.available
                scores.append(
                    {
                        "cluster": c,
                        "seed": seed,
                        "arm": arm["method"],
                        "cases": int(other.sum()),
                        "correct": int(correct[other].sum()),
                        "complete": int(complete.sum()),
                        "complete_correct": int(correct[complete].sum()),
                    }
                )
    means = {a["method"]: sum(r["correct"] for r in scores if r["arm"] == a["method"]) / (352 * 5) for a in arms}
    gain = means[selected["method"]] - means["local"]
    gap = means["pooled"] - means[selected["method"]]
    write(
        OUT / "primary-test.json",
        {
            "selected": selected,
            "arms": means,
            "local_gain": gain,
            "pooled_minus_candidate": gap,
            "passed": (gain >= 0.10 - 1e-12 and gap <= 0.05 + 1e-12),
            "scores": scores,
            "required_test_fact_hashes": len(ids),
            "accepted_test_fact_hashes": len(ids & accepted.keys()),
            "final_missing_test_fact_hashes": sorted(ids - accepted.keys()),
            "incomplete_other_layouts": sorted(incomplete),
        },
    )


if __name__ == "__main__":
    run()
