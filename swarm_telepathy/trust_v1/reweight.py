"""Direct standardization of the archived, matched combined-noise mission traces."""

import gzip
import json
from collections import defaultdict
from itertools import product
from pathlib import Path
from statistics import mean

from swarm_telepathy.unaided_registration import checked, encoded, write_once

ROOT = Path(__file__).resolve().parents[2]
RESULT = ROOT / "swarm_telepathy/results/trust-v1"
PRIOR = RESULT.parent / "interaction-v3"
ARMS = ("dock_timestamp", "always_departure")
METRICS = ("delivered", "tick", "wire_bytes")


def archive(name):
    manifest = dict(line.split("  ", 1)[::-1] for line in (PRIOR / "MANIFEST.sha256").read_text().splitlines())
    return map(json.loads, gzip.decompress(checked(PRIOR / name, manifest[name])).splitlines())


def run():
    initial = {r["case"]: r["first"] != r["target"] for r in archive("stage2-adapted.jsonl.gz")}
    groups = defaultdict(list)
    for r in archive("stage2-paired-traces.jsonl.gz"):
        if r["noise"] == "combined" and r["arm"] in ARMS:
            wrong = initial[r["case"]] if r["kind"] == "ordinary" else None
            groups[r["arm"], r["kind"], wrong].append(r)
    for k in ("ordinary", "stale", "conflict"):
        for wrong in (False, True) if k == "ordinary" else (None,):
            a, b = [groups[arm, k, wrong] for arm in ARMS]
            assert {r["case"] for r in a} == {r["case"] for r in b}
    rates = (0, 0.01, 0.05, 0.10)
    table = []
    for stale, conflict in product(rates, repeat=2):
        ordinary = 1 - stale - conflict
        weights = {
            "ordinary_correct": ordinary * 191 / 192,
            "ordinary_wrong": ordinary / 192,
            "stale": stale,
            "conflict": conflict,
        }
        for arm in ARMS:
            samples = [
                groups[arm, "ordinary", False],
                groups[arm, "ordinary", True],
                groups[arm, "stale", None],
                groups[arm, "conflict", None],
            ]
            assert [len(v) for v in samples] == [381, 3, 192, 192]
            values = {
                m: 1000
                * sum(w * mean(r[m] for r in sample) for w, sample in zip(weights.values(), samples, strict=True))
                for m in METRICS
            }
            table.append({"stale": stale, "conflict": conflict, "ordinary": ordinary, "arm": arm, "per_1000": values})
    write_once(
        RESULT / "stage0-reweight.json",
        encoded(
            {
                "paired_layouts": 768,
                "ordinary_wrong_rows": 3,
                "ordinary_target_error_rate": 1 / 192,
                "stratum_sizes": [381, 3, 192, 192],
                "trace_noise": "combined",
                "mixtures": table,
            }
        ),
    )
    for r in table:
        if r["stale"] == r["conflict"]:
            print(r["stale"], r["arm"], {k: round(v, 1) for k, v in r["per_1000"].items()})  # noqa: T201


if __name__ == "__main__":
    run()
