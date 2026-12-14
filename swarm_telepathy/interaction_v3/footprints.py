"""Audit open historical maps and public exclusion digests without opening a blind roster."""

from collections import Counter

from swarm_telepathy.recovery_pair.survey import sources
from swarm_telepathy.unaided_registration import variants

from .common import rows, save
from .roster import span


def run():
    manifest = list(rows("roster-manifest.jsonl.gz"))
    flat = {v for row in manifest for v in row[4]}
    oriented = {v for row in manifest for v in row[5]}
    assert len(flat) == len(oriented) == 2 * len(manifest)
    strata = Counter()
    scanned = 0
    exceptional = 0
    for name, cases in sources():
        for case in cases:
            assert case.get("split") not in {"blind", "test"}
            grid = case["map_row"]["prior"]
            n = span(grid)
            strata[n] += 1
            if n >= 8:
                pair, native = variants(case)
                assert flat.isdisjoint(pair) and oriented.isdisjoint(native), name
                exceptional += 1
            scanned += 1
    save(
        "historical-audit.json",
        {
            "open_historical_rows": scanned,
            "span_counts": dict(strata),
            "explicit_open_checks_above_sealed_span": exceptional,
            "new_cases": len(manifest),
            "distinct_transformation_invariant_hashes": len(flat),
            "distinct_native_hashes": len(oriented),
            "historical_hash_collisions": 0,
            "sealed_records_opened": 0,
        },
    )
    print("Historical footprint audit", scanned, dict(strata), flush=True)  # noqa: T201


if __name__ == "__main__":
    run()
