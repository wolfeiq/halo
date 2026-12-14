"""Independently reproduce and compare grid movement through the first different radio action."""

import itertools
import json

from .common import RESULT, key, rows, save, save_rows
from .policies import BASE, load_missions


def audit():
    missions = {m.obs["case"]: m for m in load_missions("stage2")}
    thresholds = json.loads((RESULT / "thresholds.json").read_bytes())["selected"]
    evidence = []
    for rec in rows("stage2-paired-traces.jsonl.gz"):
        m = missions[rec["case"]]
        base_path = []
        base = m.trial(BASE, rec["noise"], trajectory=base_path)
        path = []
        obs = m.trial(rec["arm"], rec["noise"], thresholds.get(rec["arm"].split("_")[-1], 0), trajectory=path)
        assert all(rec[k] == v for k, v in obs.items()), (
            rec["case"],
            rec["arm"],
            [(k, rec[k], v) for k, v in obs.items() if rec[k] != v],
        )
        fork = min(obs["tick"], base["tick"])
        for a, b in itertools.zip_longest(obs["wire"], base["wire"]):
            if a != b:
                fork = min(p["sent_tick"] for p in (a, b) if p)
                break
        prefix = [x for x in path if x[0] <= fork]
        assert prefix == [x for x in base_path if x[0] <= fork]
        visits = [v for v in obs["visits"] if v["tick"] <= fork]
        assert visits == [v for v in base["visits"] if v["tick"] <= fork]
        evidence.append(
            {
                "case": rec["case"],
                "arm": rec["arm"],
                "noise": rec["noise"],
                "fork": fork,
                "moves": path,
                "matched_prefix_sha256": key(
                    obs["prefix"], prefix, visits, [p["wire_data"] for p in obs["wire"] if p["sent_tick"] < fork]
                ),
            }
        )
    save_rows("stage2-move-prefixes.jsonl.gz", evidence)
    save(
        "stage2-prefix-audit.json",
        {
            "verified": len(evidence),
            "scored_layouts": len(missions),
            "distinct_arms": len({r["arm"] for r in evidence}),
            "marker_settings": 4,
        },
    )
    print("Reproduced and verified", len(evidence), "paired trajectories", flush=True)  # noqa: T201


if __name__ == "__main__":
    audit()
