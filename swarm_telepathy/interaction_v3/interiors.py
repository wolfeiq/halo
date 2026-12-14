"""Audit novelty of the unaugmented interior as a sensitivity check on the full-map hash."""

from collections import Counter

from swarm_telepathy.delivery_data import _closed_grid, grid_footprint
from swarm_telepathy.delivery_env import distances_to
from swarm_telepathy.recovery_pair.survey import sources

from .common import rows, save


def audit():
    names = ("stage1", "calibration", "stage2", "stage3_train", "stage3_test", "gazebo", "isaac")
    interiors = Counter()
    counts = {}
    for split in names:
        stats = Counter()
        for c in rows(split + "-roster.jsonl.gz"):
            m = c["map_row"]
            grid = m["prior"]
            (opening,) = [
                (i, j) for i in range(9) for j in range(9) if (i in (0, 8) or j in (0, 8)) and grid[i][j] == "."
            ]
            r, col = opening
            interior = grid.copy()
            interior[r] = interior[r][:col] + "#" + interior[r][col + 1 :]
            for closed in (False, True):
                bare = _closed_grid(interior, m["update"]) if closed else interior
                augmented = _closed_grid(grid, m["update"]) if closed else grid
                interiors[grid_footprint(bare)] += 1
                if closed == c["settings"]["changed"]:
                    stats["cases"] += 1
                    stats["opening_reachable_from_carrier"] += int(opening in distances_to(augmented, m["start"]))
        counts[split] = dict(stats)
    matched = set()
    for _, cases in sources():
        for case in cases:
            m = case["map_row"]
            for grid in (m["prior"], _closed_grid(m["prior"], m["update"])):
                h = grid_footprint(grid)
                if h in interiors:
                    matched.add(h)
    save(
        "interior-audit.json",
        {
            "panels": counts,
            "unaugmented_variants": sum(interiors.values()),
            "distinct_unaugmented": len(interiors),
            "open_historical_matches": sorted(matched),
            "protected_scope": "Sealed novelty uses the full registered footprint and the width proof. Interior-only comparison uses the open historical cohort.",
        },
    )
    print("Interior audit", counts, len(matched), flush=True)  # noqa: T201


if __name__ == "__main__":
    audit()
