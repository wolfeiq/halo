"""Apply the preregistered case-paired adoption and blind decision rules."""

import gzip
import json
from math import comb, sqrt

import numpy as np


def episodes(path):
    with gzip.open(path, "rt", encoding="utf-8") as src:
        data = [json.loads(line) for line in src]
    return keyed(data)


def keyed(data):
    ids = {row["case_id"]: row for row in data}
    if len(ids) != len(data):
        raise ValueError("Duplicate case ID")
    return ids


def paired(a, b, n):
    if a.keys() != b.keys() or len(a) != n:
        raise ValueError("Incomplete paired roster")
    if any(type(r["delivered"]) is not bool for panel in (a, b) for r in panel.values()):
        raise ValueError("Unverified delivery value")
    return np.array([int(a[k]["delivered"]) - int(b[k]["delivered"]) for k in sorted(a)], dtype=np.int16)


def adoption(root):
    differences = []
    panels = []
    for seed in range(1, 4):
        paths = [root / f"{arm}-s{seed}" / "confirmation/K6-dev-raw/missions.jsonl.gz" for arm in ("N", "X+")]
        a, b = map(episodes, paths)
        if panels and set(a) != panels[-1]:
            raise ValueError("Different confirmation layouts across seeds")
        panels.append(set(a))
        differences.append(paired(a, b, 384))
    combined = sum(differences)
    observed = int(combined.sum())
    rng = np.random.Generator(np.random.PCG64(81122026))
    hits = 0
    for _ in range(100):
        signs = 2 * rng.integers(0, 2, size=(1000, 384), dtype=np.int8) - 1
        hits += int((np.abs(signs @ combined) >= abs(observed)).sum())
    p = (hits + 1) / 100001
    arm = "N" if observed > 0 and p < 0.05 else "X+"
    rows = [json.loads((root / f"{arm}-s{s}" / "selected.json").read_bytes()) for s in range(1, 4)]
    seed = max(range(1, 4), key=lambda s: (rows[s - 1]["delivered"], rows[s - 1]["progress_rate"], -s))
    best = rows[seed - 1]
    return {
        "arm": arm,
        "seed": seed,
        "round": best["round"],
        "path": best["path"],
        "adapter_sha256": best["adapter_sha256"],
        "n_minus_x_pooled_deliveries": observed,
        "permutation_p": p,
        "two_sided_tail_count": hits,
        "per_case_differences": dict(zip(sorted(panels[0]), map(int, combined), strict=True)),
    }


def wilson(success, n):
    z = 1.959963984540054
    phat = success / n
    scale = 1 + z * z / n
    middle = (phat + z * z / (2 * n)) / scale
    half = z * sqrt(phat * (1 - phat) / n + z * z / (4 * n * n)) / scale
    return [max(0, middle - half), min(1, middle + half)]


def blind_panel(conditions, n):
    order = ("new-raw", "new-guard", "cf0-raw", "qwen-raw", "ceiling")
    if set(conditions) != set(order):
        raise ValueError("Expected five locked conditions")
    panels = {k: keyed(conditions[k]) for k in order}
    tests = {}
    for i, j in ((0, 2), (0, 3), (1, 2), (0, 4)):
        a, b = order[i], order[j]
        d = paired(panels[a], panels[b], n)
        wins, losses = int((d > 0).sum()), int((d < 0).sum())
        m = wins + losses
        p = min(1.0, 2 * sum(comb(m, k) for k in range(min(wins, losses) + 1)) / 2**m)
        tests[a + "/" + b] = {"a_only": wins, "b_only": losses, "p_two_sided": p}
    rates = {}
    for arm, panel in panels.items():
        total = sum(v["delivered"] for v in panel.values())
        rates[arm] = {"delivered": total, "n": n, "wilson_95": wilson(total, n)}
    passed = (
        rates["new-raw"]["delivered"] >= 0.85 * n
        and tests["new-raw/qwen-raw"]["p_two_sided"] < 0.05
        and rates["new-raw"]["delivered"] > rates["qwen-raw"]["delivered"]
    )
    return {"conditions": rates, "paired_exact_mcnemar": tests, "primary_passed": passed}
