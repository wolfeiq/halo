"""Audit delivery trajectories against the reference policy on the same roster and clock."""

from collections import Counter
from math import comb

from .delivery_env import DeliveryEnv


def build_expert_panel(cases, buffer):
    """Replay the expert once per geometry and record its successful delivery and available slack."""
    panel = {}
    for case in cases:
        key = case["case_id"]
        if key in panel:
            raise ValueError(f"Duplicate expert case {key}")
        env = DeliveryEnv(case["map_row"], case["settings"], deadline_buffer_ticks=buffer)
        while not env.done:
            env.step(env.reference_action())
        if not env.success:
            raise ValueError(f"Expert missed delivery on {key}")
        panel[key] = {
            "geometry_sha256": case["geometry_sha256"],
            "closed": case["settings"]["changed"],
            "expert_moves": env.moves,
            "expert_delivery_tick": env.tick,
            "deadline_tick": env.deadline,
            "slack_ticks": env.deadline - env.tick,
        }
    return panel


def summarize_paths(report, panel):
    """Count shortest deliveries and gate strata after matching every case, geometry and deadline."""
    episodes = report["episodes"]
    if len(episodes) != len(panel) or {e["case_id"] for e in episodes} != panel.keys():
        raise ValueError("Mission and expert case coverage differ")
    totals = Counter()
    for ep in episodes:
        e = panel[ep["case_id"]]
        if e["geometry_sha256"] != ep["geometry_sha256"] or e["deadline_tick"] != ep["deadline_tick"]:
            raise ValueError(f"Mission geometry or clock differs from expert for {ep['case_id']}")
        gate = "closed" if e["closed"] else "open"
        totals[f"{gate}_cases"] += 1
        totals[f"{gate}_delivered"] += ep["delivered"]
        if ep["delivered"] and ep["carrier_attempts"] < e["expert_moves"]:
            raise ValueError(f"Delivery faster than the shortest path on {ep['case_id']}")
        totals["shortest_deliveries"] += ep["delivered"] and ep["carrier_attempts"] == e["expert_moves"]
        totals["delivered"] += ep["delivered"]
    return dict(totals)


def paired_delivery_counts(reference, candidate, panel, *, closed=None):
    """Compute an exact two-sided McNemar test, optionally restricted to one gate state."""
    a = {e["case_id"]: e for e in reference["episodes"]}
    b = {e["case_id"]: e for e in candidate["episodes"]}
    for indexed, original in ((a, reference), (b, candidate)):
        if len(indexed) != len(original["episodes"]) or indexed.keys() != panel.keys():
            raise ValueError("Paired trajectories do not cover the same roster")
    gain = loss = 0
    for key, e in panel.items():
        if any(row[key]["geometry_sha256"] != e["geometry_sha256"] for row in (a, b)):
            raise ValueError(f"Paired geometry mismatch on {key}")
        if closed is not None and e["closed"] != closed:
            continue
        gain += b[key]["delivered"] and not a[key]["delivered"]
        loss += a[key]["delivered"] and not b[key]["delivered"]
    n = gain + loss
    probability = min(1.0, 2 * sum(comb(n, k) for k in range(min(gain, loss) + 1)) / 2**n)
    return {"gained": gain, "lost": loss, "p_exact": probability}
