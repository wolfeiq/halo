"""Verify route counts, timing guards and gate-stratified exact comparisons."""

import pytest

from .delivery_route_audit import paired_delivery_counts, summarize_paths


def test_route_counts_check_successful_path_length_and_clock():
    panel = {"A": {"geometry_sha256": "g", "deadline_tick": 45, "expert_moves": 5, "closed": True}}
    ep = {"case_id": "A", "geometry_sha256": "g", "deadline_tick": 45, "carrier_attempts": 6, "delivered": True}
    report = {"episodes": [ep]}
    counts = summarize_paths(report, panel)
    assert counts["shortest_deliveries"] == 0 and counts["closed_delivered"] == 1
    ep["carrier_attempts"] = 5
    assert summarize_paths(report, panel)["shortest_deliveries"] == 1
    ep["deadline_tick"] -= 18
    with pytest.raises(ValueError, match="clock differs"):
        summarize_paths(report, panel)


def test_paired_discordance_uses_only_requested_gate_state():
    panel = {i: {"geometry_sha256": i, "closed": i != 4} for i in range(5)}
    a = {"episodes": [{"case_id": i, "geometry_sha256": i, "delivered": i == 4} for i in panel]}
    b = {"episodes": [{**e, "delivered": not e["delivered"]} for e in reversed(a["episodes"])]}
    assert paired_delivery_counts(a, b, panel, closed=True) == {"gained": 4, "lost": 0, "p_exact": 0.125}
    assert paired_delivery_counts(a, b, panel)["lost"] == 1
