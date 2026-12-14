"""Check development pairing when ordering and outcomes change."""

import pytest

from .delivery_navigation_pairs import compare_missions


def test_cases_pair_by_identity_and_geometry():
    rows = [
        {"case_id": case, "geometry_sha256": case, "split": "development", "delivered": done, "reason": reason}
        for case, done, reason in (("x", True, "delivered"), ("y", False, "deadline"))
    ]
    baseline = {"episodes": rows}
    candidate = {"episodes": [dict(row, delivered=not row["delivered"]) for row in reversed(rows)]}
    result = compare_missions(baseline, candidate)
    assert (result["recovered"], result["regressed"], result["deliveries"]) == (["y"], ["x"], 1)
    assert result["wilson_95"] == pytest.approx((0.0945312, 0.9054688))
    candidate["episodes"][0]["geometry_sha256"] = "elsewhere"
    with pytest.raises(ValueError, match="Geometry differs"):
        compare_missions(baseline, candidate)
