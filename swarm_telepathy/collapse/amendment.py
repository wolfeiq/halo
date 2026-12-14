"""Amendment 1 locks and authorizations. The parent registration stays immutable."""

import json

from .common import OUT, PROTOCOL, checked

AMENDMENT = "9eef6ff7e8cf4f11ec8358fed35f5bfa1f44df7691757808c8f139e3ad9c9ce4"
REG = OUT / "protocol-collapse-v1-amendment-1.json"
STUDY = json.loads(checked(REG, AMENDMENT))
DEST = OUT / "amendment-1"
if STUDY["parent_protocol_sha256"] != PROTOCOL or REG.with_suffix(".sha256").read_text().strip() != AMENDMENT:
    raise ValueError("Amendment or parent registration mismatch")


def check_human():
    human = json.loads((OUT / "human-status.json").read_bytes())
    if human["status"] != "unevaluated" or human["amendment"] != AMENDMENT:
        raise ValueError("Human condition must be closed")


def require_feasible():
    check_human()
    report = DEST / "feasibility-summary.json"
    if not report.is_file():
        raise RuntimeError("Run the Amendment 1 CPU feasibility check before sealing.")
    data = json.loads(report.read_bytes())
    stats = data["overall"]["validation/B0"]
    if data["amendment"] != AMENDMENT or stats["n"] != 3200:
        raise ValueError("Amendment 1 validation evidence mismatch")
    if stats["success"] < 2240 or data["gate"]["stop"]:
        raise RuntimeError(
            f"Amendment 1 stop. Validation B0 achieved {stats['success']}/3200. Need 2240. No seal or fitting."
        )
