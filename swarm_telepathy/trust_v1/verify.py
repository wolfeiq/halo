"""Cross-check scored evidence and verify the bytes shipped in the report."""

import argparse
import json
import re
from hashlib import sha256

import numpy as np

from .common import CLUSTERS, OUT, readrows, write_once


def get(s):
    return json.loads((OUT / (s + ".json")).read_bytes())


def rows(s):
    return list(readrows(OUT / (s + ".jsonl.gz")))


def verify():
    protocol_sha = (OUT / "protocol.sha256").read_text().strip()
    assert sha256((OUT / "protocol-trust-v1.json").read_bytes()).hexdigest() == protocol_sha
    first, gate, lock = (get(n) for n in ("primary-test", "stage2-gate", "validation-lock"))
    assert first["passed"] == gate["passed"] and first["selected"] == gate["selected"] == lock["selected"]
    for arm, score in first["arms"].items():
        assert np.isclose(score, gate["arms"][arm])
    grid = rows("grid-outcomes")
    assert len({r["case"] for r in grid}) == len(grid) == 1024
    for r in grid:
        assert sum(p["bytes"] for p in r["evidence_packet_receipts"]) == r["evidence_bytes"]
        assert len(r["options"]) == 4 and len({v["dock"] for v in r["options"]}) == 4
        for opt in r["options"]:
            assert opt["control_bytes"] <= 256 and opt["tick"] <= r["deadline"]
            if opt["delivered"]:
                assert opt["reason"] == "settled" and opt["visits"][-1]["truth"] and opt["visits"][-1]["detected"]
    controls = {v["cluster"]: v for v in rows("grid-references") if v["method"] == "frozen_v3"}
    for m in rows("grid-arms") + rows("grid-lag"):
        assert m["delivered"] == controls[m["cluster"]]["delivered"] + m["rescued"] - m["broken"]
        assert m["mission_radio_bytes"] + m["evidence_utf8_bytes"] == m["total_bytes"]
    scores = {
        (r["family"], r["method"], r["seed"], r["cluster"], r["stratum"]): r["correct"]
        for r in rows("classifier-metrics")
        if r["style"] == "mixed"
    }
    for r in rows("cross-deployment"):
        if r["source"] == r["cluster"]:
            for name in ("all", "seen", "other", "unseen"):
                assert r[name][0] == scores[r["family"], r["method"], r["seed"], r["cluster"], name]
    curves = {(r["family"], r["tag"], r["seed"]): r["curve"] for r in rows("test-trajectories")}
    for a in lock["arms"]:
        for seed in lock["training_seeds"]:
            t = curves[a["family"], a["tag"], seed][a["index"]]
            assert t["version"] == a["version"]
            for c in CLUSTERS:
                assert t["test"][c] == [
                    scores[a["family"], a["method"], seed, c, g] for g in ("seen", "other", "unseen")
                ]
    for r in rows("classifier-order"):
        assert r["n"] == r["unanimous"] == 192 and r["permutations"] == 24
    calls = rows("hosted-calls")
    summary = get("hosted-summary")
    assert len(calls) == summary["calls"] == len({r["hash"] for r in calls})
    assert np.isclose(sum((r.get("usage") or {}).get("cost", 0) or 0 for r in calls), summary["cost_usd"])
    for r in calls:
        request = r["request"]
        assert request["temperature"] == 0 and request["provider"]["allow_fallbacks"] is False
        assert request["provider"]["only"] == request["provider"]["order"] == [summary["provider"]]
    files = sorted(p for p in OUT.rglob("*") if p.is_file() and p.name not in (".gitattributes", "MANIFEST.sha256"))
    for path in (OUT / "README.md", OUT / "classifier-tables.md"):
        for link in re.findall(r"\]\(([^ )]+)\)", path.read_text(encoding="utf-8")):
            if "://" not in link and link != "MANIFEST.sha256":
                assert (path.parent / link).is_file(), link
    data = "".join(
        sha256(p.read_bytes()).hexdigest() + "  " + p.relative_to(OUT).as_posix() + "\n" for p in files
    ).encode()
    return data


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("--manifest", action="store_true")
    opt = cli.parse_args()
    digest = verify()
    if opt.manifest:
        write_once(OUT / "MANIFEST.sha256", digest)
    else:
        assert (OUT / "MANIFEST.sha256").read_bytes() == digest
