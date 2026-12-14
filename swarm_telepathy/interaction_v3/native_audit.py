"""Audit physical outcomes, pair prefixes, and make synchronized offline sensor replays."""

import json
import math
import zipfile
from pathlib import Path

from swarm_telepathy.recovery_pair.control_grid import POLICY
from swarm_telepathy.recovery_pair.prepare import HERE
from swarm_telepathy.recovery_pair.replay import load_gazebo, load_isaac
from swarm_telepathy.unaided_registration import write_once

from .common import CACHE, RESULT, key, rows, save


def read(p):
    return json.loads(p.read_bytes())


def extract(engine, g, case):
    meta = read(g / engine / "finished.json")
    cid = case["case_id"]
    attempt = meta["attempt"]
    if engine == "gazebo":
        a = load_gazebo(g, POLICY, attempt, cid, allow_unsettled=True)
        p = Path(a["source"]) / "native.log"

        def emitted(tag):
            return [
                json.loads(line.split(b" ", 1)[1])
                for line in p.read_bytes().splitlines()
                if line.startswith(("V4_" + tag + " ").encode())
            ]

        (match,) = emitted("MATCH")
        pre = [
            (e["role"], e["action"], e["scored_reply"]["prompt_sha256"])
            for e in emitted("DISPATCH")
            if e["role"] in ("scout", "explorer")
        ][:2]
        markers = emitted("MARKER")
        sources = {
            "carrier_lidar_frames": len(a["scans"]),
            "mast_lidar_frames": sum(e.get("sensor_id") == "mast_lidar" for e in emitted("SCAN")),
        }
    else:
        a = load_isaac(g, POLICY, cid, run_directory=f"attempt-{attempt:02d}", allow_unsettled=True)
        p = Path(a["source"])

        def events(tag):
            file = p / (tag + ".jsonl")
            return [json.loads(line) for line in file.read_bytes().splitlines()] if file.exists() else []

        (match,) = events("match")
        pre = [
            (e["role"], e["action"], e["model_response"]["prompt_sha256"])
            for e in events("decision")
            if e["role"] in ("scout", "explorer")
        ][:2]
        a["packets"] = events("outcome")[0]["wire"]
        markers = events("marker")
        sources = {"lidar_frames": len(events("frame")), "rgb_depth_frames": len(a["images"])}
    assert len(pre) == 2 and len(match["wire"]) == 3 and match["attached"]
    assert a["terminal"] <= a["deadline"] + 1
    assert not a["delivered"] or a["release"] <= a["terminal"] <= a["deadline"]
    packets = a["packets"]
    assert sum(p["bytes"] for p in packets) <= 256 and max(p["bytes"] for p in packets) <= 64
    a["label"] = "Departure check" if meta["arm"] == "always_departure" else "Dock timestamp check"
    extra = [p for p in packets if p["kind"] == "recheck"]
    assert len(extra) <= 1
    if meta["arm"] == "always_departure":
        assert len(extra) == 1 and extra[0]["sent_tick"] == match["tick"]
    a.pop("source", None)
    return a, dict(
        **meta,
        kind=case["kind"],
        delivered=a["delivered"],
        reason=a["reason"],
        deadline=a["deadline"],
        terminal=a["terminal"],
        release=a["release"],
        sensors=sources,
        initial_packet_bytes=[p["wire_data"] for p in match["wire"]],
        initial_actions=pre,
        departure_tick=match["tick"],
        cell=match["cell"],
        attachment=match["attached"],
        payload_m=match["cargo_m"],
        radio_bytes=sum(p["bytes"] for p in packets),
        asks=len(extra),
        markers=markers,
    )


def audit(engine):
    all_pairs = []
    root = CACHE / "native" / engine
    for case in rows(engine + "-roster.jsonl.gz"):
        cid = case["case_id"]
        runs = {}
        counts = {}
        for label in ("control", "selected"):
            runs[label], counts[label] = extract(engine, root / cid / label, case)
        a, b = counts.values()
        delta = math.dist(a["payload_m"], b["payload_m"])
        dt = abs(a["departure_tick"] - b["departure_tick"])
        checks = {
            "packet_bytes": a["initial_packet_bytes"] == b["initial_packet_bytes"],
            "action_and_prompt_hashes": a["initial_actions"] == b["initial_actions"],
            "clocks": dt <= 2,
            "common_cell": a["cell"] == b["cell"],
            "joint": a["attachment"] and b["attachment"],
            "cargo": delta <= 0.04,
        }
        rel = f"replays/{engine}-{case['kind']}-{case['slot']}.html"
        bundle = {
            "engine": engine,
            "layout": cid,
            "deadline": a["deadline"],
            "grid": case["map_row"]["prior"],
            "docks": case["settings"]["bays"],
            "defaults": ["control", "selected"],
            "description": f"Matched {case['kind']} development mission. Both teams receive the initial dispatch. The departure arm requests a fresh scout measurement before its first move.",
            "runs": runs,
        }
        page = (HERE / "viewer.html.in").read_text(encoding="utf-8")
        page = page.replace(" · Dock recovery", " · Checking the dispatch").replace("First rejection", "First check")
        page = page.replace("Math.max(...names.flatMap", "Math.min(...names.flatMap").replace(
            "e.decision_tick)))+32", "e.decision_tick)))+5"
        )
        page = page.replace("e.kind==='recovery'", "(e.kind==='recovery'||e.kind==='early_check')")
        page = page.replace(
            "if(recent)msg=",
            "if(recent&&recent.kind==='early_check')msg=recent.decision_tick>t?'Checking dispatch before departure':'Fresh scout report '+recent.fresh_report+' · depart for '+recent.next_dock;else if(recent)msg=",
        )
        page = page.replace("events.map(e=>e.rejected)", "events.filter(e=>e.rejected).map(e=>e.rejected)")
        write_once(
            RESULT / rel,
            page.replace("__BUNDLE__", json.dumps(bundle, separators=(",", ":"), allow_nan=False)).encode(),
        )
        all_pairs.append(
            {
                "case": cid,
                "kind": case["kind"],
                "arms": counts,
                "checks": checks,
                "verified": all(checks.values()),
                "clock_delta": dt,
                "payload_delta_m": delta,
                "prefix_sha256": key(a["initial_packet_bytes"], a["initial_actions"]),
                "replay": rel,
            }
        )
    attempts = [read(p) for p in sorted(root.rglob("timing-*.json"))]
    save(
        engine + "-summary.json",
        {
            "pairs": all_pairs,
            "attempts": attempts,
            "seconds": sum(v["seconds"] for v in attempts),
            "failed_attempts": sum(v["exit"] != 0 for v in attempts),
        },
    )
    archive = RESULT / (engine + "-evidence.zip")
    # Keep every attempt's source, original observations, transport and physical sensor output.
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=5) as z:
        for p in sorted(root.rglob("*")):
            if p.is_file() and "__pycache__" not in p.parts:
                z.write(p, p.relative_to(root))
    print(  # noqa: T201
        engine,
        len(all_pairs),
        "pairs,",
        sum(p["verified"] for p in all_pairs),
        "verified,",
        archive.stat().st_size,
        "archive bytes",
        flush=True,
    )


if __name__ == "__main__":
    import sys

    audit(sys.argv[1])
