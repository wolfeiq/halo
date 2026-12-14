"""Audit native terminal evidence, matched run prefixes and the information available at recovery."""

import argparse
import json
import math
from pathlib import Path

from .control_grid import JOBS, POLICY, native_case
from .controller import wire
from .prepare import HERE
from .replay import load_gazebo, load_isaac, read, rows
from .survey import CACHE, RESULT

LABELS = dict(
    oneway="Frozen one-way team",
    search="Carrier-alone search",
    resend="Resend original dock",
    timestamp="Newest-timestamp rule",
    recheck="Frozen explorer recheck",
    drop="Lost reply, then search",
)
DEFAULTS = dict(
    ordinary=["oneway", "recheck"],
    stale=["resend", "timestamp"],
    conflict=["resend", "recheck"],
    long=["search", "drop"],
)
DESCRIPTIONS = dict(
    ordinary="Ordinary link and original dispatch. Compare delivery with and without the return path.",
    stale="Only the cached scout report reaches the initial relay. At the rejected dock, compare a resend with a reply using a new scout measurement.",
    conflict="The scout's first current azimuth has a +60° error. The second acquisition has independently assigned small error. Compare the replies and physical deadline.",
    long="A delayed scout report and an 825-tick deadline. Compare search starting immediately with search after a reply times out.",
)


def trial(kind, arm, engine):
    d = CACHE / "native" / kind / arm
    c = native_case(kind)
    cid = c["case_id"]
    cfg = c["settings"]
    assert c == read(d / "cases.json")[0]
    n = read(d / engine / "finished.json")["attempt"]
    if engine == "gazebo":
        a = load_gazebo(d, POLICY, n, cid, allow_unsettled=True)
        native_log = (Path(a["source"]) / "native.log").read_bytes().splitlines()
        bearing_frames = [json.loads(line.split(b" ", 1)[1]) for line in native_log if line.startswith(b"V4_SCAN ")]
        measured = [f for f in bearing_frames if f.get("sensor_id") == "mast_lidar"]
        assert all(f["hits"] for f in measured) and len(measured) >= 2
    else:
        a = load_isaac(d, POLICY, cid, run_directory=f"attempt-{n:02d}", allow_unsettled=True)
        p = Path(a["source"])
        measured = rows(p / "instrument.jsonl")
        assert measured and (p / "frame.jsonl").exists()
        # The unmodified ordinary runner records decoded body/timestamps and the
        # actual initial dispatch separately. Re-encode just its three headers.
        if not a["packets"]:
            (record,) = rows(p / "packet.jsonl")
            e = a["events"][0]
            emitted = {}
            for i, (t, bearing) in enumerate(record["packets_in_arrival_order"]):
                wire(emitted, record["tick"] - 2 + i, "bearing", bearing, t)
            wire(emitted, e["tick"], "dispatch", e["received"])
            a["packets"] = emitted["wire"]
    a["label"] = LABELS[arm]
    first = a["events"][0]
    target = cfg["bays"][("NORTH", "EAST", "SOUTH", "WEST")[cfg["target_direction"]]]["bay"]
    assert first["received"] == first["sent_by_explorer"] == [x[1] for x in a["decisions"] if x[0] == "explorer"][0]
    assert a["deadline"] == cfg["deadline_step"]
    assert not a["delivered"] or a["release"] <= a["terminal"] <= a["deadline"]
    packets = a["packets"]
    wire_bytes = sum(p["bytes"] for p in packets)
    assert wire_bytes <= 256 and all(p["bytes"] <= 64 for p in packets)
    rejects = a["events"][1:]
    assert all(r["attached"] for r in rejects)
    asks = [p for p in packets if p["kind"] == "recheck"]
    if first["received"] == target:
        assert not rejects and not asks
    fresh = None
    if asks:
        e = rejects[0]
        fresh = [p for p in packets if p["kind"] == "bearing"][-1]
        assert len(asks) == 1 and len(measured) >= 2 and fresh["acquisition_tick"] > e["tick"]
        assert e["fresh_report"] == fresh["value"]
        if arm == "resend":
            assert e["reply_sent"] == first["sent_by_explorer"]
        if arm == "timestamp":
            assert e["reply_sent"] == cfg["bays"][fresh["value"]]["bay"]
        if arm == "drop":
            assert e["reply_dropped"] and e["reply"] is None and e["decision_tick"] - e["tick"] == 12
            assert e["next_dock"] == e["alone_next"]
        else:
            assert e["reply"] == e["reply_sent"] and e["decision_tick"] - e["tick"] in (3, 4)
        if arm in {"drop", "recheck"}:
            assert e["reply_sent"] == [d[1] for d in a["decisions"] if d[0] == "explorer"][-1]
    if arm in {"oneway", "search"}:
        assert not asks
    summary = dict(
        arm=arm,
        attempt=n,
        first=first["received"],
        authorized=target,
        unnecessary_rechecks=int(first["received"] == target and bool(asks)),
        clock=a["terminal"],
        deadline=a["deadline"],
        moves=a["moves"],
        release=a["release"],
        delivered=a["delivered"],
        reason=a["reason"],
        total_bytes=wire_bytes,
        requests=len(asks),
        fresh=fresh,
        events=rejects,
        prefix_packets=[v["wire_data"] for v in packets[:3]],
        prefix_actions=[v[:2] for v in a["decisions"] if not rejects or v[2] < rejects[0]["tick"]],
        acquisition_evidence=[
            {
                k: v
                for k, v in m.items()
                if k
                in {
                    "kind",
                    "tick",
                    "step",
                    "frame",
                    "frame_id",
                    "raw_deg",
                    "input_deg",
                    "error_deg",
                    "body_bearing_deg",
                }
            }
            for m in measured
        ],
    )
    return a, summary


def package(engine, kind):
    c = native_case(kind)
    cfg = c["settings"]
    runs = {}
    summaries = {}
    for arm in JOBS[kind]:
        runs[arm], summaries[arm] = trial(kind, arm, engine)
    ref = next(iter(summaries.values()))
    for item in summaries.values():
        events = item["events"]
        prefix = ref["events"]
        delta = math.dist(events[0]["cargo_m"], prefix[0]["cargo_m"]) if events and prefix else None
        dt = events[0]["tick"] - prefix[0]["tick"] if events and prefix else None
        item["relative_to"] = ref["arm"]
        item["prefix_payload_delta_m"] = delta
        item["rejection_tick_delta"] = dt
        item["prefix_verified"] = bool(
            ref["prefix_packets"] == item["prefix_packets"]
            and ref["prefix_actions"] == item["prefix_actions"]
            and len(events[:1]) == len(prefix[:1])
            and (not events or (delta <= 0.04 and abs(dt) <= 2 and events[0]["cell"] == prefix[0]["cell"]))
        )
    bundle = dict(
        engine=engine,
        layout=c["case_id"],
        deadline=cfg["deadline_step"],
        grid=c["map_row"]["prior"],
        docks=cfg["bays"],
        defaults=DEFAULTS[kind],
        description=DESCRIPTIONS[kind],
        runs=runs,
    )
    page = (
        (HERE / "viewer.html.in")
        .read_text(encoding="utf-8")
        .replace("__BUNDLE__", json.dumps(bundle, separators=(",", ":"), allow_nan=False))
    )
    (RESULT / f"{engine}-{kind}.html").write_text(page, encoding="utf-8")
    (RESULT / f"{engine}-{kind}.json").write_text(json.dumps(summaries, indent=2, allow_nan=False), encoding="utf-8")
    print(
        engine, kind, {k: (v["delivered"], v["clock"], v["prefix_verified"]) for k, v in summaries.items()}, flush=True
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["gazebo", "isaac"])
    p.add_argument("condition", choices=list(JOBS))
    args = p.parse_args()
    package(args.engine, args.condition)
