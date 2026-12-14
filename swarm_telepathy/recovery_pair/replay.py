"""Audit the matched pair and package measured sensor and physics data for offline playback."""

import argparse
import base64
import hashlib
import io
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image

from .prepare import HERE, LAYOUT, ROOT


def read(path):
    return json.loads(path.read_bytes())


def rows(path):
    return [json.loads(l) for l in path.read_bytes().splitlines() if l]


def world_points(points, origin, orientation):
    w, x, y, z = orientation
    rot = np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )
    return np.asarray(points) @ rot.T + origin


def cloud(tick, label, pts):
    packed = np.rint(np.asarray(pts) * 1000).astype("<i2").tobytes()
    return dict(tick=tick, label=label, count=len(pts), mm=base64.b64encode(packed).decode())


def picture(data):
    out = io.BytesIO()
    Image.fromarray(data).save(out, format="PNG")
    return "data:image/png;base64," + base64.b64encode(out.getvalue()).decode()


def load_gazebo(group, policy, attempt, layout_id=LAYOUT, *, allow_unsettled=False):
    path = group / "gazebo/learned_team" / f"attempt-{attempt:02d}"
    events = {}
    for line in (path / "native.log").read_bytes().splitlines():
        if line.startswith(b"V4_"):
            tag, val = line.split(b" ", 1)
            events.setdefault(tag[3:].decode(), []).append(json.loads(val))
    (out,) = events["OUTCOME"]
    zero = out["mission_start_sim_ns"]
    tick = lambda t: round((t - zero) * 60 / 1e9)
    poses = [
        [tick(v["sim_ns"]), *v["carrier_m"], *v["payload_m"]]
        for v in events["STATE"]
        if 0 <= tick(v["sim_ns"]) <= out["terminal_step"]
    ]
    poses.append(
        [out["terminal_step"], *out["terminal_carrier_position_world_m"], *out["terminal_payload_position_world_m"]]
    )
    scans = []
    for scan in rows(path / "lidar.jsonl"):
        assert scan["layout_id"] == layout_id
        t = tick(scan["sim_ns"])
        if not 0 <= t <= out["terminal_step"]:
            continue
        a, e = np.meshgrid(
            np.linspace(*scan["azimuth_rad"][:2], scan["n_az"]), np.linspace(*scan["elevation_rad"][:2], scan["n_el"])
        )
        ranges = np.asarray(scan["ranges_m"], dtype=float).reshape(a.shape)
        good = np.isfinite(ranges) & (ranges >= scan["range_limits_m"][0]) & (ranges < scan["range_limits_m"][1])
        vec = np.stack((np.cos(a) * np.cos(e), np.sin(a) * np.cos(e), np.sin(e)), axis=-1)[good] * ranges[good, None]
        q = scan["xyzw"]
        scans.append(cloud(t, "Carrier LiDAR", world_points(vec, scan["xyz_m"], [q[3], *q[:3]])))
    decisions = []
    for d in events["DISPATCH"]:
        runtime = d["scored_reply"]["inference"]
        assert runtime["policy_sha256"] == policy and runtime["action"] == d["action"]
        decisions.append([d["role"], d["action"], d["source_step"]])
    success = out["success"]
    if success:
        assert out["joint_reads"]["before"]["joint_entities"] and not out["joint_reads"]["verdict"]["joint_entities"]
        assert (
            out["physical_evidence"]["goal_error_m"] < 0.13
            and out["physical_evidence"]["payload_motion_0_2s_m"] <= 0.018
        )
    elif not allow_unsettled:
        assert out["release_step"] is None
    assert out["pickup_lift_m"] > 0.15 and scans
    return dict(
        poses=poses,
        scans=scans,
        images=[],
        events=events["RECOVERY"],
        decisions=decisions,
        terminal=out["terminal_step"],
        release=out["release_step"],
        deadline=out["deadline_step"],
        delivered=success,
        reason=out["terminal_reason"],
        lift_m=out["pickup_lift_m"],
        moves=out["moves"],
        packets=rows(path / layout_id / "radio.jsonl"),
        source=str(path),
    )


def load_isaac(group, policy, layout_id=LAYOUT, *, run_directory="learned_team", allow_unsettled=False):
    path = group / "isaac" / run_directory / layout_id
    (out,) = rows(path / "outcome.jsonl")
    (trajectory,) = rows(path / "trajectory.jsonl")
    poses = [[t, *xyz] for t, _, *xyz in trajectory["samples"]]
    poses.append(
        [out["terminal_step"], *out["terminal_carrier_position_world_m"], *out["terminal_payload_position_world_m"]]
    )
    scans = []
    for v in rows(path / "frame.jsonl"):
        if v["sensor_id"] != "carrier":
            continue
        body = (path / v["path"]).read_bytes()
        assert hashlib.sha256(body).hexdigest() == v["sha256"]
        with np.load(io.BytesIO(body), allow_pickle=False) as data:
            pts = data["xyz_sensor_m"][data["valid"]]
            scans.append(
                cloud(
                    v["step"],
                    "Carrier LiDAR · " + v["kind"],
                    world_points(pts, v["sensor_origin_world_m"], v["sensor_orientation_world_wxyz"]),
                )
            )
    images = []
    for p in sorted((path / "rgbd").glob("*.npz")):
        with np.load(p, allow_pickle=False) as data:
            z = data["depth_m"]
            assert data["rgb"].shape == (192, 256, 3) and np.isfinite(z).sum() > 1000
            depth = np.rint(np.clip((9.0 - np.nan_to_num(z, nan=9.0, posinf=9.0)) / 2.5, 0, 1) * 255).astype("uint8")
            images.append(dict(tick=int(data["tick"]), rgb=picture(data["rgb"]), depth=picture(depth)))
    decisions = []
    for d in rows(path / "decision.jsonl"):
        assert d["model_response"]["policy_sha256"] == policy and d["model_response"]["action"] == d["action"]
        decisions.append([d["role"], d["action"], d["source_step"]])
    lift = out["lifted_payload_z_m"] - out["initial_payload_z_m"]
    if out["success"]:
        assert out["detached"] and out["delivery_step"] <= out["deadline_step"]
        assert math.dist(out["terminal_payload_position_world_m"][:2], out["goal_xy_world_m"]) < 0.13
        assert np.linalg.norm(out["terminal_payload_velocity_world_m_s"]) < 0.09
    elif not allow_unsettled:
        assert not out["detached"] and out["release_step"] is None
    ev = rows(path / "recovery.jsonl")
    assert lift > 0.15 and scans and len(images) >= 2
    return dict(
        poses=poses,
        scans=scans,
        images=images,
        events=ev,
        decisions=decisions,
        terminal=out["terminal_step"],
        release=out["release_step"],
        deadline=out["deadline_step"],
        delivered=out["success"],
        reason=out["terminal_reason"],
        lift_m=lift,
        moves=out["moves"],
        packets=ev[-1].get("wire", []),
        source=str(path),
    )


def package(engine, dest, attempt=2):
    reg = read(ROOT / "registration.json")
    (fixture,) = read(ROOT / "fixture.json")
    policy = read(ROOT / "policy/runtime.json")
    adapter = policy["identity"]["adapters"]["shared"]["adapter_model.safetensors"]
    assert adapter == "b1135bf7a43295011576848b482f0c855f3a40060010b6d7736bd699188aa86b"
    pair = {}
    for arm in ("search", "recheck"):
        group = ROOT / "verified" / arm
        assert hashlib.sha256((group / "cases.json").read_bytes()).hexdigest() == reg["sha256"]
        if engine == "gazebo":
            trial = load_gazebo(group, policy["policy_sha256"], attempt)
        else:
            trial = load_isaac(group, policy["policy_sha256"])
        injected, first, *later = trial["events"]
        assert injected["received"] == reg["initial_fault"] == first["rejected"] and first["attached"]
        assert all(e["attached"] for e in later)
        assert trial["deadline"] == reg["deadline_ticks"] and trial["terminal"] <= trial["deadline"] + 1
        assert not trial["delivered"] or trial["release"] <= trial["terminal"] <= trial["deadline"]
        assert all(x["bytes"] <= 64 for x in trial["packets"]) and sum(x["bytes"] for x in trial["packets"]) <= 256
        if arm == "search":
            assert not any(x["kind"] in {"reply", "recheck"} for x in trial["packets"])
            assert all(e["next_dock"] == e["alone_next"] for e in trial["events"][1:])
        else:
            assert any(x["kind"] == "reply" for x in trial["packets"])
            assert [d[1] for d in trial["decisions"] if d[0] == "explorer"][1] == first["reply"]
        pair[arm] = trial
    first = [x["events"][1] for x in pair.values()]
    assert first[0]["cell"] == first[1]["cell"] and abs(first[0]["tick"] - first[1]["tick"]) <= 2
    error = math.dist(first[0]["cargo_m"], first[1]["cargo_m"])
    assert error <= 0.04
    prefixes = [[d[:2] for d in x["decisions"] if d[2] < e["tick"]] for x, e in zip(pair.values(), first, strict=True)]
    assert prefixes[0] == prefixes[1]
    inbound = [[p["wire_data"] for p in arm["packets"][:3]] for arm in pair.values()]
    assert inbound[0] == inbound[1], f"Initial radio frames differ: {inbound}"
    prefix_packet_hash = hashlib.sha256(json.dumps(inbound[0], separators=(",", ":")).encode("ascii")).hexdigest()
    result = dict(
        engine=engine,
        layout=LAYOUT,
        fixture_sha256=reg["sha256"],
        adapter_sha256=adapter,
        policy_sha256=policy["policy_sha256"],
        prefix_actions=prefixes[0],
        prefix_payload_delta_m=error,
        matched_initial_packets_sha256=prefix_packet_hash,
        arms={
            k: {
                key: x[key]
                for key in (
                    "terminal",
                    "release",
                    "deadline",
                    "delivered",
                    "reason",
                    "moves",
                    "lift_m",
                    "events",
                    "packets",
                    "source",
                )
            }
            for k, x in pair.items()
        },
    )
    dest.mkdir(parents=True, exist_ok=True)
    (dest / (engine + "-audit.json")).write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")
    bundle = dict(
        engine=engine,
        layout=LAYOUT,
        grid=fixture["map_row"]["prior"],
        docks=fixture["settings"]["bays"],
        deadline=reg["deadline_ticks"],
        pair=pair,
    )
    template = (HERE / "viewer.html.in").read_text(encoding="utf-8")
    (dest / (engine + "-replay.html")).write_text(
        template.replace("__BUNDLE__", json.dumps(bundle, separators=(",", ":"), allow_nan=False)), encoding="utf-8"
    )
    print(engine, {arm: (x["delivered"], x["terminal"]) for arm, x in pair.items()})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("engine", choices=["gazebo", "isaac"])
    p.add_argument("output", type=Path)
    p.add_argument("--gazebo-attempt", type=int, default=2)
    a = p.parse_args()
    package(a.engine, a.output, a.gazebo_attempt)
