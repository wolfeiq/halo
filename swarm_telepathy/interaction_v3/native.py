"""Run the selected grid policy and dock timestamp control in the v2 physical runners."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time

from swarm_telepathy.recovery_pair.prepare import replace
from swarm_telepathy.unaided_registration import encoded, write_once

from .common import CACHE, REPO, RESULT, rows

GZ_DEPART = """                r["rejected"]=[]
                anchor=dict(kind="departure",layout_id=r["layout_id"],tick=tick(r),cell=r["cell"],
                            cargo_m=latest[1][r["payload"]],wire=list(r["wire"]),attached=len(read_joint(r,"departure")["joint_entities"])==1)
                emit("MATCH",anchor)
                if EARLY:
                    original=r["model_bay"]
                    transmit(r,"recheck",original)
                    sampled=bearing_scan(r,"retake")
                    r["new_scout"]=sampled
                    r["role_tick"]=sampled["step"]
                    r["rechecking"]=True
                    (_,value),=dispatch([r],"scout")
                    r["rechecking"]=False
                    accepted=transmit(r,"bearing",value,sampled["step"])
                    r["bearing_packets"].append((sampled["step"],accepted))
                    answer=r["settings"]["bays"][accepted]["bay"]
                    transmit(r,"reply",answer)
                    r["model_bay"]=answer
                    r["requested_goal"]=r["settings"]["bays"][accepted]["cell"]
                    emit("RECOVERY",dict(kind="early_check",tick=anchor["tick"],decision_tick=tick(r),
                         reply=answer,next_dock=answer,fresh_report=accepted,method="timestamp",wire=list(r["wire"])))
"""

ISAAC_DEPART = """                t["rejected"]=[]
                anchor=dict(kind="departure",layout_id=s["map_id"],tick=step,cell=list(t["cell"]),
                            cargo_m=pose(t["load"]),wire=list(t["wire"]),attached=stage.GetPrimAtPath(t["joint"]).IsValid())
                emit("DATA_MATCH",anchor)
                if EARLY:
                    t["recovery_event"]=dict(kind="early_check",tick=step,cell=list(t["cell"]),layout_id=s["map_id"],alone_next=None)
                    t["request_value"]=wire(t,step,"recheck",t["requested_bay"])
                    t["phase"]="radio_wait"
                    t["wake"]=step+1
                else:
                    t["phase"]="next"
"""


def source(rel, s, arm, case):
    early = arm == "always_departure"
    if arm not in ("always_departure", "dock_timestamp"):
        raise ValueError(f"Native adapter needs implementation for grid winner {arm}")
    if rel in ("gazebo/capture.py", "isaac/run_native.py"):
        s = replace(
            s,
            "METHOD='timestamp'",
            f"METHOD='timestamp'\nEARLY={early}\nfrom swarm_telepathy.interaction_v3.native_hooks import observe_marker",
        )
    if rel == "gazebo/capture.py":
        s = replace(
            s,
            '        observation=reader.read(r["carrier"],r["payload"],clk[0])',
            """        expected=clk[0]
        if phase=="post_score_lift":
            # The final lift is an unscored diagnostic. The subscriber can lag
            # the paused world by two physics steps. Read the authoritative
            # paused clock, then require the existing state reader to match it.
            from gz.msgs.serialized_map_pb2 import SerializedStepMap
            ok,snapshot=node.request("/world/"+WORLD+"/state",Empty(),Empty,SerializedStepMap,4000)
            if not ok or not snapshot.HasField("stats") or not snapshot.stats.paused:
                raise RuntimeError("Paused diagnostic world state unavailable")
            expected=stamp(snapshot.stats.sim_time)
            if expected<r["terminal_sim_ns"]:
                raise RuntimeError("Diagnostic snapshot precedes the scored terminal")
        observation=reader.read(r["carrier"],r["payload"],expected)""",
        )
        s = s.replace('1 if phase=="arrival" else None', f'{case["sign"]} if phase=="arrival" else None')
        s = replace(
            s,
            '                emit("RECOVERY",{"kind":"initial_dispatch","tick":tick(r),"sent_by_explorer":r["original_explorer_action"],"received":action})',
            '                emit("RECOVERY",{"kind":"initial_dispatch","tick":tick(r),"sent_by_explorer":r["original_explorer_action"],"received":action})\n'
            + GZ_DEPART,
        )
        s = replace(
            s,
            '        if METHOD not in {"search","oneway"} and len(rejected)==1',
            '        if not EARLY and METHOD not in {"search","oneway"} and len(rejected)==1',
        )
        s = replace(
            s,
            "            detected,ray=dock_ray(r,target)",
            '            detected,ray=dock_ray(r,target)\n            detected,overlay=observe_marker(r,r["layout_id"],r["model_bay"],detected)\n            emit("MARKER",dict(overlay,tick=tick(r),observed=detected))',
        )
    if rel == "isaac/source/physics.py":
        s = replace(
            s,
            '            elif phase=="first_dispatch_arrives":\n                t["phase"]="next"',
            '            elif phase=="first_dispatch_arrives":\n' + ISAAC_DEPART.rstrip(),
        )
        s = replace(
            s,
            '        if METHOD not in {"oneway","search"} and len(rejected)==1',
            '        if not EARLY and METHOD not in {"oneway","search"} and len(rejected)==1',
        )
        s = replace(
            s,
            "                if at_dock and uplink is not None:",
            '                    detected,overlay=observe_marker(t,s["map_id"],t["requested_bay"],uplink is not None)\n                    emit("DATA_MARKER",dict(overlay,tick=step,observed=detected))\n                if at_dock and detected:',
        )
        s = replace(s, '            "stops":t["stops"],', '            "wire":t.get("wire",[]),"stops":t["stops"],')
    if rel == "isaac/source/policy.py":
        s = s.replace('1 if kind=="arrival" else None', f'{case["sign"]} if kind=="arrival" else None')
    return s


def materialize(engine, case, arm, label):
    # Input Python sources are the reproducible v2 materialization, no prior outcomes are copied.
    kind = case["kind"]
    base = REPO / ".cache/recovery-controls-v2/native" / ("stale" if kind == "ordinary" else kind) / "timestamp"
    group = CACHE / "native" / engine / case["case_id"] / label
    raw = encoded([case])
    write_once(group / "cases.json", raw)
    write_once(group / "case-registration.json", encoded({"sha256": hashlib.sha256(raw).hexdigest()}))
    write_once(group / "policy/grid-policy-identity.json", (base / "policy/grid-policy-identity.json").read_bytes())
    files = [*base.glob("*.py"), *(base / engine).glob("*.py"), *(base / engine / "source").glob("*.py")]
    for path in files:
        rel = path.relative_to(base).as_posix()
        s = path.read_text(encoding="utf-8")
        if kind == "ordinary":
            s = s.replace("CASE='stale'", "CASE='ordinary'")
        s = source(rel, s, arm, case)
        compile(s, rel, "exec")
        target = group / rel
        if target.exists() and target.read_bytes() != s.encode() and not (group / engine / "finished.json").exists():
            write_once(
                CACHE / "native-runner-history" / hashlib.sha256(target.read_bytes()).hexdigest() / target.name,
                target.read_bytes(),
            )
            target.write_bytes(s.encode())
        else:
            write_once(target, s.encode())
    return group


def run(engine):
    winner = json.loads((RESULT / "stage2-summary.json").read_bytes())["winner"]["arm"]
    failed = []
    for case in rows(engine + "-roster.jsonl.gz"):
        for label, arm in (("control", "dock_timestamp"), ("selected", winner)):
            group = CACHE / "native" / engine / case["case_id"] / label
            folder = group / engine
            if (folder / "finished.json").exists():
                continue
            materialize(engine, case, arm, label)
            n = len(list(folder.glob("launch-*.log"))) + 1
            env = dict(
                os.environ,
                PYTHONPATH=str(REPO),
                PYTHONDONTWRITEBYTECODE="1",
                SWARM_NATIVE_ARM="learned_team",
                SWARM_NATIVE_OUTPUT=str(folder / f"attempt-{n:02d}"),
            )
            cmd = (
                [sys.executable, str(folder / "run_native.py"), "learned_team", str(n)]
                if engine == "gazebo"
                else ["C:/isaacsim/python.bat", str(folder / "run_native.py")]
            )
            print(engine, case["case_id"], case["kind"], arm, "attempt", n, flush=True)  # noqa: T201
            start = time.monotonic()
            with (folder / f"launch-{n:02d}.log").open("xb") as log:
                run = subprocess.run(
                    cmd,
                    cwd=REPO if engine == "gazebo" else "C:/isaacsim",
                    env=env,
                    stdout=log,
                    stderr=subprocess.STDOUT,
                )
            meta = {
                "attempt": n,
                "seconds": time.monotonic() - start,
                "exit": run.returncode,
                "arm": arm,
                "case": case["case_id"],
            }
            write_once(folder / f"timing-{n:02d}.json", encoded(meta))
            if run.returncode:
                failed.append(meta)
                print("Attempt failed", meta, flush=True)  # noqa: T201
                if len(failed) >= 2:
                    raise RuntimeError(f"Investigate native startup or capture: {failed}")
            else:
                write_once(folder / "finished.json", encoded(meta))
    if failed:
        raise RuntimeError(f"Native failures to diagnose: {failed}")
    write_once(CACHE / (engine + "-complete.json"), encoded({"missions": 12}))


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("engine", choices=["gazebo", "isaac"])
    run(p.parse_args().engine)
