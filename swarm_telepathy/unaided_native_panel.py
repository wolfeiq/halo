"""Run one native panel using registered layouts, physical traces and a verified local role-specific model."""

import argparse
import contextlib
import importlib.util
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from .delivery_map import displayed_cells
from .unaided_controller import move_menu
from .unaided_native import CACHE, REPO, STUDY, prepare, run_logged
from .unaided_registration import PROTOCOL, checked, encoded, read, write_once

BLIND_ORDER = ("new-raw", "new-guard", "cf0-raw", "qwen-raw", "ceiling")
DEV_ORDER = ("new-raw", "new-guard", "cf0-raw", "cf0-guard")


def audit_group(group, engine, condition, runtime, rows):
    source = group / "verify_results.py"
    spec = importlib.util.spec_from_file_location("locked_native_certification", source)
    verifier = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(verifier)
    verifier.POLICY_HASH = runtime["policy_sha256"]
    cases = {c["case_id"]: c for c in read(group / "cases.json")}
    scores = {r["case_id"]: r for r in rows}
    if len(cases) != len(rows) or cases.keys() != scores.keys():
        raise ValueError("Missing or repeated native certificates")
    mode = condition.split("-")[-1]
    verified = {}
    for event, turns, path, line in verifier.native_rows(engine, "learned_team", cases):
        cid = event["layout_id"]
        cert = verifier.certify(engine, "learned_team", event, turns, path, line, cases[cid])
        visits = []
        for turn in turns:
            response = turn["model_response"] if engine == "isaac" else turn["scored_reply"]["inference"]
            role = turn["role"]
            if response["active_adapter"] != runtime["adapter_by_role"][role]:
                raise ValueError(f"{engine} {cid} loaded the wrong {role} adapter")
            if role == "carrier" and mode != "ceiling":
                observation = {"messages": turn["messages"]}
                cell, _ = displayed_cells(observation)
                visits.append(cell)
                menu, _ = move_menu(mode, observation, visits)
                if list(menu) != response["allowed_actions"] or turn.get("reference_given_input") is not None:
                    raise ValueError(f"{engine} {cid} differs from its registered unaided move menu")
        scored = scores[cid]["verified_delivery"] if engine == "gazebo" else scores[cid]["status"] == "delivered"
        if cert["certified_delivery"] != scored or cid in verified:
            raise ValueError(f"{engine} {cid} physical scorers disagree or mission repeated")
        verified[cid] = cert
    if verified.keys() != cases.keys():
        raise ValueError("Incomplete independent native certification")
    return [{"case_id": cid, "score": scores[cid], "independent_certificate": verified[cid]} for cid in cases]


def panel_data(stage, engine, condition):
    checked(STUDY / "protocol-unaided-v1.json", PROTOCOL)
    order = BLIND_ORDER if stage == "blind" else DEV_ORDER
    if condition not in order:
        raise ValueError(f"{condition} is outside the {stage} protocol")
    pick = read(STUDY / "carrier-pick.json")
    if stage == "blind":
        lock = read(STUDY / "final-unaided-lock.json")
        for path, h in lock["sources"].items():
            checked(REPO / path, h)
        if lock["carrier_sha256"] != pick["adapter_sha256"]:
            raise ValueError("Selected carrier differs from the final lock")
        for c in order[: order.index(condition)]:
            if not (CACHE / "blind" / c / engine / "receipt.json").is_file():
                raise ValueError(f"Earlier blind condition is incomplete: {c}")
    roster = "BN-" + engine if stage == "blind" else "ND"
    meta = read(STUDY / "roster-registration.json")["rosters"][roster]
    raw = checked(CACHE / ("sealed" if stage == "blind" else "open") / (roster + ".jsonl"), meta["sha256"])
    return [json.loads(row) for row in raw.splitlines()], meta, pick


def physical(group, engine, env):
    d = group / engine
    cases = read(group / "cases.json")
    ids = [c["case_id"] for c in cases]
    if engine == "gazebo":
        folder = d / "learned_team"
        # Preserve every terminal outcome. Only retry an entire group if it never produced a score.
        for n in range(1, 4):
            job = folder / f"attempt-{n:02d}"
            if not job.exists():
                with contextlib.suppress(RuntimeError):
                    run_logged(
                        [sys.executable, str(d / "run_native.py"), "learned_team", str(n)],
                        d / f"mission-{n}.log",
                        env,
                        REPO,
                    )
            log = job / "native.log"
            lines = log.read_bytes().splitlines() if log.is_file() else []
            done = [
                json.loads(line[len(b"V4_OUTCOME ") :])["layout_id"]
                for line in lines
                if line.startswith(b"V4_OUTCOME ")
            ]
            if not done:
                continue
            if len(done) != len(ids) or set(done) != set(ids):
                raise RuntimeError(f"Partial native outcomes retained in {job}; resume missing case IDs individually")
            if not (job / "scorecard.json").is_file():
                run_logged([sys.executable, str(d / "certify.py"), str(job)], d / f"score-{n}.log", env, REPO)
            rows = read(job / "scorecard.json")["cases"]
            return job, rows
        raise RuntimeError(f"Three Gazebo infrastructure attempts produced no terminal receipt in {d}")
    job = d / "learned_team"
    env.update(SWARM_NATIVE_ARM="learned_team", SWARM_NATIVE_OUTPUT=str(job))
    if not job.exists():
        run_logged(["C:/isaacsim/python.bat", str(d / "run_native.py")], d / "mission.log", env, "C:/isaacsim")
    if not (job / "score.json").is_file():
        run_logged([sys.executable, str(d / "audit_native.py"), "learned_team"], d / "score.log", env, REPO)
    if not (d / "replay.html").is_file():
        run_logged([sys.executable, str(d / "make_replay.py")], d / "replay.log", env, REPO)
    rows = read(job / "score.json")["cases"]
    for k in ids:
        if len(list((job / k / "rgbd").glob("*.npz"))) < 2:
            raise ValueError(f"Missing measured RGB/depth sequence for {k}")
    return job, rows


def run(stage, condition):
    mode = condition.split("-")[-1]
    panels = {engine: panel_data(stage, engine, condition) for engine in ("gazebo", "isaac")}
    pick = panels["gazebo"][2]
    base = CACHE / stage / condition
    root = base / "service"
    py = Path.home() / "Documents/swarm-native-dev-f01273d7/policy/venv/Scripts/python.exe"
    env = {**os.environ, "PYTHONPATH": str(REPO), "PYTHONDONTWRITEBYTECODE": "1"}
    source = "original" if condition.startswith("qwen-") else "shared"
    if condition.startswith("new-"):
        source = str(CACHE / "adopted-checkpoint")
        checked(Path(source) / "adapter_model.safetensors", pick["adapter_sha256"])
    root.mkdir(exist_ok=True, parents=True)
    number = 1
    while (root / f"attempt-{number}").exists():
        number += 1
    output = root / f"attempt-{number}"
    command = [str(py), "-u", "-m", "swarm_telepathy.unaided_serve", "--carrier", source, "--output", str(output)]
    if condition.startswith("new-"):
        command.extend(["--adapter-sha256", pick["adapter_sha256"]])
    with (root / f"server-{number}.log").open("wb") as stream:
        server = subprocess.Popen(command, env=env, cwd=REPO, stdout=stream, stderr=subprocess.STDOUT)
        try:
            for _ in range(600):
                if server.poll() is not None:
                    raise RuntimeError(f"Policy server stopped, see {root}")
                if (output / "runtime.json").exists():
                    try:
                        with urlopen("http://127.0.0.1:18637/health", timeout=1) as src:
                            if json.load(src)["policy_sha256"] == read(output / "runtime.json")["policy_sha256"]:
                                break
                    except OSError:
                        pass
                time.sleep(1)
            else:
                raise TimeoutError("Local policy did not become ready")
            for eng, (cases, meta, _) in panels.items():
                target = base / eng
                if (target / "receipt.json").exists():
                    continue
                started = time.monotonic()
                records = []
                for pos in range(0, len(cases), 4):
                    subset = cases[pos : pos + 4]
                    group = target / "verified" / f"group-{1 + pos // 4:02d}"
                    prepare(group, subset, mode, (output / "grid-policy-identity.json").read_bytes())
                    job, rows = physical(group, eng, env)
                    checks = audit_group(group, eng, condition, read(output / "runtime.json"), rows)
                    records.extend({**r, "job": job.relative_to(target).as_posix()} for r in checks)
                    print(stage, condition, eng, len(records), "/", len(cases), flush=True)  # noqa: T201
                write_once(
                    target / "receipt.json",
                    encoded(
                        {
                            "stage": stage,
                            "condition": condition,
                            "engine": eng,
                            "roster_sha256": meta["sha256"],
                            "policy_sha256": read(output / "runtime.json")["policy_sha256"],
                            "seconds": time.monotonic() - started,
                            "cases": records,
                        }
                    ),
                )
        finally:
            server.terminate()
            server.wait(timeout=45)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("development", "blind"))
    parser.add_argument("condition")
    a = parser.parse_args()
    run(a.stage, a.condition)
