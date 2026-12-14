"""Materialize and run the registered native development controls, one world per job."""

import argparse
import hashlib
import json
import os
import subprocess
import sys
import zipfile
from textwrap import indent

from swarm_telepathy.unaided_registration import encoded, write_once

from .control_grid import JOBS, native_case
from .prepare import HERE, REPO, replace
from .survey import CACHE, RESULT

OLD = REPO / "swarm_telepathy/results/recovery-pair-v1/native-evidence.zip"
SENSOR = '<sensor name="mast_lidar" type="lidar"><pose>0 0 -.19 0 0 0</pose><topic>/{tag}_scout/lidar</topic><update_rate>500</update_rate><always_on>true</always_on><ray><scan><horizontal><samples>181</samples><resolution>1</resolution><min_angle>-3.14159265</min_angle><max_angle>3.14159265</max_angle></horizontal></scan><range><min>.08</min><max>5.50</max><resolution>.001</resolution></range></ray></sensor>'


def hook(name, spaces):
    return indent((HERE / name).read_text().rstrip(), " " * spaces) + "\n"


def between(s, start, end, insert):
    i = s.index(start)
    j = s.index(end, i)
    return s[:i] + insert + s[j:]


def gazebo(name, s):
    if name == "gazebo/world_build.py":
        old = 'box(tag+"_scout",f"{mx} {my} {s[\'beacon_center_z_m\']+.19}",".10 .10 .08",False,s["base_heading"])'
        return replace(s, old, old + '.replace("</link>",f\'' + SENSOR + "</link>')")
    if name != "gazebo/capture.py":
        return s
    s = replace(s, "variant=ROOT.parents[3].name", 'variant="verified"')
    s = replace(
        s,
        "        for part in ('carrier','payload'):",
        """        node.subscribe(LaserScan,f"/{tag}_scout/lidar",lambda msg,r=r:r.update(mast_scan=msg))
        for part in ('carrier','payload'):""",
    )
    s = between(s, "    def bearing_scan(r,phase):", "    def gate_scan", hook("scout_ray.py.in", 4) + "\n")
    s = s.replace(
        '                assert r["new_scout"]["bearing"]==COMPASS[r["settings"]["target_direction"]]',
        '                assert r["new_scout"]["kind"]=="arrival"',
    ).replace('                assert r["old_scout"]["bearing"]!=r["new_scout"]["bearing"]', "")
    s = replace(
        s,
        "                for frame,answer in reports:",
        """                if CASE in {"stale","long"}:
                    reports=[(old,old["bearing"])]*2
                for frame,answer in reports:""",
    )
    s = replace(
        s, '                action="JADE"', "                # The carrier receives the actual explorer decision."
    )
    s = s.replace('"kind":"forced_dispatch"', '"kind":"initial_dispatch"')
    s = between(
        s,
        '        if ROOT.parents[2].name=="recheck"',
        "        goal=reply if reply",
        hook("gazebo_exchange.py.in", 8),
    )
    s = replace(
        s,
        '            text=verify_question(text,r["model_bay"])',
        '            text=radio_text(cfg,packets,r["model_bay"])',
    )
    s = replace(
        s,
        '        if role=="explorer" and r.get("rechecking"):',
        """        if role=="explorer" and CASE!="ordinary":
            text=radio_text(cfg,packets)
            ids=[r["old_scout"]["frame_id"]] if CASE in {"long","stale"} else ids
            if r.get("rechecking"): ids=ids+[frame["frame_id"]]
        if role=="scout" and r.get("rechecking"):
            req["decision_id"] += "-retake"
        if role=="explorer" and r.get("rechecking"):""",
    )
    return replace(s, 'if role=="explorer" else role', 'if role in {"scout","explorer"} else role')


def isaac(name, s):
    if name == "isaac/source/physics.py":
        s = between(
            s, "    def receive_recheck(t,step):", "    def recover(t,step", hook("isaac_exchange.py.in", 4) + "\n"
        )
        s = replace(
            s,
            '        if DEST.parent.parent.name=="recheck" and len(rejected)<=2 and step+2<cfg["deadline_step"]:',
            """        if METHOD=="oneway":
            stop_or_retry(t,"wrong dock oneway",step)
            return
        if METHOD not in {"oneway","search"} and len(rejected)==1 and step+3<cfg["deadline_step"]:""",
        )
        return s
    if name == "isaac/run_native.py":
        return replace(
            s,
            '    if role=="explorer" and t.get("rechecking"):',
            """    if role=="scout" and t.get("rechecking"):
        stage += "-retake"
    if role=="explorer" and t.get("rechecking"):""",
        )
    if name != "isaac/source/policy.py":
        return s
    s = replace(s, "def reports(t,step):", "def read_scout(t,step,kind):")
    s = replace(
        s,
        'station_snapshot(t,"arrival",step,cfg["scout_heading"])',
        'station_snapshot(t,kind,step,cfg["scout_heading"])',
    )
    s = replace(
        s,
        '    text=(f"At acquisition tick',
        """    raw=obs["bearing_deg"]
    err=noise(cfg["seed"],1 if kind=="arrival" else None) if CASE=="conflict" else 0
    obs=dict(obs,bearing_deg=(raw+err+180)%360-180)
    emit("DATA_INSTRUMENT",dict(layout_id=s["map_id"],tick=step,frame=scan["id"],raw_deg=raw,input_deg=obs["bearing_deg"],error_deg=err))
    text=(f"At acquisition tick""",
    )
    s = replace(
        s,
        "    if report is None: return",
        """    return scan,report

def reports(t,step):
    s=t["scene"];cfg=s["settings"]
    scan,report=read_scout(t,step,"arrival")
    if report is None:return""",
    )
    s = replace(
        s,
        '    t["report_pair"]=(packets,old,scan,report)',
        """    if CASE in {"stale","long"}: packets=[(0,old["bearing"])]*2
    t["report_pair"]=(packets,old,scan,report)""",
    )
    s = replace(
        s,
        '    bay=decide(t,"explorer",text,step,[old["frame_id"],scan["id"]]',
        """    frame_ids=[old["frame_id"]] if CASE in {"stale","long"} else [old["frame_id"],scan["id"]]
    if CASE!="ordinary": text=radio_text(cfg,packets)
    bay=decide(t,"explorer",text,step,frame_ids""",
    )
    s = replace(s, '    t["report_frames"]=[old["frame_id"],scan["id"]]', '    t["report_frames"]=list(frame_ids)')
    s = replace(
        s,
        '    bay=wire(t,step,"dispatch","JADE")',
        '    t["original_explorer_action"]=bay\n    bay=wire(t,step,"dispatch",bay)',
    )
    return s.replace('kind="forced_dispatch"', 'kind="initial_dispatch"')


def materialize():
    reg = json.loads((RESULT / "controls-registration.json").read_bytes())
    assert (
        hashlib.sha256(OLD.read_bytes()).hexdigest()
        == "4371a57108432b2cfc32cc253ef1eb1c9fceefc6c0e4649f34154baba76380dc"
    )
    with zipfile.ZipFile(OLD) as z:
        prefix = "verified/search/"
        paths = [
            n[len(prefix) :]
            for n in z.namelist()
            if n.startswith(prefix) and n.endswith(".py") and "/learned_team/" not in n
        ]
        for kind, arms in JOBS.items():
            case = native_case(kind)
            assert reg["native"][kind] == dict(case=case, arms=list(arms))
            for arm in arms:
                d = CACHE / "native" / kind / arm
                raw = encoded([case])
                write_once(d / "cases.json", raw)
                write_once(d / "case-registration.json", encoded(dict(sha256=hashlib.sha256(raw).hexdigest())))
                write_once(d / "policy/grid-policy-identity.json", z.read("policy/grid-policy-identity.json"))
                for rel in paths:
                    s = z.read(prefix + rel).decode().replace("\r\n", "\n")
                    s = isaac(rel, gazebo(rel, s))
                    if rel == "gazebo/capture.py" and kind != "ordinary":
                        s = s.replace('radio_text=" | ".join', 'radio_summary=" | ".join').replace(
                            "{radio_text}.", "{radio_summary}."
                        )
                    if rel in {"gazebo/capture.py", "isaac/run_native.py"}:
                        start = "from swarm_telepathy.recovery_pair.controller import"
                        s = replace(
                            s,
                            start,
                            f"from swarm_telepathy.recovery_pair.signals import noise, radio_text\nCASE={kind!r}\nMETHOD={arm!r}\n"
                            + start,
                        )
                    compile(s, rel, "exec")
                    dest = d / rel
                    if dest.exists() and dest.read_bytes() != s.encode():
                        if (d / rel.split("/")[0] / "finished.json").exists():
                            raise ValueError(f"Refusing to alter a completed native runner: {dest}")
                        previous = dest.read_bytes()
                        saved = CACHE / "prior-source" / hashlib.sha256(previous).hexdigest() / rel
                        write_once(saved, previous)
                        dest.write_bytes(s.encode())
                    else:
                        write_once(dest, s.encode())
    print("Materialized all native controls", flush=True)


def run(engine):
    assert (RESULT / "tooling-grid.json").exists(), "Run matched grid tooling cases first"
    for kind, arms in JOBS.items():
        for arm in arms:
            d = CACHE / "native" / kind / arm / engine
            ok = d / "finished.json"
            if ok.exists():
                continue
            base_env = dict(os.environ, PYTHONPATH=str(REPO), PYTHONDONTWRITEBYTECODE="1")
            # Preserve every incomplete attempt and never pool retries.
            attempts = sorted(d.glob("launch-*.log"))
            n = len(attempts) + 1
            env = dict(base_env, SWARM_NATIVE_ARM="learned_team", SWARM_NATIVE_OUTPUT=str(d / f"attempt-{n:02d}"))
            cmd = (
                [sys.executable, str(d / "run_native.py"), "learned_team", str(n)]
                if engine == "gazebo"
                else ["C:/isaacsim/python.bat", str(d / "run_native.py")]
            )
            with (d / f"launch-{n:02d}.log").open("xb") as out:
                print(engine, kind, arm, n, flush=True)
                ret = subprocess.run(
                    cmd,
                    cwd=REPO if engine == "gazebo" else "C:/isaacsim",
                    env=env,
                    stdout=out,
                    stderr=subprocess.STDOUT,
                )
            if ret.returncode:
                raise RuntimeError(f"Native {kind}/{arm}/{engine} attempt {n} failed with {ret.returncode}")
            write_once(ok, encoded(dict(attempt=n)))
    print("Finished", engine, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("task", choices=["prepare", "gazebo", "isaac"])
    a = p.parse_args()
    materialize() if a.task == "prepare" else run(a.task)
