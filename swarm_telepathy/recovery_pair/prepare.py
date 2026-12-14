"""Materialize the registered, single-layout native recovery smoke from the locked runners."""

import argparse
import hashlib
import json
from pathlib import Path
from textwrap import indent

from swarm_telepathy.unaided_registration import checked, encoded, history, variants, write_once

REPO = Path(__file__).resolve().parents[2]
ROOT = REPO / ".cache/recovery-pair-v1"
BASE = REPO / ".cache/native-dev/confirmation-f01273d7"
HERE = Path(__file__).parent
LAYOUT = "delivery-642121225"
WRONG = "JADE"


def layout():
    # The border alcove distinguishes this tooling fixture from every geometry
    # the sealed 9x9 generator can emit, even under rotations and reflections.
    grid = [
        "####.####",
        "#..#...##",
        "#.....#.#",
        "#.#...#.#",
        "#.......#",
        "#...#...#",
        "#.......#",
        "##.#....#",
        "#########",
    ]
    bays = dict(
        zip(
            ("NORTH", "EAST", "SOUTH", "WEST"),
            (
                {"bay": "AMBER", "cell": [2, 3]},
                {"bay": "COBALT", "cell": [4, 7]},
                {"bay": "IVORY", "cell": [6, 3]},
                {"bay": "JADE", "cell": [4, 2]},
            ),
            strict=True,
        )
    )
    settings = dict(
        anchor=[4, 4],
        base_heading=0,
        turn_clockwise_quarters=1,
        scout_heading=1,
        explorer_heading=0,
        target_direction=1,
        first_dir=0,
        bays=bays,
        changed=False,
        gate_height_m=0.80,
        gate_sensor_z_m=1.32,
        gate_state="OPEN",
        beacon_center_z_m=1.64,
        deadline_step=405,
        move_budget=36,
        geometry_id=LAYOUT,
        split="development",
        seed=642121225,
        wall_heights_m={f"{r},{c}": 0.8 for r, row in enumerate(grid) for c, v in enumerate(row) if v == "#"},
    )
    return dict(
        case_id=LAYOUT,
        geometry_id=LAYOUT,
        seed=settings["seed"],
        split="development",
        settings=settings,
        map_row=dict(map_id=LAYOUT, prior=grid, start=[4, 3], update=[3, 5]),
    )


def replace(text, old, new):
    if text.count(old) != 1:
        raise ValueError(f"Native source drift at {old!r}")
    return text.replace(old, new)


def inside(name, spaces):
    return indent((HERE / name).read_text(encoding="utf-8").rstrip(), " " * spaces)


def gazebo(rel, s):
    if rel == "gazebo/world_build.py":
        s = replace(s, '".18 .18 .26",False)', '".18 .18 .26",True)')
        return replace(
            s, "<max_angle>.78539816</max_angle></vertical>", "<max_angle>1.57079632679</max_angle></vertical>"
        )
    if rel != "gazebo/capture.py":
        return s
    s = replace(
        s,
        "from geometry import advance",
        "from swarm_telepathy.recovery_pair.controller import search, verify_question, wire\nfrom geometry import advance",
    )
    s = replace(
        s,
        "    def recv_radio(msg):"
        + s.split("    def recv_radio(msg):", 1)[1].split("    node.subscribe(StringMsg", 1)[0],
        "    received_wire=[]\n    def recv_radio(msg):\n        received_wire.append(msg.data)\n\n",
    )
    s = replace(
        s,
        "lambda msg, r=r: log_scan(ROOT, r, msg)",
        "lambda msg, r=r: (log_scan(ROOT, r, msg), r.update(last_lidar=msg))",
    )
    l = s.index("    def send(r,frame,role,body):")
    h = s.index("    def prompt(role,text):", l)
    s = s[:l] + inside("gazebo_hooks.py.in", 4) + "\n\n" + s[h:]
    s = replace(
        s,
        '        req["raw_messages"]=prompt(role,text)',
        """        if role=="explorer" and r.get("rechecking"):
            text=verify_question(text,r["model_bay"])
            req["decision_id"] += "-recheck-"+str(len(r["rejected"]))
        req["raw_messages"]=prompt(role,text)""",
    )
    s = replace(
        s,
        "            stage=role\n",
        """            stage=items[0][1]["decision_id"] if role=="explorer" else role
""",
    )
    s = replace(
        s,
        "            detected=abs(beacon[0]-x)<=.09 and abs(beacon[1]-y)<=.09",
        """            detected,ray=dock_ray(r,target)
            t,poses,_=latest
            cargo=poses[r["payload"]]
            if tick(r)>=r["settings"]["deadline_step"]:
                fail(r,"physical_deadline")
                return""",
    )
    s = replace(s, 'r["episode_id"]+"-carrier-dock"', 'r["episode_id"]+"-carrier-dock-"+r["model_bay"]')
    s = replace(s, '"receiver_marker_detected":detected,', '"upward_lidar":ray,"receiver_marker_detected":detected,')
    s = replace(s, '                fail(r,"wrong_dock_no_active_marker")', "                recover(r,frame)")
    s = replace(
        s,
        "            resting=step(ns(.20))",
        """            resting=step(ns(.20))
            # Start on a published physical pose, so both timestamped radio
            # histories describe an acquisition at the first mission tick.
            for _ in range(80):
                time.sleep(.025)
                if latest[0]==clk[0]:
                    break
                resting=step(DT)
            else:
                raise RuntimeError("Could not synchronize startup pose and physics clock")""",
    )
    s = replace(
        s,
        '                r["model_bay"]=action',
        """                r["original_explorer_action"]=action
                action="JADE"
                r["model_bay"]=action""",
    )
    s = replace(
        s,
        '                send(r,r["gate_report"],"explorer",{"station":action,"registered_cell":r["requested_goal"],"gate_state":r["gate_report"]["state"]})',
        """                send(r,r["gate_report"],"explorer",{"station":action})
                emit("RECOVERY",{"kind":"forced_dispatch","tick":tick(r),"sent_by_explorer":r["original_explorer_action"],"received":action})""",
    )
    return s


def isaac(rel, s):
    if rel == "isaac/source/policy.py":
        split_at = '    emit("DATA_PACKET",'
        s = replace(
            s,
            split_at,
            """    t["report_pair"]=(packets,old,scan,report)
    acquired,value=packets[0]
    wire(t,step,"bearing",value,acquired)
    t["phase"]="radio_second_bearing"

def decode_reports(t,step):
    s=t["scene"];cfg=s["settings"];head=cfg["explorer_heading"]
    _,old,scan,report=t["report_pair"]
    packets=[(v["acquisition_tick"],v["value"]) for v in t["wire"] if v["kind"]=="bearing"]
    emit("DATA_PACKET",""",
        )
        s = replace(
            s,
            "    if bay is None:return",
            """    if bay is None:return
    t["explorer_text"]=text
    t["report_frames"]=[old["frame_id"],scan["id"]]
    original=bay
    bay=wire(t,step,"dispatch","JADE")
    emit("DATA_RECOVERY",dict(kind="forced_dispatch",tick=step,sent_by_explorer=original,received=bay,layout_id=s["map_id"]))""",
        )
        return replace(
            s, 't["requested_bay"]=bay;t["phase"]="next"', 't["requested_bay"]=bay;t["phase"]="first_dispatch_arrives"'
        )
    if rel == "isaac/run_native.py":
        s = replace(
            s,
            "from native_prompt import prepare_turn",
            "from native_prompt import prepare_turn\nfrom swarm_telepathy.recovery_pair.controller import search, verify_question, wire",
        )
        return replace(
            s,
            '    record = {"id":',
            """    if role=="explorer" and t.get("rechecking"):
        stage += "-recheck-"+str(len(t["rejected"]))
    record = {"id":""",
        )
    if rel != "isaac/source/physics.py":
        return s
    s = replace(
        s,
        "    from native_sensors import ReviewSensors",
        inside("isaac_hooks.py.in", 4) + "\n\n    from native_sensors import ReviewSensors",
    )
    s = replace(
        s,
        '            elif phase=="next":',
        """            elif phase=="radio_second_bearing":
                acquired,value=t["report_pair"][0][1]
                wire(t,step,"bearing",value,acquired)
                t["phase"]="radio_translate"
            elif phase=="radio_translate":
                decode_reports(t,step)
            elif phase=="first_dispatch_arrives":
                t["phase"]="next"
            elif phase=="radio_wait":
                steer(t["arm"],xy(t,t["cell"])+[.49],1.2,3)
                if step>=t["wake"]:
                    receive_recheck(t,step)
            elif phase=="dock_inspection":
                steer(t["arm"],xy(t,t["cell"])+[.49],1.2,3)
                if step>=t["wake"]:
                    t["inspection_complete"]=True
                    t["phase"]="next"
            elif phase=="next":""",
    )
    s = replace(
        s,
        "                if at_dock:\n                    dock=",
        """                if at_dock and not t.pop("inspection_complete",False):
                    t["phase"]="dock_inspection"
                    t["wake"]=step+8
                    continue
                if at_dock:
                    dock=""",
    )
    # No continue above may bypass a deadline check or a physics step for other scenes.
    s = replace(
        s,
        'if at_dock and not t.pop("inspection_complete",False):',
        'if at_dock and step + 9 < s["settings"]["deadline_step"] and not t.pop("inspection_complete",False):',
    )
    s = replace(
        s, "                    stop_or_retry(t,reason,step)", '                    recover(t,step,dock["id"],uplink)'
    )
    return s


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--register", action="store_true")
    args = parser.parse_args()
    c = layout()
    raw = encoded([c])
    if args.register:
        seen, native, seeds = history(REPO, REPO / ".cache/native-dev")
        flat, sym = variants(c)
        if set(flat) & seen or set(sym) & native or c["seed"] in seeds:
            raise ValueError("Historical collision")
        open_rosters = list((REPO / ".cache/unaided-navigation-v1/open").glob("*.jsonl"))
        if not open_rosters:
            raise FileNotFoundError("The historical open roster files are required to register this layout")
        for p in open_rosters:
            for line in p.read_bytes().splitlines():
                row = json.loads(line)
                if set(flat) & set(row["footprints"]) or set(sym) & set(row.get("native_footprints", [])):
                    raise ValueError(f"Open roster collision in {p.name}")
        assert c["map_row"]["prior"][0][4] == "." and c["map_row"]["update"][0] != 0
        write_once(ROOT / "fixture.json", raw)
        write_once(
            ROOT / "registration.json",
            encoded(
                dict(
                    layout=LAYOUT,
                    sha256=hashlib.sha256(raw).hexdigest(),
                    flat=flat,
                    native=sym,
                    historical_counts=[len(seen), len(native), len(seeds)],
                    sealed_files_opened=0,
                    sealed_exclusion="All new blind generator layouts have all-wall borders. Both states of this tooling map have a walkable border alcove.",
                    arms=["search", "recheck"],
                    engines=["gazebo", "isaac"],
                    initial_fault="JADE",
                    deadline_ticks=405,
                    condition="F forced initial dispatch, constructed tooling demonstration",
                    inspection_ticks=9,
                    prefix_checks="same dispatch, pickup, actions and map up to first rejection; same within-engine rejection cell, time within 2 ticks, payload pose within 0.04 m",
                    search_prior="uniform over the remaining docks",
                    wire_bytes=256,
                    wire_frame_bytes=64,
                )
            ),
        )
    if (ROOT / "fixture.json").read_bytes() != raw:
        raise ValueError("Unregistered layout")
    reg = json.loads((BASE / "preregistration.json").read_bytes())
    for arm in ("search", "recheck"):
        directory = ROOT / "verified" / arm
        for rel, sha in reg["source_sha256"].items():
            data = checked(BASE / "candidate" / rel, sha)
            if rel.startswith(("isaac/", "gazebo/")) and rel.endswith(".py"):
                source = data.decode("utf-8").replace("\r\n", "\n")
                data = isaac(rel, gazebo(rel, source)).encode()
            # Runner sources can be rematerialized only before a new attempt.
            dest = directory / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            if not dest.exists() or dest.read_bytes() != data:
                dest.write_bytes(data)
        write_once(directory / "cases.json", raw)
        write_once(directory / "case-registration.json", encoded(dict(sha256=hashlib.sha256(raw).hexdigest())))
    print("Prepared", ROOT, flush=True)


if __name__ == "__main__":
    main()
