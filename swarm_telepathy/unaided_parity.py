"""Replay smoke actions on the matched grid state and compare serialized carrier prompts to the native stream."""

import argparse
import difflib
import json
import re
from pathlib import Path

from .delivery_env import DeliveryEnv
from .unaided_controller import move_menu
from .unaided_registration import PROTOCOL, digest, encoded, read, write_once


def events(group,engine):
    if engine=="gazebo":
        folder=group/engine/"learned_team/attempt-01"
        log=(folder/"native.log").read_bytes().splitlines()
        return [json.loads(row[12:]) for row in log if row.startswith(b"V4_DISPATCH ")]
    case=read(group/"cases.json")[0]
    p=group/"isaac/learned_team"/case["case_id"]/"decision.jsonl"
    return [json.loads(line) for line in p.read_bytes().splitlines()]


def prove(group,engine,mode):
    case=read(group/"cases.json")[0]
    env=DeliveryEnv(case["map_row"],case["settings"],prompt_version="v3")
    visits=[env.cell]
    checked=[]
    for event in events(group,engine):
        role=event["role"]
        if role!=env.role or env.done:
            raise ValueError(f"{engine} action sequence diverged")
        if role=="carrier":
            native=event["messages"]
            text=native[1]["content"]
            m=re.search(r"downward range (-?[\d.]+) m; measured surface height (-?[\d.]+) m",text)
            clock=re.search(r"Physics clock (\d+), deadline tick (\d+)",text)
            if int(clock[2])!=env.deadline:
                raise ValueError("Native deadline differs from matched grid")
            env.tick=int(clock[1])
            env._gate_range,env._gate_height=map(float,m.groups())
            if env._feedback:
                measured=re.search(r"Previous attempt: [^\n]+?, surface height (-?[\d.]+) m\.",text)
                if not measured:
                    raise ValueError("Native previous-move observation incomplete")
                env._feedback=re.sub(r"surface height -?[\d.]+ m\.",f"surface height {measured[1]} m.",env._feedback)
            grid=env.observe()
            if grid["messages"]!=native:
                diff=list(difflib.unified_diff(grid["messages"][1]["content"].splitlines(),text.splitlines(),n=0))
                raise ValueError(f"{engine} {mode} turn {env.moves+1} prompt differs: {diff[:7]}")
            req=event["request"] if engine=="gazebo" else event
            expected,_=move_menu(mode,grid,visits)
            if list(expected)!=req["allowed_actions"] or event["action"] not in expected:
                raise ValueError("Live carrier action or menu differs from unaided grid")
            if event["reference_given_input"] is not None:
                raise ValueError("Unexpected planner reference during native carrier turn")
            checked.append(digest(encoded(native)))
        before=env.cell
        env.step(event["action"])
        if env.cell!=before:
            visits.append(env.cell)
    if not checked:
        raise ValueError("Smoke produced no carrier turns")
    return {"engine":engine,"mode":mode,"case_id":case["case_id"],"turns":len(checked),"matched_prompt_hashes":checked}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt",type=Path)
    parser.add_argument("receipt",type=Path)
    args=parser.parse_args()
    rows=[prove(args.attempt/"verified"/mode,engine,mode) for engine in ("gazebo","isaac") for mode in ("raw","mask","guard")]
    write_once(args.receipt,encoded({"protocol_sha256":PROTOCOL,"verified_missions":len(rows),"mismatches":0,
        "compared":"Full system and user message bytes from the grid renderer. Replayed native actions and explicit clock, range and surface-height values from live sensors. Checked map rows, prior refusals, adjacency, visits, eligible actions and absence of carrier planner reference independently on every turn.",
        "environment_differences":"The native physics clock and sensor heights can differ numerically from the idealized grid. Supplied their measured values to the grid renderer at comparison time.","missions":rows}))
    print(f"Verified {sum(row['turns'] for row in rows)} carrier turns in six native smoke missions.")  # noqa: T201


if __name__=="__main__":
    main()
