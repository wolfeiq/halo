"""Materialize native study runners from the locked assisted sources and run the learned-policy smoke checks."""

import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import urlopen

from .unaided_registration import PROTOCOL, checked, digest, encoded, read, write_once

REPO = Path(__file__).resolve().parents[1]
CACHE = REPO/".cache/unaided-navigation-v1"
STUDY = REPO/"swarm_telepathy/results/unaided-navigation-v1"
PREVIOUS = REPO/".cache/native-dev/confirmation-f01273d7"
MODEL = REPO/".cache/native-dev/blind-cf0s3-f01273d7/policy"


def substitute(data, old, new):
    if data.count(old) != 1:
        raise ValueError(f"Runner version mismatch at {old!r}")
    return data.replace(old,new)


def prepare(directory,cases,mode,policy_identity=None):
    reg=read(PREVIOUS/"preregistration.json")
    for rel,h in reg["source_sha256"].items():
        data=checked(PREVIOUS/"candidate"/rel,h)
        if rel=="policy/grid-policy-identity.json" and policy_identity is not None:
            data=policy_identity
        if cases[0]["split"]=="test" and rel in ("verify_results.py","isaac/run_native.py"):
            data=substitute(data,b'== "development"',b'== "test"')
        if mode=="ceiling":
            write_once(directory/rel,data)
            continue
        if rel in ("gazebo/capture.py","isaac/source/policy.py"):
            data=data.replace(b"\r\n",b"\n")
        if rel=="native_carrier.py":
            continue
        if rel=="native_prompt.py":
            data=(f"from functools import partial\nfrom swarm_telepathy.unaided_controller import prepare_turn as _prepare\nprepare_turn = partial(_prepare, mode={mode!r})\n").encode()
        elif rel=="gazebo/capture.py":
            data=substitute(data,b'expected=route(r["current"],r["cell"],goal)',b'expected=None')
            data=substitute(data,b'            expected=expected[0] if expected else None\n',b'')
        elif rel=="isaac/source/policy.py":
            data=substitute(data,b'    fresh=route(t["current"],t["cell"],goal)\n',b'')
            data=substitute(data,b'fresh[0] if fresh else None',b'None')
        write_once(directory/rel,data)
    b=encoded(cases)
    write_once(directory/"cases.json",b)
    write_once(directory/"case-registration.json",encoded({"sha256":digest(b),"ids":[r["case_id"] for r in cases]}))


def run_logged(args,log,env,cwd=None):
    if log.exists():
        raise FileExistsError(log)
    with log.open("wb") as stream:
        status=subprocess.run(args,stdout=stream,stderr=subprocess.STDOUT,cwd=cwd,env=env)
    if status.returncode:
        raise RuntimeError(f"Command exited {status.returncode}: {log}")


def smoke(root):
    if root.exists():
        raise FileExistsError(f"Use a fresh attempt directory; retained {root}")
    checked(STUDY/"protocol-unaided-v1.json",PROTOCOL)
    reg=read(STUDY/"roster-registration.json")
    rows=[json.loads(line) for line in checked(CACHE/"open/smoke.jsonl",reg["rosters"]["smoke"]["sha256"]).splitlines()]
    policy=root/"policy"
    model_lock=read(REPO/"swarm_telepathy/results/native-development-f01273d7/blind-cf0s3/final-system-lock.json")
    for n in ("serve.py","grid-policy-identity.json","regression-turns.json"):
        write_once(policy/n,checked(MODEL/n,model_lock["sources"]["policy/"+n]))
    for mode,case in zip(("raw","mask","guard"),rows,strict=True):
        prepare(root/"verified"/mode,[case],mode)
    pid=root/"policy.pid"
    py=Path.home()/"Documents/swarm-native-dev-f01273d7/policy/venv/Scripts/python.exe"
    env={**os.environ,"PYTHONPATH":str(REPO),"PYTHONDONTWRITEBYTECODE":"1"}
    with (policy/"server.log").open("wb") as logfile:
        server=subprocess.Popen([str(py),"-u",str(policy/"serve.py"),"--gpu-layers","16"],env=env,stdout=logfile,stderr=subprocess.STDOUT)
        pid.write_text(str(server.pid))
        try:
            for _ in range(300):
                if server.poll() is not None:
                    raise RuntimeError(f"Inference exited: {policy/'server.log'}")
                try:
                    with urlopen("http://127.0.0.1:18637/health",timeout=1) as response:
                        if json.load(response)["policy_sha256"]!=model_lock["policy_sha256"] or not (policy/"runtime.json").exists():
                            raise ValueError("Unexpected policy listening on loopback")
                    break
                except OSError:
                    time.sleep(1)
            else:
                raise TimeoutError("Inference readiness timeout")
            for eng in ("gazebo","isaac"):
                for mode in ("raw","mask","guard"):
                    group=root/"verified"/mode
                    d=group/eng
                    env.update(SWARM_NATIVE_ARM="learned_team",SWARM_NATIVE_OUTPUT=str(d/"learned_team"))
                    if eng=="gazebo":
                        run_logged([sys.executable,str(d/"run_native.py"),"learned_team","1"],d/"smoke.log",env)
                        run_logged([sys.executable,str(d/"certify.py"),str(d/"learned_team/attempt-01")],d/"certify.log",env)
                    else:
                        run_logged(["C:/isaacsim/python.bat",str(d/"run_native.py")],d/"smoke.log",env,"C:/isaacsim")
                        run_logged([sys.executable,str(d/"audit_native.py"),"learned_team"],d/"certify.log",env)
                    print(eng,mode,"completed",flush=True)  # noqa: T201
        finally:
            server.terminate()
            server.wait(timeout=45)


if __name__=="__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke-attempt",required=True,type=int)
    args=parser.parse_args()
    smoke(CACHE/f"smoke-attempt-{args.smoke_attempt:02d}")
