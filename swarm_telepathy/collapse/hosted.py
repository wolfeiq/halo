"""Live B5 decision rollouts. Incomplete API missions remain unscored."""

import concurrent.futures
import json
import sys
import threading

from .a3 import OUT
from .a3.seal import load, require_seal
from .common import save_rows
from .router import call, setup, summary
from .seal import episode
from .tasks import SYSTEM, archive, prompt, result, row, tests


def one(job):
    stop, arm, header, t = job
    e = episode(header, t)
    trace = []
    requests = []
    while not e.reason:
        if stop.is_set():
            return None
        try:
            cid, reply = call(arm, SYSTEM, prompt(e.view()), [t["id"], e.steps, arm])
        except RuntimeError as err:
            if "Transient retry" not in str(err):
                stop.set()
            return {"mission": t["id"], "requests": requests, "actions": trace, "incomplete": str(err)}
        try:
            act = json.loads(reply)
        except (ValueError, TypeError):
            act = None
        e.step(act)
        trace.append(act)
        requests.append(cid)
    return row(e, trace, requests)


def run(seal_sha, arms=("large_a", "large_b")):
    if not arms or not set(arms) <= {"large_a", "large_b"}:
        raise ValueError("Unregistered B5 arm")
    seal = require_seal(seal_sha)
    setup()
    stops = {arm: threading.Event() for arm in arms}
    with concurrent.futures.ThreadPoolExecutor(max_workers=12) as pool:
        for split, name in tests():
            header, tasks = load(split, name, seal)
            if all(stop.is_set() for stop in stops.values()):
                break
            for arm, stop in stops.items():
                target = "B5-" + arm
                if stop.is_set() or result(target, split, name).exists():
                    continue
                jobs = [(stop, arm, header, t) for t in tasks]
                # Detect endpoint incompatibilities without dispatching a whole site.
                first = one(jobs[0])
                records = [first, *pool.map(one, jobs[1:])]
                missing = [v for v in records if v and "incomplete" in v]
                if missing:
                    dest = OUT / "incomplete" / target / split / (name + ".jsonl.gz")
                    if dest.exists() and arm == "large_a":
                        dest = dest.with_name(name + ".mandatory-reasoning.jsonl.gz")
                    save_rows(dest, (v for v in records if v))
                    print(arm, split, name, "missing", len(missing), missing[0]["incomplete"], flush=True)  # noqa: T201
                    if "ceiling" in missing[0]["incomplete"] or "402" in missing[0]["incomplete"]:
                        for event in stops.values():
                            event.set()
                else:
                    archive(target, split, name, records)
                print(arm, split, name, "accounted", summary(), flush=True)  # noqa: T201


if __name__ == "__main__":
    run(sys.argv[1], sys.argv[2:] or ("large_a", "large_b"))
