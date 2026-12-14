"""Read sealed study progress without launching workers, fitting or changing evidence."""

import json
from collections import Counter

from ..common import LOCAL as BASE
from ..common import P
from ..router import connect
from ..score import ARMS
from ..tasks import result, tests
from . import LOCAL, SEAL
from .seal import require_seal, sha


def status():
    seal = sha(SEAL)
    require_seal(seal)
    counts = {}
    for arm in ARMS:
        complete = Counter()
        for split, name in tests():
            if result(arm, split, name).exists():
                complete[split] += P["rosters"][split][1]
        counts[arm] = sum(complete.values())
    gpu = LOCAL / "gpu" / seal
    if (gpu / "events.jsonl").exists():
        event = json.loads((gpu / "events.jsonl").read_text().splitlines()[-1])
        latest = event["step"]
    else:
        latest = "awaiting GPU verification"
    log = BASE / "a3-gpu.log"
    line = (
        log.read_text(encoding="utf-8", errors="replace").splitlines()[-1]
        if log.exists() and log.stat().st_size
        else ""
    )
    with connect() as db:
        calls = db.execute(
            "select arm,status,count(*) from calls where arm in ('large_a','large_b') group by arm,status"
        ).fetchall()
        bill = db.execute("select amount from tally where id=1").fetchone()[0]
    return {
        "missions_recorded_out_of_9600": counts,
        "gpu": latest,
        "last_line": line,
        "hosted_calls": calls,
        "cumulative_usd_with_reservations": round(bill, 6),
    }


if __name__ == "__main__":
    print(json.dumps(status(), indent=2))  # noqa: T201
