"""Audit hosted calls, stage actual training telemetry and hash completed evidence."""

import json
from collections import Counter

from ..common import P, encoded, rows, save_rows, write, write_once
from ..router import LIMIT, ROUTES, connect
from ..tasks import result, tests
from . import LOCAL, OUT
from .seal import require_seal, sha


def hosted(arm):
    if arm not in ("large_a", "large_b"):
        raise ValueError("Unknown arm")
    totals = Counter()
    status = Counter()
    requests = {}
    root = OUT / "hosted" / arm
    cost = 0.0
    batch = []
    index = 0
    slug, tag, quant, *_ = ROUTES[arm]
    with connect() as db:
        for i, cid, body, code, bill, raw, beg, end in db.execute(
            "SELECT rowid,id,body,status,cost,raw,started,ended FROM calls WHERE arm=? ORDER BY rowid", (arm,)
        ):
            if not end or not code:
                raise RuntimeError("Calls still pending")
            request = json.loads(body)
            response = json.loads(raw)
            assert request["model"] == slug and not request["provider"]["allow_fallbacks"]
            assert request["provider"]["only"] == [tag] and request["provider"]["quantizations"] == [quant]
            assert request["temperature"] == 0 and request["max_tokens"] == 512
            cost += bill
            status[code] += 1
            if code == 200:
                assert response["provider"].lower().replace(" ", "-") == tag.split("/")[0]
                choice = response["choices"][0]
                totals[choice["finish_reason"]] += 1
                reply = choice["message"].get("content") or ""
                try:
                    action = json.loads(reply)
                except (ValueError, TypeError):
                    action = None
                requests[cid] = action
                outcome = {
                    "content": reply,
                    "finish": choice["finish_reason"],
                    "provider": response["provider"],
                    "model": response["model"],
                    "usage": response["usage"],
                }
            else:
                outcome = {"message": response.get("error", {}).get("message", "request failed")}
            batch.append(
                {
                    "row": i,
                    "id": cid,
                    "request": request,
                    "response": outcome,
                    "status": code,
                    "cost_or_reserve": bill,
                    "started": beg,
                    "ended": end,
                }
            )
            if len(batch) == 500:
                save_rows(root / f"calls-{index:03d}.jsonl.gz", batch)
                index += 1
                batch = []
        if batch:
            save_rows(root / f"calls-{index:03d}.jsonl.gz", batch)
        assert db.execute("select amount from tally where id=1").fetchone()[0] <= LIMIT
    accounted = set()
    missing = []
    for s, n in tests():
        p = result("B5-" + arm, s, n)
        if not p.exists():
            missing.append([s, n])
            continue
        for r in rows(p):
            for cid, a in zip(r["requests"], r["actions"], strict=True):
                assert requests[cid] == a and cid not in accounted
                accounted.add(cid)
    if not missing:
        assert len(requests) == len(accounted)
    write(
        root / "summary.json",
        {
            "arm": arm,
            "slug": slug,
            "provider": tag,
            "spent_usd": cost,
            "finish": totals,
            "status": status,
            "verified": len(accounted),
            "missing": missing,
        },
    )


def device(seal):
    root = LOCAL / "gpu" / seal
    for seed in P["seeds"]["training"]:
        data = json.loads((root / f"selected-{seed}.json").read_bytes())
        assert sha(root / data["file"]) == data["sha256"]
        write(OUT / "device" / f"selected-{seed}.json", data)
        write(OUT / "device" / f"validation-{seed}.json", json.loads((root / f"validation-{seed}.json").read_bytes()))
    for model in ("B4-base", "B4-C-F0-s3"):
        data = json.loads((root / (model + ".json")).read_bytes())
        assert data["loaded"] == P["freeze"]["revision"]
        assert data["adapter"] == (None if model == "B4-base" else P["freeze"]["adapter"])
        write(OUT / "device" / (model + ".json"), data)
    events = [json.loads(line) for line in (root / "events.jsonl").read_text().splitlines()]
    assert events[-1]["step"] == "complete" and all(e["seal"] == seal for e in events)
    write_once(OUT / "device" / "events.jsonl", b"".join(encoded(e) for e in events))


def finalize(seal):
    require_seal(seal)
    device(seal)
    for arm in ("large_a", "large_b"):
        hosted(arm)


def manifest():
    p = OUT / "MANIFEST.sha256"
    files = sorted(f for f in OUT.rglob("*") if f.is_file() and f != p)
    write_once(p, "".join(f"{sha(f)}  {f.relative_to(OUT).as_posix()}\n" for f in files).encode())
    return sha(p)
