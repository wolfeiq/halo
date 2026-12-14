"""Resolve only the two authorized messages using the original logged requests."""

import json

from .amendment import AMENDMENT, DEST, STUDY, check_human
from .common import OUT, P, rows, save_rows, write
from .language import checker, keyed, lexical
from .router import connect
from .seal import address, sha

ORIGINAL = OUT / "audit/language"
SPLIT = STUDY["A"]["split"]


def original(db, cid):
    return json.loads(db.execute("select body from calls where id=? and status=200", (cid,)).fetchone()[0])


def resolve(db, entry, settings):
    name = entry["name"]
    key = entry["open_frame"]
    frame = entry["meaning"]
    stream = rows(ORIGINAL / (name + "-unsealed.jsonl.gz"))
    header = next(stream)
    tasks = list(stream)
    indexed = [t["id"] for t in tasks if any(k == key for _, k in t["traffic"])]
    if indexed != entry["indexed_missions"] or len(indexed) != settings["references"] or key != settings["key"]:
        raise ValueError("Incorrect frame selection")
    train = next(rows(address("train", name)))
    forbidden = {v["text"].strip().casefold() for bank in train["banks"].values() for v in bank.values()}
    old = original(db, entry["requests"][0])
    system, sep, removed = old["messages"][0]["content"].partition(" Avoid these past exact messages: ")
    assert sep and isinstance(json.loads(removed), list)
    (query,) = [v for v in json.loads(old["messages"][1]["content"]).values() if v["meaning"] == frame["meaning"]]
    history = []
    accepted = None
    for attempt in range(1, 6):
        salt = [AMENDMENT, name, key, attempt]
        cid, (text,) = keyed("gen_hold", system, [query], salt, {"type": "string"})
        sent = original(db, cid)
        for k in ("model", "provider", "temperature", "max_tokens", "reasoning"):
            if sent.get(k) != old.get(k):
                raise ValueError(f"Pin differs for {k}")
        assert "Avoid these past exact messages" not in sent["messages"][0]["content"]
        why = lexical(frame, text)
        if not why and text.casefold().strip() in forbidden:
            why = "already used in training; use new wording"
        check = None
        if not why:
            check, (ok,) = checker([(frame, text)], salt)
            if not ok:
                why = "meaning check failed; keep all details and polarity"
        history.append({"attempt": attempt, "request": cid, "check": check, "text": text, "reject": why})
        if not why:
            accepted = {"text": text, "source": "gen_hold", "origin": cid, "check": check, "frame": frame}
            break
        query = {**query, "feedback": why}
    banned = [] if accepted else indexed
    if accepted:
        header["banks"]["gen_hold"][key] = accepted
    else:
        assert len(history) == 5
    header.pop("missing")
    kept = [t for t in tasks if t["id"] not in banned]
    assert all(k in header["banks"]["gen_hold"] for t in kept for _, k in t["traffic"])
    from .common import PROTOCOL  # noqa: PLC0415

    header.update(protocol=PROTOCOL, amendment=AMENDMENT, n=len(kept))
    path = address(SPLIT, name)
    save_rows(path, [header, *kept])
    return {
        "site": name,
        "key": key,
        "referencing": indexed,
        "excluded": banned,
        "accepted": accepted,
        "attempts": history,
        "retained": len(kept),
        "file": path.relative_to(OUT).as_posix(),
        "sha256": sha(path),
    }


def run():
    check_human()
    entries = {v["name"]: v for v in json.loads((ORIGINAL / "preflight.json").read_bytes())["unresolved"]}
    with connect() as db:
        initial = json.loads((ORIGINAL / "summary.json").read_bytes())
        cutoff = sum(initial["calls"].values())
        assert db.execute("select count(*) from calls where rowid<=?", (cutoff,)).fetchone()[0] == cutoff
        details = [resolve(db, entries[f["site"]], f) for f in STUDY["A"]["frames"]]
        records = []
        sql = "select id,arm,body,status,reserved,cost,raw,started,ended from calls where rowid>? and arm in ('gen_hold','check') order by rowid"
        for cid, arm, body, status, reserve, cost, raw, start, end in db.execute(sql, (cutoff,)):
            response = json.loads(raw)
            response.pop("user_id", None)
            if "error" in response:
                response["error"].pop("metadata", None)
            records.append(
                {
                    "id": cid,
                    "arm": arm,
                    "request": json.loads(body),
                    "status": status,
                    "maximum": reserve,
                    "cost_or_reserve": cost,
                    "response": response,
                    "started": start,
                    "ended": end,
                }
            )
    save_rows(DEST / "requests.jsonl.gz", records)
    exclusions = [i for v in details for i in v["excluded"]]
    total = P["rosters"][SPLIT][0] * P["rosters"][SPLIT][1]
    result = {
        "amendment": AMENDMENT,
        "frames": details,
        "excluded": exclusions,
        "original_n": total,
        "final_n": total - len(exclusions),
        "new_calls": len(records),
        "new_usd": sum(r["cost_or_reserve"] for r in records),
        "total_upper_usd": initial["upper_usd"] + sum(r["cost_or_reserve"] for r in records),
    }
    write(DEST / "collisions.json", result)
    print("New generator", result["final_n"], "of", total, "after exclusions. New calls", len(records))  # noqa: T201


if __name__ == "__main__":
    run()
