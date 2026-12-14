"""Independent receipts for construction and language verification. Never run a test policy."""

import json
from collections import Counter
from hashlib import sha256
from math import ceil

from ..audit import fetch, revised
from ..common import FRAMES, RULES, P, encoded, rows, save_rows, write, write_once
from ..language import frames
from ..router import LIMIT, ROUTES, connect
from ..sites import cards, site
from . import OUT, REG, A, address, panels
from .radio import sources


def ledger():
    start = json.loads((OUT / "ledger-start.json").read_bytes())
    assert start["amendment"] == REG
    count = Counter()
    cost = Counter()
    states = Counter()
    root = OUT / "ledger"
    group = []
    shards = []
    with connect() as db:
        for i, cid, arm, body, status, maximum, amount, raw, beg, end in db.execute(
            "SELECT rowid,* FROM calls WHERE rowid>? AND arm NOT IN ('large_a','large_b') ORDER BY rowid",
            (start["row"],),
        ):
            assert status and end and raw
            request = json.loads(body)
            response = json.loads(raw)
            response.pop("user_id", None)
            if "error" in response:
                response["error"].pop("metadata", None)
            slug, tag, quant, *_ = ROUTES[arm]
            assert request["model"] == slug and not request["provider"]["allow_fallbacks"]
            assert request["provider"]["only"] == [tag] and request["provider"]["quantizations"] == [quant]
            assert request["temperature"] == (0 if arm == "check" else 0.7)
            if status == 200:
                assert response["provider"].lower().replace(" ", "-") == tag.split("/")[0]
            count[arm] += 1
            cost[arm] += amount
            states[arm + "/" + str(status)] += 1
            group.append(
                {
                    "row": i,
                    "id": cid,
                    "arm": arm,
                    "status": status,
                    "request": request,
                    "response": response,
                    "cost_or_reserve": amount,
                    "maximum": maximum,
                    "started": beg,
                    "ended": end,
                }
            )
            if len(group) >= 350:
                save_rows(root / f"calls-{len(shards):02d}.jsonl.gz", group)
                shards.append(len(group))
                group = []
        if group:
            save_rows(root / f"calls-{len(shards):02d}.jsonl.gz", group)
            shards.append(len(group))
    total = start["previous_usd"] + sum(cost.values())
    assert total <= LIMIT <= 60
    write(
        root / "summary.json",
        {
            "calls": count,
            "status": states,
            "previous": start["previous_usd"],
            "new": sum(cost.values()),
            "by_arm": cost,
            "cumulative": total,
            "shards": shards,
        },
    )
    return start["row"]


def verify():
    first = ledger()
    adopted = json.loads((OUT / "tiers.json").read_bytes())
    seen = set()
    training = {}
    tally = Counter()
    counts = Counter()
    incomplete = []
    unresolved = []
    pending = []
    increases = []
    with connect() as db:

        def provenance(cid, arm):
            assert db.execute("select arm from calls where rowid>? and id=?", (first, cid)).fetchone() == (arm,)
            return fetch(db, cid)

        for split, name in panels():
            path = address(split, name)
            done = path.is_file()
            if not done:
                path = OUT / "pending" / split / (name + ".pending.jsonl.gz")
                incomplete.append([split, name])
            stream = rows(path)
            header = next(stream)
            s = site(name)
            terms = frames(s, split)
            assert header["site"] == s and header["deck"] == cards(s, split) and header["amendment"] == REG
            assert header["tier"] == adopted[s["kind"]] and header["split"] == split
            assert header["n"] == P["rosters"][split][1]
            banks = header["banks"]
            assert set(banks) == set(sources(split, name))
            assert sha256(encoded(banks)).hexdigest() == header["bank_sha256"]
            words = set()
            for model, entries in banks.items():
                for key in sorted(terms.keys() - entries.keys()):
                    assert not done
                    unresolved.append([split, name, model, key])
                for key, r in entries.items():
                    f = terms[key]
                    text = r["text"]
                    assert f == r["frame"] and not revised(f, text) and r["source"] == model
                    if model == "grammar":
                        assert text == f["meaning"] and split == "train"
                    else:
                        assert any(
                            q["meaning"] == f["meaning"] and w == text for q, w in provenance(r["origin"], model)
                        )
                    assert any(
                        q["received"] == text and type(v) is int and q["meanings"].get(str(v)) == f["meaning"]
                        for q, v in provenance(r["check"], "check")
                    )
                    tally[model] += 1
                    words.add(text.casefold().strip())
            if split == "train":
                training[name] = words
            else:
                assert not words.intersection(training.get(name, set()))
            decisions = (
                OUT / "proposals" / (f"{name}-{header['tier']}-{split}" + ("" if done else ".pending") + ".jsonl.gz")
            )
            records = list(rows(decisions))
            assert header["attempts"] == len(records)
            kept = [r for r in records if r[-1] in ("accepted", "pending_radio")]
            assert len(kept) == header["n"]
            for i, (r, receipt) in enumerate(zip(stream, kept, strict=True)):
                t = r["task"]
                assert t["id"] not in seen and t["id"] == receipt[4] and t["site"] == name and t["split"] == split
                assert t["index"] == i and t["frame"] == FRAMES[i % 5] and t["rule"] == RULES[(i // 5) % 4]
                assert t["source"] == ("grammar" if split == "train" and i % 2 == 0 else "hosted")
                seen.add(t["id"])
                if "pending_radio" in r:
                    assert not done and receipt[-1] == "pending_radio" and "plan" not in r and "deadline" not in t
                    pending.append([split, name, t["id"], r["pending_radio"]])
                    continue
                sol = r["plan"]
                assert 1.15 <= t["slack"] <= 1.50 and t["energy"] == (
                    230 if sol["tick"] <= 230 else ceil(1.2 * sol["tick"])
                )
                assert t["decision_limit"] == len(sol["actions"]) + 4 == sol["decisions"] + 4
                assert t["deadline"] == min(t["energy"], ceil(t["slack"] * sol["tick"]))
                if t["energy"] > 230:
                    increases.append([split, name, t["id"], sol["tick"], t["energy"]])
                counts[split] += 1
    assert len(seen) == sum(A["regeneration"]["counts"].values())
    assert pending == json.loads((OUT / "pending-slots.json").read_bytes())
    assert increases == list(rows(OUT / "battery-increases.jsonl.gz"))
    write(
        OUT / "construction-check.json",
        {
            "amendment": REG,
            "unique_ids": len(seen),
            "planned": counts,
            "panels_incomplete": incomplete,
            "unresolved": unresolved,
            "pending": len(pending),
            "increased": len(increases),
            "surfaces": tally,
        },
    )
    print("Verified", counts, unresolved, len(pending))  # noqa: T201


def manifest():
    p = OUT / "MANIFEST.sha256"
    files = sorted(f for f in OUT.rglob("*") if f.is_file() and f != p)
    write_once(
        p, "".join(f"{sha256(f.read_bytes()).hexdigest()}  {f.relative_to(OUT).as_posix()}\n" for f in files).encode()
    )
    print(len(files), sha256(p.read_bytes()).hexdigest())  # noqa: T201


if __name__ == "__main__":
    verify()
