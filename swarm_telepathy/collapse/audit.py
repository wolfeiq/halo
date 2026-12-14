"""Reconstruct retained surfaces directly from the logged attempts. No generation here."""

import json
import re
from collections import defaultdict

from .common import LOCAL, digest, panels, write
from .language import bankpath, checker, frames, lexical
from .router import connect
from .sites import site


def revised(frame, text):
    error = lexical(frame, text)
    if error == "anchor" and frame["type"] == "HAZARD":
        # A predicative adjective names the same hazard as an attributive one.
        mask = re.sub(r"\bfloor(?:\s+is|['’]s)\s+unstable\b", "unstable floor", text, flags=re.I)
        return lexical(frame, mask)
    if error == "polarity" and "Confidence low" in frame["meaning"]:
        # Negated certainty is not a negated location. Do not edit the radio text.
        mask = re.sub(
            r"\bnot (?:too |entirely |completely |quite |very |so |100% )?(?:sure|confident|certain)\b",
            "uncertain",
            text,
            flags=re.I,
        )
        return lexical(frame, mask)
    return error


def fetch(db, ident):
    body, raw = db.execute("select body,raw from calls where id=? and status=200", (ident,)).fetchone()
    inputs = json.loads(json.loads(body)["messages"][1]["content"])
    try:
        out = json.loads(json.loads(raw)["choices"][0]["message"]["content"])
    except (ValueError, TypeError):
        out = {}
    return [(v, out.get(k) if isinstance(out, dict) else None) for k, v in inputs.items()]


def recover(db, split, name, record):
    catalog = frames(site(name), split)
    kept = defaultdict(dict)
    fresh = defaultdict(list)
    for trial in record["log"]:
        source = trial["source"]
        check = trial["check"]
        origin = trial["request"]
        if source == "grammar":
            if check:
                for query, selection in fetch(db, check):
                    text = query["received"]
                    choices = query["meanings"]
                    if choices.get(str(selection)) == text:
                        k = next(k for k, f in catalog.items() if f["meaning"] == text)
                        kept[source][k] = {
                            "text": text,
                            "source": source,
                            "origin": origin,
                            "check": check,
                            "frame": catalog[k],
                        }
            continue
        for query, text in fetch(db, origin):
            k, f = next((k, f) for k, f in catalog.items() if f["meaning"] == query["meaning"])
            reason = trial["reject"].get(k)
            row = {"text": text, "source": source, "origin": origin, "check": check, "frame": f}
            if not reason:
                assert check and not revised(f, text)
                kept[source][k] = row
            elif reason in ("polarity", "anchor") and not revised(f, text):
                fresh[source, k].append(row)
    return dict(kept), fresh


def recheck(split, name, banks, fresh, log):
    # Only new lexical passes that never reached the checker. Never retry a failed judgment.
    missing = [(m, k) for m in banks for k in frames(site(name), split) if k not in banks[m]]
    checks = [(m, k, r) for m, k in missing for r in fresh[m, k]]
    for i in range(0, len(checks), 12):
        batch = checks[i : i + 12]
        cid, ok = checker([(r["frame"], r["text"]) for _, _, r in batch], ["polarity-audit", split, name, i])
        for (m, k, r), passed in zip(batch, ok, strict=True):
            log.append({"key": k, "check": cid, "origin": r["origin"], "passed": passed})
            if passed:
                banks[m].setdefault(k, dict(r, check=cid))
    return [(m, k) for m, k in missing if k not in banks[m]]


def resolve(split):
    recovered = {}
    sources = defaultdict(list)
    logs = defaultdict(list)
    with connect() as db:
        for part, name in panels():
            if part != split:
                continue
            review = LOCAL / "structured-review" / split / (name + ".json")
            if not review.exists():
                continue
            record = json.loads(review.read_bytes())
            banks, fresh = recover(db, split, name, record)
            dest = bankpath(split, name)
            if dest.exists():
                expected = json.loads(dest.read_bytes())
                if not record["unresolved"]:
                    assert expected == banks, (part, name)
                banks = expected
            pending = recheck(split, name, banks, fresh, logs[name])
            for m, bank in banks.items():
                for v in bank.values():
                    sources[name.split("-")[0], m, digest(v["frame"])].append((name, v))
            recovered[name] = (banks, pending)
    for name, (banks, pending) in recovered.items():
        dest = bankpath(split, name)
        if dest.exists():
            continue
        catalog = frames(site(name), split)
        prior = bankpath("train", name)
        banned = (
            {v["text"].casefold().strip() for bank in json.loads(prior.read_bytes()).values() for v in bank.values()}
            if prior.exists()
            else set()
        )
        for m, k in pending:
            # E.g. identical generated question, same split, dialect, source, and facts.
            choices = sources[name.split("-")[0], m, digest(catalog[k])]
            for origin, v in choices:
                if v["text"].casefold().strip() not in banned:
                    banks[m][k] = v
                    logs[name].append({"key": k, "identical_frame_from": origin, "request": v["origin"]})
                    break
        gaps = {m: sorted(set(catalog) - bank.keys()) for m, bank in banks.items() if len(bank) != len(catalog)}
        print(split, name, "remaining", gaps, flush=True)  # noqa: T201
        if not gaps:
            write(LOCAL / "polarity-audit" / split / (name + ".json"), logs[name])
            write(dest, banks)


if __name__ == "__main__":
    import sys

    for part in sys.argv[1:]:
        resolve(part)
