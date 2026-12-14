"""Materialize deterministic, independently readable clients. Fitters require a complete seal."""

import itertools
import json
from collections import Counter
from hashlib import sha256

from .amendment import require_feasible
from .common import FRAMES, OUT, PROTOCOL, RULES, P, checked, panels, rows, save_rows, write
from .sites import cards, site
from .world import Episode, mission

SEAL = OUT / "roster-seal.json"


def sha(p):
    return sha256(p.read_bytes()).hexdigest()


def address(split, name):
    raise RuntimeError("Retired roster. Use collapse.a2.address instead.")


def materialize(prepare_only=False):
    if not prepare_only:
        require_feasible()
    from .audit import fetch, revised  # noqa: PLC0415
    from .human import receive  # noqa: PLC0415
    from .language import bankpath, frames  # noqa: PLC0415
    from .router import connect  # noqa: PLC0415

    if SEAL.exists():
        raise ValueError("Already sealed")
    missing = [(p, n) for p, n in panels() if not bankpath(p, n).exists()]
    if missing and not prepare_only:
        raise ValueError(f"{len(missing)} panels unresolved: {missing[:5]}")
    if not prepare_only and not (OUT / "human-status.json").exists():
        receive()
    human = None if prepare_only else json.loads((OUT / "human-status.json").read_bytes())
    if human and human["status"] != "unevaluated":
        raise ValueError("Human missions require realized replacements before seal")
    files = {}
    counts = Counter()
    seen = set()
    kits = set()
    roles = set()
    training = {}
    tally = Counter()
    for artifact in ("human-status.json", "human-prompts.jsonl.gz", "human-radio.html", "protocol-collapse-v1.json"):
        if prepare_only and artifact == "human-status.json":
            continue
        files[artifact] = sha(OUT / artifact)
    with connect() as db:
        for split, name in panels():
            if (split, name) in missing:
                continue
            s = site(name)
            terms = s["sop"]
            count = P["rosters"][split][1]
            if split in ("train", "test-new-site"):
                kits.add(tuple(terms["kits"].items()))
                roles.add((terms["priority"], terms["clearance"], terms["threshold"]))
            banks = json.loads(bankpath(split, name).read_bytes())
            source = (
                "gen_hold"
                if split == "test-new-generator"
                else ("gen_a" if (int(name[-1]) + list(P["rosters"]).index(split)) % 2 == 0 else "gen_b")
            )
            assert set(banks) == ({source, "grammar"} if split == "train" else {source})
            canonical = frames(s, split)
            surfaces = set()
            for model, bank in banks.items():
                assert bank.keys() == canonical.keys()
                for key, row in bank.items():
                    text = row["text"]
                    f = canonical[key]
                    assert row["source"] == model and row["frame"] == f and not revised(f, text)
                    if model == "grammar":
                        assert f["meaning"] == text
                    else:
                        assert db.execute("select arm from calls where id=?", (row["origin"],)).fetchone() == (model,)
                        assert any(
                            q["meaning"] == f["meaning"] and value == text for q, value in fetch(db, row["origin"])
                        )
                    assert db.execute("select arm from calls where id=?", (row["check"],)).fetchone() == ("check",)
                    assert any(
                        q["received"] == text and type(v) is int and q["meanings"].get(str(v)) == f["meaning"]
                        for q, v in fetch(db, row["check"])
                    )
                    surfaces.add(text.casefold().strip())
                    tally[model] += 1
            if split == "train":
                training[name] = surfaces
            else:
                assert not surfaces.intersection(training.get(name, set())), (split, name)
            tasks = [mission(s, split, i) for i in range(count)]
            for t in tasks:
                assert t["id"] not in seen
                seen.add(t["id"])
            balance = Counter((t["frame"], t["rule"]) for t in tasks)
            assert len(balance) == len(FRAMES) * len(RULES) and max(balance.values()) - min(balance.values()) <= 1
            header = {"site": s, "deck": cards(s, split), "banks": banks, "protocol": PROTOCOL, "n": count}
            path = address(split, name)
            save_rows(path, itertools.chain([header], tasks))
            files[path.relative_to(OUT).as_posix()] = sha(path)
            counts[split] += count
    if prepare_only:
        return {
            "sealed": False,
            "counts": dict(counts),
            "outstanding": missing,
            "checked": dict(tally),
            "files": files,
        }
    assert len(kits) == len(roles) == 24
    assert counts == {
        k: v[0] * v[1]
        for k, v in P["rosters"].items()
        if k.startswith(("train", "test-", "validation")) and k != "test-human"
    }
    write(
        SEAL,
        {
            "protocol": PROTOCOL,
            "counts": dict(counts),
            "files": files,
            "human": human,
            "surfaces": dict(tally),
            "unique_ids": len(seen),
        },
    )
    print("sealed", sha(SEAL), counts)  # noqa: T201


def require_seal(expected):
    require_feasible()
    if not expected or len(expected) != 64:
        raise ValueError("Explicit pre-fit seal SHA-256 required")
    seal = json.loads(checked(SEAL, expected))
    assert seal["protocol"] == PROTOCOL
    assert len(seal["files"]) == len(list(panels())) + 4
    for name, value in seal["files"].items():
        checked(OUT / name, value)
    return seal


def load(split, name, seal):
    p = address(split, name)
    assert sha(p) == seal["files"][p.relative_to(OUT).as_posix()]
    stream = rows(p)
    header = next(stream)
    assert header["protocol"] == PROTOCOL
    return header, list(stream)


def episode(header, t):
    return Episode(header["site"], t, header["banks"], header["deck"])


if __name__ == "__main__":
    materialize()
