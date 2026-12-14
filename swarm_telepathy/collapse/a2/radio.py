"""Generate and validate fresh banks under the original cumulative ledger."""

import json
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor

from ..common import SPLITS, digest, write
from ..language import frames, group
from ..router import connect, setup, summary
from ..sites import site
from . import LOCAL, OUT, REG, bankpath, panels


def sources(split, name):
    src = (
        "gen_hold"
        if split == "test-new-generator"
        else ("gen_a" if (int(name[-1]) + SPLITS.index(split)) % 2 == 0 else "gen_b")
    )
    return [src, "grammar"] if split == "train" else [src]


def banned(split, name):
    if split in ("train", "test-new-site"):
        return set()
    path = bankpath("train", name)
    if not path.exists():
        path = LOCAL / "initial" / "train" / (name + ".json")
    return {r["text"].strip().casefold() for m in json.loads(path.read_bytes()).values() for r in m.values()}


def build(pool, train):
    jobs = []
    for split, name in panels():
        if (split == "train") != train:
            continue
        cached = LOCAL / "initial" / split / (name + ".json")
        if cached.exists():
            continue
        s = site(name)
        terms = list(frames(s, split).items())
        forbidden = banned(split, name)
        futures = [
            (model, pool.submit(group, s, split, model, terms[j : j + 12], forbidden))
            for model in sources(split, name)
            for j in range(0, len(terms), 12)
        ]
        jobs.append((split, name, cached, futures))
    for split, name, cached, futures in jobs:
        banks = {m: {} for m in sources(split, name)}
        log = []
        gaps = []
        for model, future in futures:
            kept, events, failed = future.result()
            banks[model].update(kept)
            log.extend(events)
            gaps.extend([model, k] for k in failed)
        write(OUT / "review" / split / (name + ".json"), {"log": log, "unresolved": gaps})
        write(cached, banks)
        print(split, name, "initial gaps", gaps, flush=True)  # noqa: T201


def complete(train):
    by_frame = defaultdict(list)
    items = {}
    for split, name in panels():
        if (split == "train") != train:
            continue
        p = LOCAL / "initial" / split / (name + ".json")
        banks = json.loads(p.read_bytes())
        items[split, name] = banks
        for model, entries in banks.items():
            for record in entries.values():
                by_frame[split, name.split("-")[0], model, digest(record["frame"])].append((name, record))
    missing = []
    for (split, name), banks in items.items():
        catalog = frames(site(name), split)
        forbidden = banned(split, name)
        reused = []
        for model, entries in banks.items():
            for key, frame in catalog.items():
                if key in entries:
                    continue
                for origin, match in by_frame[split, name.split("-")[0], model, digest(frame)]:
                    if match["text"].casefold().strip() not in forbidden:
                        entries[key] = match
                        reused.append([model, key, origin])
                        break
                else:
                    missing.append((split, name, model, key))
        if reused:
            write(OUT / "reuse" / split / (name + ".json"), reused)
        if all(len(b) == len(catalog) for b in banks.values()):
            write(bankpath(split, name), banks)
    print("Final gaps", missing, summary(), flush=True)  # noqa: T201
    return missing


def run():
    setup()
    prefix = OUT / "ledger-start.json"
    if not prefix.exists():
        with connect() as db:
            last, bill = db.execute("select max(rowid),sum(cost) from calls").fetchone()
            if last != 2436:
                raise RuntimeError("Unexpected ledger boundary")
            write(prefix, {"row": last, "previous_usd": bill, "amendment": REG})
    write(OUT / "human-status.json", {"status": "unevaluated", "amendment": REG})
    with ThreadPoolExecutor(max_workers=12) as pool:
        build(pool, True)
        missing = complete(True)
        build(pool, False)
        missing += complete(False)
    if missing:
        raise RuntimeError("Unresolved fresh surfaces block sealing")


if __name__ == "__main__":
    run()
