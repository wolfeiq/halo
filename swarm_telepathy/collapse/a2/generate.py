"""Fresh proposal ledger, admissibility filters and construction plans. No policy scoring."""

import json
import random
import re
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, as_completed
from hashlib import sha256
from math import ceil

from ..common import KINDS, P, digest, rng, rows, save_rows, write, write_once
from ..sites import cards, shortest, site
from ..world import Episode, graph, mission
from . import LOCAL, OUT, REG, address, bankpath, fresh, panels
from .planner import plan


def propose(s, deck, split, slot, tier, attempt=0, pilot=False):
    # Disjoint streams. Multiples of 2000 preserve frame, rule and source.
    seed = slot + 2000 * (1 + tier + 3 * int(pilot) + 6 * attempt)
    t = mission(s, split, seed)
    t.update(index=slot, proposal_seed=seed, tier=tier, a2=True, deadline=10**6, energy=10**6)
    g = graph(s["name"], tuple(t["closure"]))
    threshold = s["fixtures"][s["sop"]["threshold"]]["node"]
    blocked = {threshold} if t["barrier"] else set()
    points = [s["fixtures"][c["index"]]["node"] for c in deck]
    if tier:
        r = rng("mission", "collapse-v1/a2/support", t["id"])
        possible = set(points) - blocked
        if tier == 2:
            possible = {n for n in possible if shortest(g, 0, n, blocked)[1]}
        matching = {}
        for i, start in enumerate((0, 8)):
            choices = [j for j in range(start, start + 8) if points[j] in possible]
            if not choices:
                return t, "no_card_support"
            matching[t["people"][i]] = r.choice(choices)
        rival = t["rival"]
        base = rival // 8 * 8
        matching[rival] = r.choice([i for i in range(base, base + 8) if i != matching[t["people"][base // 8]]])
        t["people"] = [matching[i] for i in t["people"]]
        t["rival"] = matching[rival]
        t["traffic"] = [(at, re.sub(r"\d+$", lambda m: str(matching[int(m[0])]), key)) for at, key in t["traffic"]]
    nodes = [0, *[points[t["people"][int(who == "Birch")]] for who in t["order"]]]
    if blocked.intersection(nodes):
        return t, "forbidden"
    if tier:
        keep = set(nodes)
        if tier == 2:
            for a, b in zip(nodes[:-1], nodes[1:], strict=True):
                corridor = shortest(g, a, b, blocked)[1]
                if not corridor:
                    return t, "cut"
                keep.update(corridor)
        floors = sorted(set(g) - keep)
        floods = [i for i in floors if all(j not in keep for j, _ in g[i])]
        if not floods:
            return t, "no_flood_support"
        t.update(flood=r.choice(floods), floor=r.choice(floors))
    danger = {t["floor"], t["flood"], *(i for i, _ in g[t["flood"]])}
    if danger.intersection(nodes[1:]):
        return t, "persistent"
    if 0 in danger or not all(
        shortest(g, a, b, danger | blocked)[1] for a, b in zip(nodes[:-1], nodes[1:], strict=True)
    ):
        return t, "cut"
    return t, None


def derive(t, solution):
    tick = solution["tick"]
    slack = random.Random(digest("collapse-v1/a2/slack", t["id"])).uniform(1.15, 1.50)
    battery = 230 if tick <= 230 else (tick * 6 + 4) // 5
    t.update(
        slack=slack,
        energy=battery,
        deadline=min(battery, ceil(tick * slack)),
        decision_limit=solution["decisions"] + 4,
    )


def entry(t, cause):
    return [t[k] for k in ("site", "split", "index", "rule", "id", "tier", "proposal_seed")] + [cause or "accepted"]


def pilot(kind, tier):
    ledger = []
    for j in range(4):
        s = site(f"{kind}-a2{j}")
        deck = cards(s, "train")
        for slot in range(100):
            t, cause = propose(s, deck, "train", slot, tier, pilot=True)
            ledger.append(entry(t, cause or "structural_pass"))
    save_rows(OUT / "proposals" / f"{kind}-{tier}-pilot.jsonl.gz", ledger)
    counts = Counter(r[-1] for r in ledger)
    print("pilot", kind, tier, counts, flush=True)  # noqa: T201
    return counts["structural_pass"] >= 200


def staging(split, name, tier):
    return LOCAL / "panels" / f"tier-{tier}" / split / (name + ".jsonl.gz")


def construct(split, name, tier):
    fresh(split, name)
    s = site(name)
    deck = cards(s, split)
    bank = bankpath(split, name)
    incomplete = not bank.exists()
    if incomplete:
        bank = LOCAL / "initial" / split / (name + ".json")
        if not split.startswith("test-") or not bank.exists():
            raise RuntimeError(f"No bank for {split}/{name}")
    src = sha256(bank.read_bytes()).hexdigest()
    banks = json.loads(bank.read_bytes())
    scratch = staging(split, name, tier)
    if incomplete:
        scratch = scratch.with_name(name + ".pending.jsonl.gz")
    n = P["rosters"][split][1]
    if scratch.exists():
        header = next(rows(scratch))
        if header["bank_sha256"] != src or header["amendment"] != REG:
            raise ValueError("Panel inputs changed")
        return header["attempts"], n
    data = []
    ledger = []
    for slot in range(n):
        attempt = 0
        while True:
            t, cause = propose(s, deck, split, slot, tier, attempt)
            if not cause:
                try:
                    e = Episode(s, t, banks, deck)
                    solution = plan(e)
                except KeyError as exc:
                    unresolved = json.loads((OUT / "review" / split / (name + ".json")).read_bytes())["unresolved"]
                    if not incomplete or exc.args[0] not in {k for _, k in unresolved}:
                        raise
                    # Preserve the slot and exact proposal. Never replace a missing
                    # message, pick a different incident, or invent an optimal tick.
                    ledger.append(entry(t, "pending_radio"))
                    for field in ("energy", "deadline"):
                        del t[field]
                    solution = None
                    data.append({"task": t, "pending_radio": exc.args[0]})
                    break
                if solution is None:
                    cause = "no_plan"
            ledger.append(entry(t, cause))
            if not cause:
                break
            attempt += 1
        if solution is None:
            continue
        derive(t, solution)
        data.append({"task": t, "plan": solution})
    header = {
        "amendment": REG,
        "site": s,
        "deck": deck,
        "banks": banks,
        "bank_sha256": src,
        "split": split,
        "n": n,
        "tier": tier,
        "attempts": len(ledger),
    }
    if incomplete:
        header["incomplete"] = True
    save_rows(
        OUT / "proposals" / (f"{name}-{tier}-{split}" + (".pending" if incomplete else "") + ".jsonl.gz"), ledger
    )
    save_rows(scratch, [header, *data])
    return len(ledger), n


def summarize():
    cols = ["site", "split", "slot", "rule", "id", "tier", "seed", "result"]
    counts = Counter()
    for path in sorted((OUT / "proposals").glob("*.gz")):
        for record in rows(path):
            rec = dict(zip(cols, record, strict=True))
            site_name = rec["site"]
            counts[
                site_name.split("-")[0],
                site_name,
                rec["split"],
                rec["tier"],
                "pilot" if "pilot" in path.name else "roster",
                rec["rule"],
                rec["result"],
            ] += 1
    write(
        OUT / "proposal-counts.json",
        {
            "columns": ["kind", "site", "split", "tier", "stage", "rule", "result", "count"],
            "ledger_columns": cols,
            "rows": [[*fields, total] for fields, total in sorted(counts.items())],
        },
    )


def generate():
    active = dict.fromkeys(KINDS, 0)
    adopted = {}
    with ProcessPoolExecutor(max_workers=9) as pool:
        while active:
            jobs = {}
            totals = {}
            missing = []
            for kind, tier in list(active.items()):
                while tier <= 2 and not pilot(kind, tier):
                    tier += 1
                if tier > 2:
                    raise RuntimeError("Registered tiers exhausted: " + kind)
                active[kind] = tier
                totals[kind] = [0, 0]
                for split, name in panels():
                    if name.split("-")[0] != kind:
                        continue
                    if not bankpath(split, name).exists():
                        missing.append((split, name))
                        if not (LOCAL / "initial" / split / (name + ".json")).exists():
                            continue
                    jobs[pool.submit(construct, split, name, tier)] = (split, name, tier, kind)
            for future in as_completed(jobs):
                split, name, tier, kind = jobs[future]
                tried, n = future.result()
                totals[kind][0] += tried
                totals[kind][1] += n
                print(split, name, tier, tried, n, flush=True)  # noqa: T201
            if missing:
                print("Missing banks", missing, flush=True)  # noqa: T201
                if any(not (LOCAL / "initial" / split / (name + ".json")).exists() for split, name in missing):
                    return
            for kind, (total, kept) in totals.items():
                print("type", kind, active[kind], total, kept, flush=True)  # noqa: T201
                if total > 2 * kept:
                    active[kind] += 1
                else:
                    adopted[kind] = active.pop(kind)
    changes = []
    pending = []
    for split, name in panels():
        src = staging(split, name, adopted[name.split("-")[0]])
        if bankpath(split, name).exists():
            write_once(address(split, name), src.read_bytes())
        else:
            src = src.with_name(name + ".pending.jsonl.gz")
            write_once(OUT / "pending" / split / src.name, src.read_bytes())
        items = rows(src)
        next(items)
        for row in items:
            t = row["task"]
            if "pending_radio" in row:
                pending.append([split, name, t["id"], row["pending_radio"]])
                continue
            if t["energy"] != 230:
                changes.append([split, name, t["id"], row["plan"]["tick"], t["energy"]])
    save_rows(OUT / "battery-increases.jsonl.gz", changes)
    write(OUT / "pending-slots.json", pending)
    write(OUT / "tiers.json", adopted)
    summarize()


if __name__ == "__main__":
    generate()
