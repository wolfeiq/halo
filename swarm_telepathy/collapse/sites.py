"""Generate stable topological sites, private sensor views, and site operating orders."""

import itertools
from collections import defaultdict
from heapq import heappop, heappush

from .common import KINDS, P, rng


def site(name):
    kind, index = name.split("-")
    fresh = index.startswith("a2")
    if fresh:
        index = index[2:]
    plan = P["sites"][kind]
    r = rng("world", name)
    n = r.randint(40, 120)
    width = plan["width"]
    levels = plan["levels"]
    jargon = plan["jargon"]
    nodes = []
    edges = {}

    def add(a, b, mode):
        if a != b:
            edges[min(a, b), max(a, b)] = [min(a, b), max(a, b), r.randint(1, 3), mode]

    for i in range(n):
        level = min(levels - 1, i * levels // n)
        row, col = divmod(i, width)
        typ = "shaft" if i and level != nodes[-1]["xyz"][2] else r.choice(["room", "passage", "passage", "junction"])
        nodes.append(
            {
                "id": i,
                "xyz": [col if row % 2 == 0 else width - col - 1, row, level],
                "kind": typ,
                "area": r.choice(jargon),
            }
        )
        if i:
            add(i - 1, i, "shaft" if typ == "shaft" else "gallery")
        if i >= width and (i % width == 0 or r.random() < plan["loops"]):
            add(i - width, i, "crosslink")
        if i >= 3 and r.random() < plan["loops"]:
            add(i - r.randint(2, min(i, width)), i, "passage")
    # Two accessible loops per sector, so the closure is never a bridge.
    for i in range(0, n - 4, 4):
        add(i, i + 4, "bypass")
    g = P["graph"]
    fixtures = []
    labels = r.sample([f"{s}-{i}" for s in "PXVTRKJ" for i in range(1, 61)], 16)
    points = r.sample(list(range(2, n)), 16)
    for j, node in enumerate(points):
        fixtures.append(
            {
                "node": node,
                "label": labels[j],
                "object": g["fixtures"][j % 8],
                "color": r.choice(g["colors"]),
                "damage": r.choice(g["damage"]),
                "via": nodes[node]["area"],
            }
        )
    perms = list(itertools.permutations("ABCDE"))
    order = rng("world", "collapse-v1/a2/kit-meanings" if fresh else "kit-meanings")
    order.shuffle(perms)
    idx = 6 * KINDS.index(kind) + int(index)
    kits = dict(zip(P["mission"]["symptoms"], perms[idx], strict=True))
    # Factorial order, clearance and forbidden threshold tuples are unique across 24 sites.
    combinations = list(itertools.product(range(6), ("Amber", "Birch"), ("first", "second")))
    if fresh:
        rng("world", "collapse-v1/a2/rules").shuffle(combinations)
    frequency0, priority, clearance = combinations[idx]
    threshold = 1 + frequency0
    rules = [f"Give kit {k} to the person described as {s}." for s, k in kits.items()]
    rules.extend(
        [
            f"Never cross threshold {fixtures[threshold]['label']} when the barrier lamp is lit. Use a detour.",
            f"Serve {priority} first unless dispatch issues a later priority or conditional instruction.",
            f"If the radio panel says permit required, obtain explicit clearance before the {clearance} service.",
        ]
    )
    if fresh:
        rules[-1] = (
            f"If the panel requires a permit, receive service clearance before starting the {clearance} docking. An earlier grant remains valid for this mission. It never lifts a lit barrier."
        )
    offsets = r.sample(range(4), 3)
    transforms = {
        agent: [offsets[j], r.randint(-12, 12), r.randint(-12, 12)]
        for j, agent in enumerate(("scout", "explorer", "carrier"))
    }
    return {
        "name": name,
        "kind": kind,
        "nodes": nodes,
        "edges": list(edges.values()),
        "fixtures": fixtures,
        "transforms": transforms,
        "sop": {
            "kits": kits,
            "threshold": threshold,
            "priority": priority,
            "clearance": clearance,
            "text": "\n".join(f"{i}. {rule}" for i, rule in enumerate(rules, 1)),
        },
    }


def adjacency(s, closed=None):
    g = defaultdict(list)
    for a, b, w, _kind in s["edges"]:
        if closed is not None and (a, b) == tuple(closed):
            continue
        g[a].append((b, w))
        g[b].append((a, w))
    return g


def shortest(graph, start, end, avoid=(), hops=False):
    q = [(0, start, ())]
    seen = set()
    while q:
        d, node, prior = heappop(q)
        if node in seen:
            continue
        seen.add(node)
        path = prior + (node,)
        if node == end:
            return d, path
        for nxt, w in graph[node]:
            if nxt not in seen and nxt not in avoid:
                heappush(q, (d + (1 if hops else w), nxt, path))
    return 10**6, ()


def view(fixture, kind, r):
    m = P["perception"]
    fog = r.random() < P["sites"][kind]["obscured"]
    ok = r.random() < m["detection_obscured" if fog else "detection_clear"]
    result = {k: fixture[k] for k in ("via", "object", "label")}
    for attr in ("color", "damage"):
        value = fixture[attr]
        if r.random() < m["attribute_error_obscured" if fog else "attribute_error_clear"]:
            options = P["graph"]["colors" if attr == "color" else attr]
            value = r.choice([v for v in options if v != value])
        result[attr] = value if ok else "unknown"
    return {**result, "confidence": "low" if fog or not ok else "high"}


def cards(s, split):
    result = []
    deck = list(range(16))
    rng("sensor", s["name"], split, "deck").shuffle(deck)
    for idx, j in enumerate(deck):
        who = "Amber" if idx < 8 else "Birch"
        r = rng("sensor", s["name"], split, idx)
        f = s["fixtures"][j]
        result.append(
            {
                "who": who,
                "index": j,
                "symptom": r.choice(P["mission"]["symptoms"]),
                "scout": view(f, s["kind"], r),
                "explorer": view(f, s["kind"], r),
            }
        )
    return result
