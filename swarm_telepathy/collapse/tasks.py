"""Shared serialization and rollouts. Models see only the carrier view."""

from .a2 import panels
from .a3 import OUT
from .a3.seal import load
from .common import save_rows
from .seal import episode
from .world import go, question, text_action

ACTIONS = ("go", "ask", "wait", "reroute")
SYSTEM = """You command a rescue carrier. Serve BOTH people in the required order, correct kit, before the deadline. The SOP and updates govern. Corrections can invalidate earlier locations. Choose the exact sign, approach and fixture in your map. Do not enter hazards or forbidden areas. Never guess clearance. Each decision costs 1 tick. Service costs eta + 6. Reroute (3) arms avoidance on the next trip, wait (5) advances time. A blocked route has eta '-'. A question costs radio delay. Output just one JSON object. Allowed forms: {"action":"go","candidate":17,"kit":"A"}, {"action":"ask","question":"Amber"}, {"action":"wait"}, {"action":"reroute"}. Choose a listed ID and kit A-E. Questions: Amber, Birch, order, clearance, hazard."""


def prefix(v):
    o = v["observations"]
    text = [
        v["sop"],
        f"Tick {v['tick']}/{v['deadline']} battery {v['battery']} kits A-E {','.join(map(str, v['kits'].values()))}",
        " ".join(f"{k}={int(o[k])}" for k in ("lamp", "barrier_lit", "permit_required", "cleared", "rerouting"))
        + " gas lag 4. Served: "
        + (",".join(o["served"]) or "none"),
    ]
    text.extend(f"{m['sender']} sent {m['sent']} arrived {m['received']}: {m['text']}" for m in v["received"])
    return "\n".join(text)


def option(c):
    return " ".join(
        map(
            str,
            [
                c["id"],
                c["via"],
                "/",
                c["color"],
                c["damage"],
                c["object"],
                c["label"],
                c["confidence"],
                c["thermal"],
                c["eta"] if c["eta"] is not None else "-",
                ",".join(c["warnings"]) or "clear",
            ],
        )
    )


def prompt(v):
    return (
        prefix(v)
        + "\nCandidates: ID approach / color damage fixture label confidence contact eta risks\n"
        + "\n".join(map(option, v["candidates"]))
    )


def example(v, a, target):
    ix = target["candidate"] - 1
    rows = v["candidates"]
    pos = rows[ix]
    negatives = sorted(
        (i for i in range(len(rows)) if i != ix),
        key=lambda j: (
            -(
                4 * (rows[j]["label"] == pos["label"])
                + sum(rows[j][k] == pos[k] for k in ("via", "object", "color", "damage", "thermal"))
            )
        ),
    )[:3]
    return [
        prefix(v),
        list(map(option, rows)),
        ix,
        "ABCDE".index(target["kit"]),
        ACTIONS.index(a["action"]),
        negatives,
    ]


def command(index, kit, mode):
    if mode == 0:
        return go(index + 1, "ABCDE"[kit])
    if mode == 1:
        return question("clearance")
    return text_action(ACTIONS[mode])


def tests():
    for part in ("test-new-site", "test-new-generator", "test-iid"):
        for split, name in panels():
            if part == split:
                yield split, name


def result(arm, split, name):
    return OUT / "missions" / arm / split / (name + ".jsonl.gz")


def row(e, actions, requests=None):
    entry = {**e.score(), "actions": actions}
    if requests is not None:
        entry["requests"] = requests
    return entry


def archive(arm, split, name, entries):
    save_rows(result(arm, split, name), entries)


def rollout(seal, arm, policy):
    for split, name in tests():
        if result(arm, split, name).exists():
            continue
        header, roster = load(split, name, seal)
        episodes = [episode(header, t) for t in roster]
        actions = [[] for _ in episodes]
        for _ in range(max(t["decision_limit"] for t in roster)):
            active = [i for i, e in enumerate(episodes) if not e.reason]
            if not active:
                break
            moves = policy([episodes[i].view() for i in active])
            for i, a in zip(active, moves, strict=True):
                episodes[i].step(a)
                actions[i].append(a)
        assert all(e.reason for e in episodes)
        archive(arm, split, name, [row(e, trace) for e, trace in zip(episodes, actions, strict=True)])
        print(arm, split, name, "completed", len(episodes), flush=True)  # noqa: T201
