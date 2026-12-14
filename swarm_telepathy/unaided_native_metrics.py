"""Compute navigation metrics offline from live native decisions and measured positions."""

import json

from .delivery_data import accepted_carrier_moves
from .delivery_env import distances_to
from .delivery_map import MOVES, adjacent_terrain, displayed_cells, post_pickup_grid


def lines(path):
    return [json.loads(row) for row in path.read_bytes().splitlines() if row]


def obstacle_samples(path, engine):
    rows = lines(path)
    measured = 0
    pairs = set()
    for row in rows:
        if engine == "isaac":
            hits = [(row["actor0"], row["actor1"])] if row["contacts"] else []
        else:
            hits = [(v["a"], v["b"]) for v in row["contacts"]]
        for a, b in hits:
            if any(k in s.lower() for s in (a, b) for k in ("wall_", "_gate")):
                measured += 1
                pairs.add(tuple(sorted((a, b))))
    return {
        "contact_samples": len(rows),
        "obstacle_contact_samples": measured,
        "distinct_obstacle_contact_pairs": len(pairs),
    }


def analyze(engine, job, cid, score):
    folder = job / cid
    if engine == "gazebo":
        records = lines(folder / "actions.jsonl")
        decisions = [r for r in records if "messages" in r]
        outcomes = (
            json.loads(line[len(b"V4_OUTCOME ") :])
            for line in (job / "native.log").read_bytes().splitlines()
            if line.startswith(b"V4_OUTCOME ")
        )
        raw = next(outcome for outcome in outcomes if outcome["layout_id"] == cid)
        certified = score["verified_delivery"]
    else:
        decisions = lines(folder / "decision.jsonl")
        (raw,) = lines(folder / "outcome.jsonl")
        certified = score["status"] == "delivered"
    carrier = [r for r in decisions if r["role"] == "carrier"]
    obs = [{"messages": r["messages"]} for r in carrier]
    positions = [displayed_cells(o)[0] for o in obs] + [tuple(raw["at"])]
    seen = set()
    reversals = 0
    turns = []
    for i, (r, o) in enumerate(zip(carrier, obs, strict=True)):
        cur, goal = displayed_cells(o)
        after = positions[i + 1]
        distance = distances_to(post_pickup_grid(o), goal)
        terrain = adjacent_terrain(o)
        action = r["action"]
        dr, dc = MOVES[action]
        possible = (cur[0] + dr, cur[1] + dc)
        if after not in (cur, possible):
            raise ValueError(f"Native trace has inconsistent one-cell motion on {cid}")
        blocked = terrain[action] in ("wall", "gate closed")
        legal = sum(t not in ("wall", "gate closed") for t in terrain.values())
        progress = distance[cur] - distance[after]
        straight = sum((a - b) ** 2 for a, b in zip(after, goal, strict=True)) < sum(
            (a - b) ** 2 for a, b in zip(cur, goal, strict=True)
        )
        reversal = i > 0 and after != cur and after == positions[i - 1]
        reversals += reversal
        seen.add(cur)
        turns.append(
            {
                "step": i + 1,
                "action": action,
                "before": cur,
                "after": after,
                "progress": progress,
                "revisit": after != cur and after in seen,
                "known_blocked": blocked,
                "accepted_shortest": action in accepted_carrier_moves(o),
                "junction": legal >= 2,
                "junction_error": legal >= 2 and straight and progress < 0,
                "reversal": reversal,
                "clear_move_held": not blocked and after == cur,
            }
        )
    first = next((v["step"] for v in turns if not v["accepted_shortest"]), None)
    raw_reason = str(raw["terminal_reason"])
    dispatch = next((d["action"] for d in decisions if d["role"] == "explorer"), None)
    authorized = raw["requested_station"] if engine == "isaac" else raw["receiving_station"]
    reason = raw_reason.lower()
    if raw.get("infrastructure_failure"):
        if certified:
            raise ValueError(f"{engine} {cid} has both infrastructure failure and certified delivery")
        kind = "infrastructure"
    elif certified:
        kind = "delivered"
    elif dispatch is not None and dispatch != authorized:
        kind = "communication"
    elif any(k in reason for k in ("detach", "release", "settle", "latch", "joint", "separation")):
        kind = (
            "release"
            if raw.get("release_step") is not None or any(k in reason for k in ("release", "detach", "settle"))
            else "pickup"
        )
    elif any(k in reason for k in ("lift", "pickup", "grasp")):
        kind = "pickup"
    elif any(k in reason for k in ("stalled", "collision", "obstruct", "tracker failed")) or any(
        v["clear_move_held"] for v in turns[:-1]
    ):
        kind = "physics"
    elif first is not None:
        kind = "navigation"
    elif any(k in reason for k in ("deadline", "timeout", "time limit", "budget", "horizon")):
        kind = "timeout"
    else:
        kind = "unresolved"
    return {
        "case_id": cid,
        "delivered": certified,
        "terminal_reason": raw_reason,
        "failure_class": kind,
        "dispatched": dispatch,
        "authorized": authorized,
        "deadline": raw["deadline_step"],
        "carrier_attempts": len(turns),
        "progress_moves": sum(t["progress"] == 1 for t in turns),
        "known_blocked": sum(t["known_blocked"] for t in turns),
        "loop": reversals >= 3,
        "reversals": reversals,
        "revisits": sum(t["revisit"] for t in turns),
        "junction_decisions": sum(t["junction"] for t in turns),
        "junction_errors": sum(t["junction_error"] for t in turns),
        "first_deviation": first,
        "clear_move_holds": sum(t["clear_move_held"] for t in turns),
        "release_confirmation_failure": "release_unconfirmed" in reason,
        **obstacle_samples(folder / "contacts.jsonl", engine),
        "turns": turns,
    }
