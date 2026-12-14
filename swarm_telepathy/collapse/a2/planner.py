"""Exact search of the scorer's carrier actions, including the radio's timing equivalence classes."""

from copy import copy
from heapq import heappop, heappush
from itertools import count
from math import ceil, inf
from typing import NamedTuple

from ..controls import REROUTE, WAIT
from ..sites import shortest
from ..world import go, question, validate

INTENTS = ("Amber", "Birch", "order", "hazard", "clearance")


class State(NamedTuple):
    tick: int
    served: int
    cleared: bool
    armed: bool
    packets: int


def target(e, phase):
    person = e.task["order"][phase]
    card = e.people[person]
    node = e.site["fixtures"][card["index"]]["node"]
    return node, go(e.id_by_node[node], e.site["sop"]["kits"][card["symptom"]])


def payload(intent, units):
    # validate() limits stripped length. Trailing spaces still consume radio time.
    s = "Confirm " + intent + "?"
    if units == 1:
        return s
    want = 128 * (units - 1) + 1
    return s + " " * (want - len(s))


def ask_classes(e, at, packets):
    # The scorer keys link losses and delays on intent and packet count, never wording.
    # Only request serialization scales with UTF-8 length. Responses and packet counts
    # are invariant for a delivered request that can finish before the horizon.
    classes = []
    for intent in INTENTS:
        tmp = copy(e)
        tmp.locations = {**e.locations, "carrier": at}
        tmp.battery = {**e.battery, "carrier": 10**6}
        tmp.task = {**e.task, "deadline": 10**6}
        tmp.air = [None] * packets
        tmp.log = []
        tmp.cleared = False
        tmp.clock = 1
        tmp.ask(intent)
        packet = tmp.air[packets]
        tries = len(packet["attempts"])
        natural = ceil(len(packet["text"].encode()) / 128)
        classes.append((tmp.clock - (natural - 1) * tries, tries, tmp.cleared, len(tmp.air), intent, natural))
    return tuple(classes)


def plan(e, *, deadline=None, decisions=None, standard_questions_only=False):
    """Plan from the start of carrier control. None means no artificial construction limit.

    Service order fixes inventory and position given the service count. Odometry, previous
    wording and link bytes cannot change subsequent physical transitions. At equal state,
    fewer actions weakly dominates. Time is never merged across gas or link phases.
    """
    if e.reason or e.served or e.steps or e.clock < e.task["closure_tick"]:
        raise ValueError("Expected initial post-closure carrier observation")
    finalized = "decision_limit" in e.task
    limit = inf if deadline is None else min(deadline, e.clock + e.battery["carrier"])
    cap = inf if decisions is None else decisions
    if finalized:
        limit = min(limit, e.task["deadline"], e.clock + e.battery["carrier"])
        cap = min(cap, e.task["decision_limit"])
    goals = [target(e, i) for i in range(2)]
    nodes = [e.locations["carrier"], goals[0][0], goals[1][0]]
    required = int(e.site["sop"]["clearance"] == "second") if e.task["permit"] else -1
    obstacles = {e.task["floor"], e.task["flood"]}
    if e.task["barrier"]:
        obstacles.add(e.hazard_node)
    if any(n in obstacles for n in nodes[1:]):
        return None
    legs = []
    for src, dest in zip(nodes[:-1], nodes[1:], strict=True):
        cost, path = shortest(e.grid, src, dest, obstacles)
        if not path:
            return None
        legs.append(2 * cost + 7)
    lower = (sum(legs), legs[1], 0)
    # A* lower bound ignores moving gas, future spread and temporary warnings.
    todo = []
    seen = {}
    serial = count()
    radio = {}
    drive = {}
    blocked = {}
    tmp = copy(e)
    tmp.locations = dict(e.locations)

    def enqueue(s, path):
        need = int(s.served <= required and not s.cleared)
        steps = len(path)
        bound = s.tick + lower[s.served] + 6 * need
        depth = steps + 2 - s.served + need
        if bound > limit or depth > cap or seen.get(s, inf) <= steps:
            return
        seen[s] = steps
        heappush(todo, (bound, depth, next(serial), s, path, 0))

    def enqueue_radio(s, path, offset):
        bound = (
            s.tick
            + lower[s.served]
            + min(
                delay + (offset - 1) * stride + 6 * int(s.served <= required and not (s.cleared or grant))
                for delay, stride, grant, *_ in radio[s.served, s.packets]
            )
        )
        depth = len(path) + 3 - s.served
        if bound <= limit and depth <= cap:
            heappush(todo, (bound, depth, next(serial), s, path, offset))

    start = State(e.clock, 0, e.cleared, e.safe_route, len(e.air))
    enqueue(start, ())
    while todo:
        _, _, _, s, path, offset = heappop(todo)
        tick, phase, clear, armed, size = s
        if seen[s] < len(path):
            continue
        if phase == 2:
            return {"tick": tick, "actions": list(path), "decisions": len(path)}
        here = nodes[phase]
        if offset:
            # Enumerate arbitrarily long valid messages lazily. Lower bound of
            # each queued suffix includes its cheapest possible packet delay.
            classes = radio[phase, size]
            for delay, stride, grant, number, intent, natural in classes:
                for n in range(offset, offset + 4):
                    stop = tick + delay + (n - 1) * stride
                    request = question(intent if n == natural else payload(intent, n))
                    enqueue(State(stop, phase, clear or grant, armed, number), path + (request,))
            enqueue_radio(s, path, offset + 4)
            continue
        tmp.locations["carrier"] = here
        tmp.clock = tick + 1
        dest, action = goals[phase]
        key = (phase, tick, armed)
        if key not in drive:
            trail, stamps = tmp.route(dest, armed)
            safe = bool(trail) and not any(tmp.danger(node, t) for node, t, _ in stamps)
            drive[key] = ((stamps[-1][1] if stamps else tmp.clock) + 6 if safe else None, bool(trail))
        finish, exists = drive[key]
        if finish is not None and (clear or phase != required):
            enqueue(State(finish, phase + 1, clear, False, size), path + (action,))
            if phase == 1 and finish == tick + lower[phase]:
                continue
        # A wrong delivery can never lead to a success. The only other go
        # successor is a blocked attempt, which burns four ticks and disarms.
        if armed:
            if key not in blocked:
                invalid = None if exists else action
                if invalid is None:
                    for ident, node in e.node_by_id.items():
                        if not tmp.route(node, True)[0]:
                            invalid = go(ident, action["kit"])
                            break
                blocked[key] = invalid
            if blocked[key] is not None:
                enqueue(State(tick + 4, phase, clear, False, size), path + (blocked[key],))
        enqueue(s._replace(tick=tick + 4, armed=True), path + (REROUTE,))
        enqueue(s._replace(tick=tick + 6), path + (WAIT,))
        if (phase, size) not in radio:
            radio[phase, size] = ask_classes(e, here, size)
        if standard_questions_only:
            for delay, stride, grant, number, intent, natural in radio[phase, size]:
                stop = tick + delay + (natural - 1) * stride
                enqueue(State(stop, phase, clear or grant, armed, number), path + (question(intent),))
        else:
            enqueue_radio(s, path, 1)
    return None


def replay(e, solution):
    for action in solution["actions"]:
        if e.reason or not validate(action, len(e.map)):
            raise ValueError("Illegal plan")
        e.step(action)
    return e.reason == "success" and e.clock == solution["tick"] and e.steps == solution["decisions"]
