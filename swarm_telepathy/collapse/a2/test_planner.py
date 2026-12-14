"""Hand-built graph and independent enumeration via Episode.step only."""

import unittest
from collections import defaultdict
from copy import deepcopy
from unittest.mock import patch

from ..controls import REROUTE, WAIT
from ..sites import shortest
from ..world import Episode, go, question
from .generate import derive
from .planner import INTENTS, ask_classes, payload, plan, replay


def fixture(edges=((0, 1), (1, 2)), *, clearance=None, barrier=False, threshold=7, flood=8, spread=60, gas=None):
    e = Episode.__new__(Episode)
    e.grid = defaultdict(list)
    for i, j in edges:
        e.grid[i].append((j, 1))
        e.grid[j].append((i, 1))
    e.site = {
        "kind": "mine",
        "fixtures": [{"node": i} for i in [1, 2]],
        "sop": {"clearance": clearance, "kits": {"x": "A", "y": "B"}},
    }
    e.name = e.key = "fixture"
    e.closed = (0, 2)
    e.clock = 20
    e.people = {"Amber": {"symptom": "x", "index": 0}, "Birch": {"symptom": "y", "index": 1}}
    e.locations = dict.fromkeys(("carrier", "scout", "explorer", "supervisor"), 0)
    e.battery = {"carrier": 80}
    e.relays = {0}
    e.hazard_node = threshold
    e.task = {
        "deadline": 100,
        "order": ["Amber", "Birch"],
        "people": [0, 1],
        "decision_limit": 8,
        "closure_tick": 20,
        "permit": bool(clearance),
        "barrier": barrier,
        "spread": spread,
        "flood": flood,
        "floor": 9,
    }
    e.plume = gas or [7] * 20
    e.map = [1, 2]
    e.node_by_id = e.id_by_node = {1: 1, 2: 2}
    e.bank = {
        k: {"text": k, "frame": {"sender": "explorer"}}
        for k in ["ANSWER0", "ANSWER1", "ORDERAmber", "CLEAR", "HAZARD", *["ASK" + i for i in INTENTS]]
    }
    e.scanned = {("explorer", 0), ("explorer", 1)}
    e.questions = e.bytes = e.steps = e.waited = e.wrong = 0
    e.kits = dict.fromkeys("ABCDE", 2)
    e.log = []
    e.air = []
    e.served = []
    e.events = []
    e.entries = []
    e.violations = []
    e.reason = ""
    e.cleared = e.safe_route = False
    e.trace = lambda *_: None
    return e


def exhaustive(e, deadline, cap):
    # Independent depth-first search. Each remaining service needs at least 9
    # ticks on these distinct unit-edge destinations. Every question costs
    # at least its request length plus 2. Try every feasible serialization bin.
    best = (deadline + 1, cap + 1)

    def visit(x):
        nonlocal best
        if x.reason == "success":
            best = min(best, (x.clock, x.steps))
            return
        left = 2 - len(x.served)
        slack = min(deadline, best[0]) - x.clock - 9 * left
        if x.reason or slack < 0 or x.steps + left > cap:
            return
        actions = [go(i, k) for i in (1, 2) for k in "ABCDE"]
        if x.steps + left < cap:
            actions.extend([WAIT, REROUTE])
            actions.extend(question(payload(q, n)) for n in range(1, slack - 1) for q in INTENTS)
        for act in actions:
            y = deepcopy(x)
            y.step(act)
            visit(y)

    visit(e)
    return best if best[0] <= deadline else None


class TestPlanner(unittest.TestCase):
    def check(self, e, expected=None, cap=3, deadline=49):
        def distance(_name, _closure, a, b, hops=False):
            return shortest(e.grid, a, b, hops=hops)

        with patch("swarm_telepathy.collapse.world.path", distance):
            sol = plan(e, deadline=deadline, decisions=cap)
            pair = (sol["tick"], sol["decisions"]) if sol else None
            self.assertEqual(pair, exhaustive(e, deadline, cap))
            if expected is not None:
                self.assertEqual(pair, expected)
            if sol:
                self.assertEqual(plan(e)["tick"], sol["tick"])
                self.assertTrue(replay(e, sol))
                self.assertEqual(e.served, ["Amber", "Birch"])
            return sol

    def test_direct_and_limits(self):
        self.check(fixture(), (38, 2))
        self.assertIsNone(self.check(fixture(), deadline=37))
        self.assertIsNone(self.check(fixture(clearance="first"), cap=2))
        e = fixture()
        e.battery["carrier"] = 17
        self.assertIsNone(self.check(e))

    def test_clearance(self):
        for when in ["first", "second"]:
            e = fixture(clearance=when)
            self.check(e)
            self.assertTrue(e.cleared)
        e = fixture(clearance="second")
        with patch(
            "swarm_telepathy.collapse.world.path", lambda a, b, c, d, hops=False: shortest(e.grid, c, d, hops=hops)
        ):
            e.step(question("clearance"))
            e.step(go(1, "A"))
            e.step(go(2, "B"))
            self.assertEqual(e.reason, "success")

    def test_threshold_and_closure(self):
        self.assertIsNone(self.check(fixture(threshold=1, barrier=True)))
        self.assertIsNone(self.check(fixture(edges=((0, 1),))))
        self.check(fixture(edges=((0, 3), (3, 1), (0, 4), (4, 5), (5, 1), (1, 2)), barrier=True, threshold=3), (46, 3))

    def test_moving_gas(self):
        # Gas hits node 1 on tick 23 then leaves at tick 27.
        # A reroute at tick 24 still sees stale gas. A six-tick wait wins.
        self.check(fixture(gas=[7, 7, 1] + [7] * 20), (44, 3))
        self.check(fixture(gas=[7, 7, 7, 2] + [7] * 20), (42, 3))

    def test_spread(self):
        edges = ((0, 1), (1, 2), (2, 8))
        self.check(fixture(edges, flood=8, spread=33), (38, 2))
        self.assertIsNone(self.check(fixture(edges, flood=8, spread=32)))

    def test_expanded_limits(self):
        for tick, battery in [(229, 230), (230, 230), (231, 278), (292, 351)]:
            t = {"id": "limit" + str(tick)}
            derive(t, {"tick": tick, "decisions": 6})
            self.assertEqual(t["energy"], battery)
            self.assertEqual(t["decision_limit"], 10)
            self.assertGreaterEqual(t["deadline"], tick)
            self.assertLessEqual(t["deadline"], battery)

    def test_question_timing(self):
        e = fixture(clearance="second")
        e.task["deadline"] = 500
        e.battery["carrier"] = 500
        e.bank["ASKAmber"]["text"] = "Amber?" * 35
        e.locations["explorer"] = 2
        with patch(
            "swarm_telepathy.collapse.world.path", lambda a, b, c, d, hops=False: shortest(e.grid, c, d, hops=hops)
        ):
            for packets in (0, 1, 7, 9):
                e.air = [None] * packets
                for delay, stride, ack, count, intent, natural in ask_classes(e, 0, packets):
                    for length in (1, 2, 4, 10):
                        x = deepcopy(e)
                        cmd = question(intent if length == natural else payload(intent, length))
                        x.step(cmd)
                        self.assertEqual(
                            (x.clock - e.clock, x.cleared, len(x.air)), (delay + (length - 1) * stride, ack, count)
                        )

    def test_second_without_grant(self):
        e = fixture(clearance="second")
        with patch(
            "swarm_telepathy.collapse.world.path", lambda a, b, c, d, hops=False: shortest(e.grid, c, d, hops=hops)
        ):
            e.step(go(1, "A"))
            self.assertFalse(e.reason)
            e.step(go(2, "B"))
            self.assertEqual(e.violations, ["clearance"])

    def test_early_grant_never_waives_threshold(self):
        e = fixture(clearance="first", barrier=True, threshold=1)
        with patch(
            "swarm_telepathy.collapse.world.path", lambda a, b, c, d, hops=False: shortest(e.grid, c, d, hops=hops)
        ):
            e.step(question("clearance"))
            self.assertTrue(e.cleared)
            e.step(go(1, "A"))
            self.assertIn("exclusion", e.violations)
