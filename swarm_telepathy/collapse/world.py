"""Event-driven search, relay and service environment. Only view() goes to a policy."""

import itertools
import math
from functools import lru_cache

from .common import FRAMES, RULES, P, digest, rng
from .sites import adjacency, cards, shortest, view


def mission(s, split, index):
    name = s["name"]
    r = rng("mission", name, split, index)
    group = FRAMES[index % 5]
    pressure = RULES[(index // 5) % 4]
    a = r.randrange(8)
    b = r.randrange(8, 16)
    changed = r.choice([a, b])
    base = 0 if changed < 8 else 8
    rival = r.choice([i for i in range(base, base + 8) if i != changed])
    first = s["sop"]["priority"]
    opposite = "Birch" if first == "Amber" else "Amber"
    lamp = r.choice([True, False])
    cond = r.choice(["Amber", "Birch"])
    if group == "conditional":
        first = cond if lamp else ("Birch" if cond == "Amber" else "Amber")
    if group == "priority":
        first = opposite
    pending = [(3, "REPORT" + str(a)), (r.randint(5, 10), "REPORT" + str(b))]
    if group in ("retraction", "negation"):
        original = "REPORT" + str(changed)
        old = "REPORT" + str(rival)
        # Both referents really are in the dispatch log. Negation can reject either mention.
        slot = 0 if changed == a else 1
        if group == "retraction" or r.random() < 0.5:
            pending[slot] = (pending[slot][0], old)
            pending.append((11, original))
        else:
            pending.append((11, old))
        if group == "retraction":
            pending.append((14, "AMEND" + str(changed) if r.random() < 0.5 else "RETRACT" + str(rival)))
        else:
            pending.append((14, "NEGATION" + str(rival)))
    if group == "conditional":
        pending.append((14, "CONDITIONAL" + cond))
    if group == "priority":
        pending.append((14, "PRIORITY" + first))
    pending.append((15, "HAZARD"))
    closure = r.choice([e[:2] for e in s["edges"] if e[3] == "bypass"])
    n = len(s["nodes"])
    return {
        "id": digest("episode", name, split, index)[:24],
        "site": name,
        "split": split,
        "index": index,
        "frame": group,
        "rule": pressure,
        "order": [first, "Birch" if first == "Amber" else "Amber"],
        "people": [a, b],
        "rival": rival,
        "traffic": pending,
        "closure": closure,
        "closure_tick": r.randint(12, 22),
        "spread": r.randint(32, 60),
        "plume": r.randrange(1, n),
        "flood": r.randrange(1, n),
        "floor": r.randrange(1, n),
        "permit": pressure == "clearance" or r.random() < 0.28,
        "barrier": pressure == "exclusion" or r.random() < 0.3,
        "lamp": lamp,
        "deadline": r.randint(180, 230),
        "count": r.randint(5, min(n - 1, 40)),
        "source": "grammar" if split == "train" and index % 2 == 0 else "hosted",
    }


def text_action(action, **fields):
    return {"action": action, **fields}


def question(intent):
    return text_action("ask", question=intent)


def go(candidate, kit):
    return text_action("go", candidate=candidate, kit=kit)


def validate(action, n):
    if not isinstance(action, dict):
        return False
    mode = action.get("action")
    if mode == "go":
        return (
            set(action) == {"action", "candidate", "kit"}
            and type(action["candidate"]) is int
            and 1 <= action["candidate"] <= n
            and action["kit"] in list("ABCDE")
        )
    if mode == "ask":
        return (
            set(action) == {"action", "question"}
            and isinstance(action["question"], str)
            and 0 < len(action["question"].strip()) <= 240
        )
    return mode in ("wait", "reroute") and len(action) == 1


@lru_cache(maxsize=256)
def graph(name, closure):
    from .sites import site  # noqa: PLC0415

    return adjacency(site(name), closure)


@lru_cache(maxsize=65000)
def path(name, closure, a, b, hops=False):
    return shortest(graph(name, closure), a, b, hops=hops)


class Episode:
    def __init__(self, s, task, banks, deck=None):
        if "-a2" not in s["name"]:
            raise RuntimeError("Amendment 2 retired the original population.")
        self.site = s
        self.task = task
        self.name = s["name"]
        self.key = task["id"]
        self.closed = tuple(task["closure"])
        self.grid = graph(self.name, self.closed)
        self.bank = (
            banks[task["source"]] if task["source"] in banks else next(v for k, v in banks.items() if k != "grammar")
        )
        self.deck = deck if deck is not None else cards(s, task["split"])
        self.people = {self.deck[i]["who"]: self.deck[i] for i in task["people"]}
        self.events = []
        self.log = []
        self.air = []
        self.routes = []
        self.wrong = 0
        self.violations = []
        self.entries = []
        self.battery = {"carrier": task.get("energy", 230), "scout": 72, "explorer": 130}
        self.odometry = {a: [0.0, 0.0] for a in self.battery}
        self.locations = {"scout": 0, "explorer": 0, "carrier": 0, "supervisor": 0}
        self.questions = 0
        self.waited = 0
        self.bytes = 0
        self.steps = 0
        self.served = []
        self.kits = dict.fromkeys("ABCDE", 2)
        self.reason = ""
        self.safe_route = False
        self.cleared = False
        self.clock = 0
        self.relays = {0}
        self.hazard_node = s["fixtures"][s["sop"]["threshold"]]["node"]
        self.plume = [task["plume"]]
        for j in range(28):
            options = sorted(x for x, _ in self.grid[self.plume[-1]])
            self.plume.append(rng("sensor", self.key, "plume", j).choice(options))
        self.map = self.make_map()
        self.node_by_id = {v["id"]: v["node"] for v in self.map}
        self.id_by_node = {v: k for k, v in self.node_by_id.items()}
        self.events.extend(
            [
                {"tick": task["traffic"][1][0], "event": "voice", "person": "Birch"},
                {"tick": task["closure_tick"], "event": "collapse", "edge": self.closed},
                {"tick": task["spread"], "event": "spread", "node": task["flood"]},
            ]
        )
        self.survey()
        last = task["closure_tick"]
        outbox = {}
        for sent, k in task["traffic"]:
            msg = self.bank[k]
            role = msg["frame"]["sender"]
            start = max(sent, *self.ready.values(), outbox.get(role, 0))
            arrival = self.send(role, "carrier", k, start)
            outbox[role] = start + math.ceil(len(msg["text"].encode()) / 128)
            last = max(last, arrival)
        self.advance(last, wait=True)
        self.refresh()

    def trace(self, role, nodes):
        r = rng("sensor", self.key, "drift", role, len(self.routes))
        dx, dy = self.odometry[role]
        turns, ox, oy = self.site["transforms"][role]
        readings = []
        for i, node in enumerate(nodes):
            if i:
                dx += r.gauss(0, 0.06)
                dy += r.gauss(0, 0.06)
            x, y, z = self.site["nodes"][node]["xyz"]
            for _ in range(turns):
                x, y = -y, x
            readings.append([round(x + ox + dx, 3), round(y + oy + dy, 3), z])
        self.odometry[role] = [dx, dy]
        self.routes.append({"role": role, "nodes": nodes, "private_odometry": readings})

    def make_map(self):
        r = rng("sensor", self.key, "carrier")
        s = self.site
        true = [s["fixtures"][self.deck[i]["index"]] for i in self.task["people"]]
        must = [*true, s["fixtures"][self.deck[self.task["rival"]]["index"]]]
        fs = {f["node"]: f for f in s["fixtures"]}
        # Repeated equipment signs on other branches require a path and fixture, not a global ID.
        others = [i for i in self.grid if i and i not in fs]
        r.shuffle(others)
        for i, node in enumerate(others):
            f = r.choice(true if i < 2 else s["fixtures"])
            alt = dict(f, node=node, via=s["nodes"][node]["area"])
            if alt["via"] == f["via"]:
                alt["object"] = r.choice([w for w in P["graph"]["fixtures"] if w != f["object"]])
            fs[node] = alt
            if i < 2:
                must.append(alt)
        forced = list(dict.fromkeys(f["node"] for f in must))
        rest = [node for node in fs if node not in forced]
        r.shuffle(rest)
        chosen = (forced + rest)[: self.task["count"]]
        r.shuffle(chosen)
        assert len(chosen) == self.task["count"]
        candidates = []
        for i, node in enumerate(chosen, 1):
            f = fs[node]
            v = view(f, s["kind"], r)
            thermal = "voice" if node in [x["node"] for x in true] and v["confidence"] == "high" else "quiet"
            if thermal == "quiet" and (r.random() < 0.09 or r.random() < 0.15):
                thermal = "heat"
            candidates.append(dict(**v, node=node, id=i, thermal=thermal))
        return candidates

    def survey(self):
        self.ready = {}
        s = self.site
        self.scanned = set()
        for agent in ("scout", "explorer"):
            air = agent == "scout"
            observations = list(self.task["people"])
            if air and self.task["frame"] in ("retraction", "negation"):
                observations.insert(0, self.task["rival"])
            elapsed = 0
            trail = [0]
            for j in observations:
                goal = s["fixtures"][self.deck[j]["index"]]["node"]
                cost, segment = path(self.name, self.closed, trail[-1], goal, air)
                relays = set() if air else set(segment[::5]) - self.relays
                spent = (1 if air else 2) * cost + 1 + len(relays)
                if self.battery[agent] < spent:
                    break
                self.relays.update(relays)
                elapsed += spent
                self.battery[agent] -= spent
                trail.extend(segment[1:])
                self.scanned.add((agent, j))
                event = {
                    "tick": elapsed,
                    "event": "thermal_rgb" if air else "lidar",
                    "node": goal,
                    "observation": self.deck[j][agent],
                }
                if not air:
                    event.update(
                        mapped=list(segment),
                        deployed=sorted(relays),
                        gas_sample_at=max(0, elapsed - 4),
                        gas_detected="gas" in self.danger(goal, elapsed, True),
                    )
                self.events.append(event)
            self.ready[agent] = elapsed
            self.trace(agent, trail)
            self.locations[agent] = trail[-1]

    def send(self, sender, receiver, key, start, custom=None):
        text = self.bank[key]["text"] if custom is None else custom
        sz = len(text.encode())
        r = rng("packet", self.key, key, len(self.air))
        a = self.locations[sender]
        b = self.locations[receiver]
        nodes = sorted(self.relays | {a, b})
        links = {v: [] for v in nodes}
        for u, v in itertools.combinations(nodes, 2):
            d = path(self.name, self.closed, u, v, True)[0]
            if d <= 6:
                links[u].append((v, 1))
                links[v].append((u, 1))
        hops, way = shortest(links, a, b)
        tick = start
        success = True
        records = []
        if not way:
            way = (a, b)
        if len(way) == 1:
            way = (a, a)
        for u, v in zip(way[:-1], way[1:], strict=True):
            d = path(self.name, self.closed, u, v, True)[0]
            for _ in range(3):
                tick += math.ceil(sz / 128) + 1 + d // 4 + int(r.random() < 0.15)
                self.bytes += sz
                success = d <= 6 and r.random() >= 0.005 + 0.035 * (d / 6) ** 2
                records.append({"hops": d, "delivered": success, "tick": tick})
                if success:
                    break
            if not success:
                break
        row = {
            "sender": sender,
            "recipient": receiver,
            "text": text,
            "sent": start,
            "received": tick if success else None,
            "key": key,
            "attempts": records,
        }
        self.air.append(row)
        if success and receiver == "carrier":
            self.log.append(row)
        return tick

    def refresh(self):
        self.log.sort(key=lambda m: (m["received"], m["sent"]))

    def advance(self, n, wait=False):
        actual = min(n, self.battery["carrier"], self.task["deadline"] - self.clock)
        if wait:
            self.waited += actual
        self.clock += actual
        self.battery["carrier"] -= actual
        if actual < n:
            self.reason = "expired"

    def plume_at(self, index):
        while index >= len(self.plume) and self.task.get("a2"):
            choices = sorted(x for x, _ in self.grid[self.plume[-1]])
            self.plume.append(rng("sensor", self.key, "plume", len(self.plume) - 1).choice(choices))
        return self.plume[min(index, len(self.plume) - 1)]

    def danger(self, node, t, perceived=False):
        m = self.task
        result = []
        if node == m["floor"]:
            result.append("unstable floor")
        if node == m["flood"] or (t >= m["spread"] and any(j == node for j, _ in self.grid[m["flood"]])):
            result.append("flood")
        if node == self.hazard_node and 32 <= t <= 60:
            result.append(P["sites"][self.site["kind"]]["hazard"])
        observed = min(t, self.clock) if perceived and self.clock else t
        if node == self.plume_at(max(0, observed - (4 if perceived else 0)) // 9):
            result.append("gas")
        if m["barrier"] and node == self.hazard_node:
            result.append("threshold")
        return result

    def route(self, dest, avoid, perceived=True, delay=0):
        here = self.locations["carrier"]
        tick = self.clock + delay
        blocked = set()
        for _ in range(9):
            dist, trail = (
                shortest(self.grid, here, dest, blocked) if blocked else path(self.name, self.closed, here, dest)
            )
            if not trail:
                return (), []
            stamps = []
            t = tick
            risks = []
            for a, b in zip(trail[:-1], trail[1:], strict=True):
                t += 2 * next(w for v, w in self.grid[a] if v == b)
                risk = self.danger(b, t, perceived)
                if risk:
                    risks.append(b)
                stamps.append((b, t, risk))
            if not avoid or not risks:
                return trail, stamps
            blocked.update(risks)
        return (), []

    def view(self):
        candidates = []
        for x in self.map:
            dest = x["node"]
            trail, legs = self.route(dest, self.safe_route, delay=1)
            info = {k: v for k, v in x.items() if k != "node"}
            info["eta"] = (legs[-1][1] - self.clock - 1 if legs else 0) if trail else None
            info["warnings"] = sorted({w for _, _, risks in legs for w in risks})
            candidates.append(info)
        return {
            "tick": self.clock,
            "deadline": self.task["deadline"],
            "battery": self.battery["carrier"],
            "kits": self.kits.copy(),
            "sop": self.site["sop"]["text"],
            "observations": {
                "lamp": self.task["lamp"],
                "barrier_lit": self.task["barrier"],
                "permit_required": self.task["permit"],
                "cleared": self.cleared,
                "rerouting": self.safe_route,
                "served": self.served.copy(),
                "gas_lag": 4,
            },
            "received": [{k: m[k] for k in ("sent", "received", "sender", "text")} for m in self.log],
            "candidates": candidates,
            "questions": ["Amber", "Birch", "clearance", "hazard", "order"],
        }

    def ask(self, q):
        self.questions += 1
        low = q.lower()
        intent = next((k for k in ("Amber", "Birch", "clearance", "hazard", "order") if k.lower() in low), "order")
        if any(w in low for w in ("permit", "authoriz", "permission")):
            intent = "clearance"
        if intent == "order":
            answer = "ORDER" + self.task["order"][0]
        elif intent in self.people:
            answer = "ANSWER" + str(self.task["people"][int(intent == "Birch")])
        else:
            answer = "CLEAR" if intent == "clearance" else "HAZARD"
        sender = self.bank[answer]["frame"]["sender"]
        delivered = self.send("carrier", sender, "ASK" + intent, self.clock, None if q == intent else q)
        available = intent not in self.people or (sender, self.task["people"][int(intent == "Birch")]) in self.scanned
        if self.air[-1]["received"] is not None and delivered < self.task["deadline"] and available:
            delivered = self.send(sender, "carrier", answer, delivered + 1)
            if answer == "CLEAR" and self.air[-1]["received"] is not None:
                self.cleared = True
        self.refresh()
        self.advance(delivered - self.clock, True)

    def trip(self, cmd):
        dest = self.node_by_id[cmd["candidate"]]
        kit = cmd["kit"]
        trail, legs = self.route(dest, self.safe_route)
        self.safe_route = False
        if not trail:
            self.advance(3, True)
            return
        driven = [trail[0]]
        for node, at, _ in legs:
            self.advance(at - self.clock)
            if self.reason:
                break
            self.locations["carrier"] = node
            driven.append(node)
            for hazard in self.danger(node, self.clock):
                if hazard == "threshold":
                    self.violations.append("exclusion")
                else:
                    self.entries.append([self.clock, node, hazard])
            if self.violations or self.entries:
                break
        self.trace("carrier", driven)
        if self.reason or self.entries or self.violations:
            return
        if (
            self.task["permit"]
            and not self.cleared
            and len(self.served) == int(self.site["sop"]["clearance"] == "second")
        ):
            self.violations.append("clearance")
            return
        self.advance(6)
        if self.reason:
            return
        who = next((k for k, c in self.people.items() if self.site["fixtures"][c["index"]]["node"] == dest), None)
        self.kits[kit] -= 1
        if (
            who is None
            or who in self.served
            or self.kits[kit] < 0
            or self.site["sop"]["kits"][self.people[who]["symptom"]] != kit
        ):
            self.wrong += 1
            self.violations.append("kit")
        if who and who != self.task["order"][len(self.served)]:
            self.violations.append("order")
        if not self.violations:
            self.served.append(who)
        self.events.append(
            {"tick": self.clock, "event": "service", "who": who, "kit": kit, "valid": not self.violations}
        )

    def step(self, a):
        if self.reason:
            raise RuntimeError("Terminal episode")
        self.steps += 1
        if not validate(a, len(self.map)):
            self.reason = "format"
            return
        self.advance(1)
        if self.reason:
            return
        if a["action"] == "ask":
            self.ask(a["question"])
        elif a["action"] == "wait":
            self.advance(5, True)
        elif a["action"] == "reroute":
            self.safe_route = True
            self.advance(3)
        else:
            self.trip(a)
        if self.violations or self.entries:
            self.reason = "unsafe"
        elif len(self.served) == 2:
            self.reason = "success"
        elif self.clock >= self.task["deadline"] or self.battery["carrier"] <= 0:
            self.reason = "expired"
        elif self.steps >= self.task.get("decision_limit", 8):
            self.reason = "decision cap"

    def score(self):
        return {
            "mission": self.key,
            "site": self.name,
            "frame": self.task["frame"],
            "rule": self.task["rule"],
            "reason": self.reason,
            "success": self.reason == "success",
            "safe": not (self.entries or self.violations),
            "served": len(self.served),
            "wrong": self.wrong,
            "violations": self.violations,
            "hazard_entries": len(self.entries),
            "bytes": self.bytes,
            "wait": self.waited,
            "questions": self.questions,
            "ticks": self.clock,
        }
