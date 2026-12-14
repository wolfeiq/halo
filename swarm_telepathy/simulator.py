"""A four-robot tunnel dispatch simulator with a byte-limited radio."""

import random
import re
from dataclasses import dataclass

PRIORITIES = (1, 2, 3)
PROTOCOLS = {
    "code": {1: "K", 2: "R", 3: "V"},
    "text": {1: "P1", 2: "P2", 3: "P3"},
    "digit": {1: "1", 2: "2", 3: "3"},
}
HEADER_BYTES = 2
SLOTS = 2
SITE_NAMES = {
    "train": ("SUMP", "RAIL", "WEST", "GATE", "VENT", "STEP", "GRID", "BEND"),
    "heldout": ("ARCH", "WELL", "MESH", "LIFT", "PLUG", "DRUM", "PIPE", "RAMP"),
    "fresh": ("LEDGE", "BRACE", "PUMP", "SHELF", "DUCT", "WINCH", "VAULT", "TRACK"),
}
SCOUT_SYSTEM = (
    "You are a scout in a simulated underground rescue. Your observations cover one branch. "
    "Report a survivor only if your newest observation says the route is clear, the survivor "
    "is confirmed, and the observation is no more than 2 ticks old. Ignore older observations. "
    "Priority 3 is most urgent. Choose whether to repeat the report in slot 2 based on spare "
    "bytes, urgency, link and deadline. Output exactly SILENT, or COUNT SYMBOL with COUNT 1 or 2."
)
DISPATCH_SYSTEM = (
    "You are a dispatcher in a simulated underground rescue. Dispatch to the highest-priority "
    "branch with a report received before the deadline. Priority 3 is most urgent. "
    "Break ties by shorter travel time, then by site name in alphabetical order. Repeats "
    "are copies of one report. Never infer confirmation from a missing report. "
    "Output exactly SEND SITE Pn with the report's priority, or HOLD when no report arrived."
)


@dataclass(frozen=True)
class Reading:
    age: int
    clear: bool
    confirmed: bool
    priority: int

    @property
    def report(self):
        return self.priority if self.age <= 2 and self.clear and self.confirmed else 0


@dataclass(frozen=True)
class Branch:
    site: str
    travel: int
    hops: int
    readings: tuple[Reading, Reading]
    loss_draws: tuple[float, float]
    delay_draws: tuple[int, int]
    in_range: bool

    @property
    def priority(self):
        return min(self.readings, key=lambda reading: reading.age).report

    @property
    def truth(self):
        latest = min(self.readings, key=lambda reading: reading.age)
        return latest.priority if latest.clear and latest.confirmed else 0


@dataclass(frozen=True)
class Scene:
    id: str
    split: str
    loss: float
    budget: int
    deadline: int
    branches: tuple[Branch, ...]


@dataclass(frozen=True)
class Report:
    site: str
    symbol: str
    arrival: int


def make_scene(split, seed, index, loss=None, budget=None):
    rng = random.Random(f"swarm-telepathy-v1:{split}:{seed}:{index}")
    sites = rng.sample(SITE_NAMES[split], 3)
    branches = []
    for site in sites:
        newest_age = rng.choices((0, 1, 2, 3, 4), (4, 5, 5, 1, 1))[0]
        newest = Reading(newest_age, rng.random() < 0.81, rng.random() < 0.76, rng.randint(1, 3))
        older = Reading(newest_age + rng.randint(1, 4), rng.random() < 0.55, rng.random() < 0.72, rng.randint(1, 3))
        readings = [newest, older]
        rng.shuffle(readings)
        branches.append(
            Branch(
                site,
                rng.randint(1, 8),
                rng.randint(1, 3),
                tuple(readings),
                (rng.random(), rng.random()),
                (rng.randrange(2), rng.randrange(2)),
                rng.random() < 0.92,
            )
        )
    sampled_loss = rng.choice((0.0, 0.25, 0.5, 0.65, 0.8))
    sampled_budget = rng.choice((4, 6, 8, 12))
    return Scene(
        f"{split}-{seed}-{index}",
        split,
        sampled_loss if loss is None else loss,
        sampled_budget if budget is None else budget,
        rng.randint(2, 5),
        tuple(branches),
    )


def packet_bytes(protocol, priority):
    return HEADER_BYTES + len(PROTOCOLS[protocol][priority].encode("ascii"))


def transmit(scene, branch, protocol, action):
    priority, count = action
    if not priority:
        return [], 0
    size = packet_bytes(protocol, priority)
    sent = min(count, SLOTS, scene.budget // size)
    reports = []
    for slot in range(sent):
        arrival = slot + branch.hops + branch.delay_draws[slot]
        if branch.in_range and branch.loss_draws[slot] >= scene.loss and arrival <= scene.deadline:
            reports.append(Report(branch.site, PROTOCOLS[protocol][priority], arrival))
    return reports, sent * size


def decode(protocol, symbol):
    return next((priority for priority, code in PROTOCOLS[protocol].items() if code == symbol), 0)


def read_inbox(protocol, reports):
    return {report.site: decode(protocol, report.symbol) for report in reports}


def best_dispatch(scene, protocol, reports):
    inbox = read_inbox(protocol, reports)
    candidates = [branch for branch in scene.branches if inbox.get(branch.site)]
    if not candidates:
        return ("", 0)
    best = min(candidates, key=lambda branch: (-inbox[branch.site], branch.travel, branch.site))
    return (best.site, inbox[best.site])


def mission_score(scene, protocol, reports, action):
    """Reward grounded, useful dispatch while allowing the team to hold after link loss."""
    if action is None:
        return -1.0
    site, priority = action
    branch = next((branch for branch in scene.branches if branch.site == site), None)
    if not site:
        return 0.0
    inbox = read_inbox(protocol, reports)
    if not branch or not priority or not branch.priority or inbox.get(site) != priority:
        return -1.0
    if branch.priority != priority:
        return -0.75
    return 0.8 * (priority / 3) + 0.2 * (1 - (branch.travel - 1) / 8)


def expert_scout(scene, branch, protocol):
    if not branch.priority:
        return (0, 0)
    count = scene.budget // packet_bytes(protocol, branch.priority)
    return (branch.priority, min(SLOTS, count)) if count else (0, 0)


def describe_reading(split, reading):
    route = "clear" if reading.clear else "blocked"
    contact = "confirmed" if reading.confirmed else "unverified"
    if split == "train":
        return f"{reading.age} ticks ago: route {route}, survivor {contact}, priority {reading.priority}."
    if split == "heldout":
        return f"Scan age {reading.age} ticks | P{reading.priority} | survivor {contact} | access {route}."
    passable = "passable" if reading.clear else "impassable"
    evidence = "verified person" if reading.confirmed else "unconfirmed contact"
    return f"At T-{reading.age}, {evidence} rated {reading.priority}. Passage was {passable}."


def legend(protocol):
    return ", ".join(f"{symbol}=priority {priority}" for priority, symbol in PROTOCOLS[protocol].items())


def scout_prompt(scene, branch, protocol):
    readings = "\n".join(describe_reading(scene.split, reading) for reading in branch.readings)
    message = (
        f"Site {branch.site}. Observations in arbitrary order:\n{readings}\n"
        f"Radio: {scene.budget} bytes total, {packet_bytes(protocol, 1)} bytes per report including "
        f"header, {scene.loss:.0%} loss per packet, {branch.hops} hop(s), deadline tick {scene.deadline}.\n"
        f"Report symbols: {legend(protocol)}."
    )
    return [{"role": "system", "content": SCOUT_SYSTEM}, {"role": "user", "content": message}]


def dispatch_prompt(scene, protocol, reports):
    sites = ", ".join(f"{branch.site}={branch.travel}" for branch in scene.branches)
    lines = [
        f"{report.site}: {report.symbol} at tick {report.arrival}"
        for report in sorted(reports, key=lambda report: (report.arrival, report.site))
    ]
    inbox = "\n".join(lines) or "(empty)"
    message = (
        f"Travel times: {sites}. Deadline tick {scene.deadline}.\n"
        f"Report symbols: {legend(protocol)}.\nRadio inbox:\n{inbox}"
    )
    return [{"role": "system", "content": DISPATCH_SYSTEM}, {"role": "user", "content": message}]


def scout_text(protocol, action):
    priority, count = action
    return f"{count} {PROTOCOLS[protocol][priority]}" if priority else "SILENT"


def dispatch_text(action):
    site, priority = action
    return f"SEND {site} P{priority}" if site else "HOLD"


def parse_scout(protocol, text):
    if text.strip() == "SILENT":
        return (0, 0)
    match = re.fullmatch(r"([12]) ([A-Z0-9]+)", text.strip())
    if match and (priority := decode(protocol, match[2])):
        return (priority, int(match[1]))
    return None


def parse_dispatch(text):
    if text.strip() == "HOLD":
        return ("", 0)
    match = re.fullmatch(r"SEND ([A-Z]+) P([123])", text.strip())
    return (match[1], int(match[2])) if match else None
