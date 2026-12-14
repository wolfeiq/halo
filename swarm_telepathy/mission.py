"""Multi-turn tunnel mission with role-local sensing and paired radio traces."""

import json
import random
from collections import deque
from dataclasses import asdict, dataclass
from hashlib import sha256

from .channel import ChannelTrace, Packet

ROLES = ("scout", "explorer", "manipulator")
ROLE_IDS = {role: index + 1 for index, role in enumerate(ROLES)}
SITES = ("A", "B", "C")
VALID_KINDS = {
    "scout": ("move", "scan", "hold"),
    "explorer": ("move", "clear", "hold"),
    "manipulator": ("move", "pickup", "drop", "hold"),
}


@dataclass(frozen=True)
class Action:
    kind: str
    target: str = ""
    message: str = ""


@dataclass(frozen=True)
class Case:
    id: str
    split: str
    edges: tuple[tuple[str, str], ...]
    target: str
    blocked: tuple[str, str]
    loss: float
    budget: int
    max_delay: int
    outage_ticks: tuple[int, ...]
    deadline: int
    trace_seed: int


def case_from_dict(row):
    """Restore tuple fields after a Case round-trip through JSON."""
    return Case(
        **{
            **row,
            "edges": tuple(tuple(edge) for edge in row["edges"]),
            "blocked": tuple(row["blocked"]),
            "outage_ticks": tuple(row["outage_ticks"]),
        }
    )


def make_case(split, seed, index, *, loss=0.0, budget=16, max_delay=1, outage_ticks=()):
    """Build disjoint train, held-out and fresh graph families with fixed radio draws."""
    if split not in ("train", "heldout", "fresh"):
        raise ValueError(f"unknown mission split {split!r}")
    if not 0 <= loss <= 1 or budget < 1 or max_delay < 0:
        raise ValueError("loss, byte budget and delay must be in range")
    rng = random.Random(f"swarm-mission-v2:{split}:{seed}:{index}")
    edges = []

    def path(start, end, prefix):
        previous = start
        for offset in range(rng.randint(1, 2)):
            node = f"{prefix}{offset}"
            edges.append(tuple(sorted((previous, node))))
            previous = node
        edges.append(tuple(sorted((previous, end))))

    if split == "train":
        for site in SITES:
            path("H", site, site.lower())
    elif split == "heldout":
        edges.append(("H", "J"))
        for site in SITES:
            path("J", site, site.lower())
    else:
        edges.extend((("H", "U"), ("H", "V"), ("U", "V")))
        for site, start in zip(SITES, ("U", "V", "V"), strict=True):
            path(start, site, site.lower())
    target = rng.choice(SITES)
    blocked = next(edge for edge in edges if target in edge)
    return Case(
        id=f"{split}-{seed}-{index}-v2",
        split=split,
        edges=tuple(sorted(set(edges))),
        target=target,
        blocked=blocked,
        loss=loss,
        budget=budget,
        max_delay=max_delay,
        outage_ticks=tuple(sorted(set(outage_ticks))),
        deadline=len(edges) + 5,
        trace_seed=rng.randrange(2**32),
    )


def _graph(edges):
    graph = {}
    for left, right in edges:
        graph.setdefault(left, set()).add(right)
        graph.setdefault(right, set()).add(left)
    return {node: tuple(sorted(neighbors)) for node, neighbors in sorted(graph.items())}


def _next_step(graph, start, goal):
    if start == goal:
        return start
    queue = deque([start])
    parent = {start: None}
    while queue:
        node = queue.popleft()
        for neighbor in graph[node]:
            if neighbor in parent:
                continue
            parent[neighbor] = node
            if neighbor == goal:
                while parent[neighbor] != start:
                    neighbor = parent[neighbor]
                return neighbor
            queue.append(neighbor)
    raise ValueError(f"unreachable mission node {goal!r}")


def _reported_site(inbox, sender, prefix):
    for report in reversed(inbox):
        message = report["payload"]
        if report["sender"] == sender and message.startswith(prefix):
            site = message[len(prefix) :]
            if site in SITES:
                return site
    return None


class Mission:
    def __init__(
        self, case, channel=None, failed_roles=(), message_codec=None, packet_intervention=None, packet_view="decoded"
    ):
        self.case = case
        self.graph = _graph(case.edges)
        if set(failed_roles) - set(ROLES):
            raise ValueError("failed_roles must name mission roles")
        self.failed_roles = frozenset(failed_roles)
        self.channel = channel if channel is not None else ChannelTrace(case.id, case.trace_seed)
        self.message_codec = message_codec
        self.packet_intervention = packet_intervention
        if packet_view not in ("decoded", "wire") or (packet_view == "wire" and message_codec is None):
            raise ValueError("wire packet view requires a message codec")
        self.packet_view = packet_view
        hint_rng = random.Random(f"mission-scout-signal:{case.id}")
        self.signal_site = (
            case.target if hint_rng.random() < 0.8 else hint_rng.choice(tuple(sorted(set(SITES) - {case.target})))
        )
        self.tick = 0
        self.positions = dict.fromkeys(ROLES, "H")
        self.blocked = {case.blocked}
        self.scanned_sites = set()
        self.known_target = None
        self.checked_sites = set()
        self.cleared_sites = set()
        self.searched_sites = set()
        self.carrying = False
        self.picked = False
        self.success = False
        self.done = False
        self.inboxes = {role: [] for role in ROLES}
        self.pending = []
        self.events = []
        self.unsupported_actions = 0
        self.unsupported_claims = 0
        self.bytes_sent = 0
        self.packets_sent = 0
        self.packets_delivered = 0

    def observe(self, role, *, packet_view=None):
        """Expose shared map and only this role's sensed state and delivered messages."""
        if role not in ROLES:
            raise ValueError(f"unknown mission role {role!r}")
        view = self.packet_view if packet_view is None else packet_view
        if view not in ("decoded", "wire") or (view == "wire" and self.message_codec is None):
            raise ValueError("wire packet view requires a message codec")
        position = self.positions[role]
        latest_inbox = {report["sender"]: report for report in self.inboxes[role]}
        if view == "wire":
            inbox = tuple(
                {
                    "sender": sender,
                    "payload": self.message_codec.present(bytes.fromhex(latest_inbox[sender]["payload_hex"])),
                    "arrival": latest_inbox[sender]["arrival"],
                }
                for sender in sorted(latest_inbox)
            )
        else:
            inbox = tuple(dict(latest_inbox[sender]) for sender in sorted(latest_inbox))
        observation = {
            "case_id": self.case.id,
            "role": role,
            "tick": self.tick,
            "deadline": self.case.deadline,
            "position": position,
            "graph": dict(self.graph),
            "neighbors": self.graph[position],
            "blocked_neighbors": (
                tuple(
                    neighbor
                    for neighbor in self.graph[position]
                    if tuple(sorted((position, neighbor))) in self.blocked
                )
                if role != "scout"
                else ()
            ),
            "inbox": inbox,
            "budget": self.case.budget,
            "valid_kinds": ("hold",) if role in self.failed_roles else VALID_KINDS[role],
            "failed": role in self.failed_roles,
        }
        if role == "scout":
            observation.update(
                scanned_sites=tuple(sorted(self.scanned_sites)),
                known_target=self.known_target,
                signal_site=self.signal_site,
            )
        elif role == "explorer":
            observation.update(
                checked_sites=tuple(sorted(self.checked_sites)), cleared_sites=tuple(sorted(self.cleared_sites))
            )
        else:
            observation.update(
                searched_sites=tuple(sorted(self.searched_sites)),
                carrying=self.carrying,
                item_here=position == self.case.target and not self.carrying and not self.picked,
            )
        return observation

    def _record(self, role, kind, **details):
        self.events.append({"tick": self.tick, "role": role, "kind": kind, **details})

    def _apply(self, role, action, blocked_before):
        position = self.positions[role]
        if not isinstance(action, Action) or action.kind not in VALID_KINDS[role]:
            self.unsupported_actions += 1
            self._record(role, "unsupported", action=repr(action))
            return False
        if action.kind in ("move", "clear"):
            if action.target not in self.graph[position]:
                self.unsupported_actions += 1
                self._record(role, "unsupported", action=repr(action))
                return False
        elif action.kind == "scan":
            if action.target not in SITES:
                self.unsupported_actions += 1
                self._record(role, "unsupported", action=repr(action))
                return False
        elif action.target:
            self.unsupported_actions += 1
            self._record(role, "unsupported", action=repr(action))
            return False
        if action.kind == "move":
            edge = tuple(sorted((position, action.target)))
            if role != "scout" and edge in blocked_before:
                self._record(role, "blocked_move", from_node=position, to_node=action.target)
            else:
                self.positions[role] = action.target
                self._record(role, "move", from_node=position, to_node=action.target)
        elif action.kind == "scan":
            found = action.target == self.case.target
            self.scanned_sites.add(action.target)
            if found:
                self.known_target = action.target
            self._record(role, "scan", site=action.target, found=found)
        elif action.kind == "clear":
            edge = tuple(sorted((position, action.target)))
            if action.target in SITES:
                self.checked_sites.add(action.target)
            cleared = edge in self.blocked
            self.blocked.discard(edge)
            if cleared and action.target in SITES:
                self.cleared_sites.add(action.target)
            self._record(role, "clear", site=action.target, cleared=cleared)
        elif action.kind == "pickup":
            picked = position == self.case.target and not self.picked
            if position in SITES:
                self.searched_sites.add(position)
            if picked:
                self.carrying = True
                self.picked = True
            self._record(role, "pickup", site=position, picked=picked)
        elif action.kind == "drop":
            self.success = position == "H" and self.carrying and self.known_target is not None
            if self.success:
                self.carrying = False
            self._record(role, "drop", site=position, completed=self.success)
        else:
            self._record(role, "hold", site=position)
        return True

    def step(self, actions):
        """Apply one simultaneous turn, then deliver due radio packets."""
        if self.done:
            raise RuntimeError("mission has already ended")
        unknown = set(actions) - set(ROLES)
        if unknown:
            raise ValueError(f"unknown mission roles: {sorted(unknown)}")
        blocked_before = set(self.blocked)
        confirmed_before = self.known_target
        verified_open_before = set(self.checked_sites)
        valid = {}
        for role in ROLES:
            action = actions.get(role, Action("hold"))
            if role in self.failed_roles:
                if action != Action("hold"):
                    self.unsupported_actions += 1
                    self._record(role, "failed_action", action=repr(action))
                continue
            valid[role] = action if self._apply(role, action, blocked_before) else None
        for role, action in valid.items():
            if action is None or not action.message:
                continue
            try:
                payload = (
                    self.message_codec.encode(action.message)
                    if self.message_codec is not None
                    else action.message.encode("ascii")
                )
                if not isinstance(payload, bytes) or not payload:
                    raise ValueError("codec must return nonempty bytes")
                claim = self.message_codec.decode(payload) if self.message_codec is not None else action.message
            except (UnicodeEncodeError, ValueError, TypeError, AttributeError):
                self.unsupported_actions += 1
                self._record(role, "unsupported_message", message=action.message)
                continue
            supported = (
                role == "scout" and confirmed_before is not None and claim == f"TARGET:{confirmed_before}"
            ) or (role == "explorer" and any(claim == f"OPEN:{site}" for site in verified_open_before))
            if not supported:
                self.unsupported_actions += 1
                self.unsupported_claims += 1
                self._record(role, "unsupported_claim", message=action.message, decoded_claim=claim)
                continue
            outcomes = []
            for other in ROLES:
                if other == role or other in self.failed_roles:
                    continue
                packet = Packet(ROLE_IDS[role], ROLE_IDS[other], self.tick, 0, payload, broadcast=True)
                delivered_packet = self.packet_intervention(packet) if self.packet_intervention is not None else packet
                if delivered_packet.wire_size != packet.wire_size or (
                    delivered_packet.sender,
                    delivered_packet.recipient,
                    delivered_packet.tick,
                    delivered_packet.slot,
                    delivered_packet.broadcast,
                ) != (packet.sender, packet.recipient, packet.tick, packet.slot, packet.broadcast):
                    raise ValueError("packet intervention must preserve header, trace key and on-wire size")
                delivery = self.channel.transmit(
                    delivered_packet,
                    self.case.budget,
                    self.case.loss,
                    self.case.max_delay,
                    self.case.outage_ticks,
                    self.case.deadline,
                )
                outcomes.append((other, delivery))
                self._record(
                    role,
                    "radio",
                    recipient=other,
                    payload=action.message,
                    payload_hex=payload.hex(),
                    delivered_payload_hex=delivered_packet.payload.hex(),
                    reason=delivery.reason,
                    arrival=delivery.arrival,
                    trace_hash=delivery.trace_hash,
                    wire_bytes=delivery.bytes_sent,
                )
                if delivery.arrival is not None:
                    self.pending.append((delivery.arrival, other, role, delivered_packet.payload))
            if outcomes and outcomes[0][1].bytes_sent:
                self.bytes_sent += outcomes[0][1].bytes_sent
                self.packets_sent += 1
        self.tick += 1
        ready = sorted((row for row in self.pending if row[0] <= self.tick), key=lambda row: (row[0], row[1], row[2]))
        self.pending = [row for row in self.pending if row[0] > self.tick]
        for arrival, recipient, sender, payload in ready:
            decoded = self.message_codec.decode(payload) if self.message_codec is not None else payload.decode("ascii")
            self.inboxes[recipient].append(
                {"sender": sender, "payload": decoded, "payload_hex": payload.hex(), "arrival": arrival}
            )
            self.packets_delivered += 1
            self._record(
                recipient, "receive", sender=sender, payload=decoded, payload_hex=payload.hex(), arrival=arrival
            )
        self.done = self.success or self.tick >= self.case.deadline
        return self.done

    def result(self):
        case_hash = sha256(json.dumps(asdict(self.case), sort_keys=True).encode("utf-8")).hexdigest()
        return {
            "id": self.case.id,
            "split": self.case.split,
            "case_sha256": case_hash,
            "trace_identity": f"{self.case.id}:{self.case.trace_seed}",
            "success": self.success,
            "done": self.done,
            "ticks": self.tick,
            "deadline": self.case.deadline,
            "failed_roles": sorted(self.failed_roles),
            "scout_found": self.known_target is not None,
            "explorer_cleared": self.case.blocked not in self.blocked,
            "manipulator_picked": self.picked,
            "unsupported_actions": self.unsupported_actions,
            "unsupported_claims": self.unsupported_claims,
            "bytes_sent": self.bytes_sent,
            "packets_sent": self.packets_sent,
            "packets_delivered": self.packets_delivered,
            "events": list(self.events),
        }


def scripted_action(role, observation, mode="team"):
    """Act from one role's observation; independent agents ignore the inbox."""
    if role not in ROLES or mode not in ("team", "independent", "no_message"):
        raise ValueError("unknown scripted role or mode")
    if observation["failed"]:
        return Action("hold")
    graph = observation["graph"]
    position = observation["position"]
    inbox = observation["inbox"] if mode != "independent" else ()
    if role == "scout":
        target = observation["known_target"]
        if target:
            action = Action("hold", message=f"TARGET:{target}")
        else:
            remaining = set(SITES) - set(observation["scanned_sites"])
            hint = observation["signal_site"]
            destination = hint if hint in remaining else min(remaining) if remaining else position
            action = Action("scan", destination) if remaining else Action("hold")
    elif role == "explorer":
        target = _reported_site(inbox, "scout", "TARGET:")
        if target is None and mode == "independent":
            remaining = set(SITES) - set(observation["checked_sites"])
            target = (
                min(remaining, key=lambda site: (_distance(graph, position, graph[site][0]), site))
                if remaining
                else None
            )
        if target is None:
            action = Action("hold")
        elif target in observation["cleared_sites"] or target in observation["checked_sites"]:
            action = Action("hold", message=f"OPEN:{target}")
        else:
            predecessor = graph[target][0]
            action = (
                Action("clear", target)
                if position == predecessor
                else Action("move", _next_step(graph, position, predecessor))
            )
    else:
        if observation["carrying"]:
            action = Action("drop") if position == "H" else Action("move", _next_step(graph, position, "H"))
        else:
            target = _reported_site(inbox, "scout", "TARGET:")
            if target is None and mode == "independent":
                remaining = set(SITES) - set(observation["searched_sites"])
                target = (
                    min(remaining, key=lambda site: (_distance(graph, position, site), site)) if remaining else None
                )
            if target is None:
                action = Action("hold")
            elif position == target:
                action = Action("pickup")
            else:
                next_node = _next_step(graph, position, target)
                action = Action("hold") if next_node in observation["blocked_neighbors"] else Action("move", next_node)
    return Action(action.kind, action.target, "" if mode != "team" else action.message)


def _distance(graph, start, goal):
    distance = {start: 0}
    queue = deque([start])
    while queue:
        node = queue.popleft()
        if node == goal:
            return distance[node]
        for neighbor in graph[node]:
            if neighbor not in distance:
                distance[neighbor] = distance[node] + 1
                queue.append(neighbor)
    raise ValueError(f"unreachable mission node {goal!r}")
