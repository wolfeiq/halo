"""Public observations, search and the compact decision radio used in the recovery smoke."""

import itertools
from collections import deque


def distance(grid, start, end):
    pending = deque([(tuple(start), 0)])
    seen = {tuple(start)}
    while pending:
        (r, c), hops = pending.popleft()
        if (r, c) == tuple(end):
            return hops
        for nr, nc in ((r - 1, c), (r, c + 1), (r + 1, c), (r, c - 1)):
            if 0 <= nr < len(grid) and 0 <= nc < len(grid[nr]) and grid[nr][nc] == "." and (nr, nc) not in seen:
                seen.add((nr, nc))
                pending.append(((nr, nc), hops + 1))
    raise ValueError(f"No public map route from {start} to {end}")


def search(grid, cell, registry, rejected, tick, deadline):
    remaining = sorted(set(registry) - set(rejected))
    options = []
    for order in itertools.permutations(remaining):
        clock, here, arrivals = tick, cell, []
        for dock in order:
            clock += 30 * distance(grid, here, registry[dock]) + 9
            arrivals.append(clock)
            here = registry[dock]
        options.append(
            dict(
                order=list(order),
                inspections=arrivals,
                count=sum(t <= deadline for t in arrivals),
                can_settle=sum(t + 105 <= deadline for t in arrivals),
            )
        )
    best = min(options, key=lambda x: (-x["count"], sum(x["inspections"]), x["order"]))
    return best["order"][0] if remaining else None, options


def frame(kind, value, acquired, sequence):
    # The full mission frame is an ASCII datagram. The extra 2 bytes encode a
    # protobuf length-delimited string in Gazebo; Isaac uses the same accounting.
    if kind not in {"bearing", "dispatch", "recheck", "reply"} or not value.isalpha():
        raise ValueError((kind, value))
    data = f"1|{sequence}|{acquired}|{kind}|{value}"
    if len(data.encode("ascii")) + 2 > 64:
        raise ValueError("Frame budget exceeded")
    return data


def wire(exchange, tick, kind, value, acquired=None, receive=lambda s: s):
    packets = exchange.setdefault("wire", [])
    data = frame(kind, value, tick if acquired is None else acquired, len(packets))
    returned = receive(data)
    if returned != data:
        raise ValueError("Radio transport did not deliver the sent frame")
    fields = returned.split("|")
    event = dict(
        sent_tick=tick,
        acquisition_tick=int(fields[2]),
        kind=kind,
        value=fields[-1],
        wire_data=data,
        bytes=len(data.encode("ascii")) + 2,
    )
    if sum(p["bytes"] for p in packets) + event["bytes"] > 256:
        raise ValueError("Mission radio budget exceeded")
    packets.append(event)
    return fields[-1]


def verify_question(prior, dock):
    return prior + (
        f" The carrier has requested a recheck after finding no active receiver marker at {dock}. "
        "Re-evaluate the timestamped bearings and your chart. Reply with the station name."
    )
