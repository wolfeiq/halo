"""Deterministic connectivity, client work and version publication events."""

from fractions import Fraction as F

from .common import CLUSTERS

SPEED = dict(zip(CLUSTERS, map(F, ["1", "0.7", "0.4", "0.25"]), strict=True))


def online(c, t):
    if c == "D" and t % 20 >= 14:
        return t + (20 - t % 20)
    return t


def schedule(buffer=0, quota=32, cap=320):
    version = 0
    events = []
    if not buffer:
        now = F(0)
        for job in range(quota):
            arrivals = sorted((online(c, (start := online(c, now)) + 1 / SPEED[c]), c, start) for c in CLUSTERS)
            for finish, c, start in arrivals:
                events.append(("upload", c, job, float(start), float(finish), version, version))
            now = arrivals[-1][0]
            version += 1
            events.append(("publish", version, float(now)))
    else:
        active = {}
        counts = dict.fromkeys(CLUSTERS, 0)
        backlog = 0
        finished = 0
        now = F(0)
        # A waiting offline client has no model version until its actual pull.
        for c in CLUSTERS:
            active[c] = ("pull", F(0), None, None)
        while active:
            now = min(x[1] for x in active.values())
            for c in CLUSTERS:
                if c not in active:
                    continue
                event, t, pulled, start = active[c]
                if (event, t) != ("upload", now):
                    continue
                events.append(("upload", c, counts[c], float(start), float(now), pulled, version))
                counts[c] += 1
                backlog += 1
                finished += 1
                if backlog == buffer or finished == 4 * quota:
                    version += 1
                    events.append(("publish", version, float(now)))
                    backlog = 0
                if counts[c] < quota:
                    active[c] = ("pull", online(c, now), None, None)
                else:
                    del active[c]
            for c in CLUSTERS:
                if c in active and active[c][:2] == ("pull", now):
                    active[c] = ("upload", online(c, now + 1 / SPEED[c]), version, now)
    assert float(now) <= cap
    assert sum(e[0] == "upload" for e in events) == 4 * quota
    return events
