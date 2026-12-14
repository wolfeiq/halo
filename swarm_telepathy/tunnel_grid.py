"""Phase 0 rescue environment. One tick moves a rover at most one cell."""

import random
from collections import deque

HOME = (0, 0)
SECTORS = ("west", "north", "east")
DIRECTIONS = ((-1, 0), (0, 1), (1, 0))


class TunnelGrid:
    def __init__(self, seed):
        rng = random.Random(seed)
        self.floor = {HOME}
        self.sectors = {}
        for sector, (dx, dy) in zip(SECTORS, DIRECTIONS, strict=False):
            length = rng.randint(2, 6)
            self.floor.update((dx * i, dy * i) for i in range(1, length + 1))
            self.sectors[sector] = (dx * length, dy * length)
        self._survivor = self.sectors[rng.choice(SECTORS)]
        self.positions = {robot: HOME for robot in (*SECTORS, "responder")}
        self.ticks = 0
        self.rescued = False

    def _step_toward(self, start, target):
        if target == start:
            return start
        queue = deque([start])
        parent = {start: None}
        while queue:
            x, y = queue.popleft()
            for dx, dy in (*DIRECTIONS, (0, -1)):
                cell = (x + dx, y + dy)
                if cell not in self.floor or cell in parent:
                    continue
                parent[cell] = (x, y)
                if cell == target:
                    while parent[cell] != start:
                        cell = parent[cell]
                    return cell
                queue.append(cell)
        raise ValueError(f"Unreachable target {target}")

    def step(self, actions):
        """Actions are go_to(sector), scan, relay (hold position), or return.

        A scan yields a private observation for its caller. The caller handles
        radio delivery separately. Omitted robots hold position.
        """
        scans = {}
        for robot, action in actions.items():
            position = self.positions[robot]
            if action == "scan":
                scans[robot] = position == self._survivor
            elif action == "return":
                self.positions[robot] = self._step_toward(position, HOME)
            elif action.startswith("go_to(") and action.endswith(")"):
                target = self.sectors[action[6:-1]]
                self.positions[robot] = self._step_toward(position, target)
            elif action != "relay":
                raise ValueError(f"Unknown action {action!r}")
        self.ticks += 1
        self.rescued |= self.positions["responder"] == self._survivor
        return scans


def scripted_episode(seed, deliver=True, limit=20):
    """Clean-radio reference. The responder knows only delivered sector names."""
    world = TunnelGrid(seed)
    target = None
    for _ in range(limit):
        actions = {
            scout: "scan" if world.positions[scout] == world.sectors[scout] else f"go_to({scout})" for scout in SECTORS
        }
        if target is not None:
            actions["responder"] = f"go_to({target})"
        scans = world.step(actions)
        for scout, found in scans.items():
            if found and deliver:
                target = scout
        if world.rescued:
            break
    return world.rescued, world.ticks
