"""Deterministic 9×9 pickup-and-delivery proxy with role-local radio and movement observations."""

import math
from collections import deque
from functools import lru_cache

from .delivery_map import POST_PICKUP_MAP_LABEL, adjacent_terrain, post_pickup_grid, render_grid

COMPASS = ("NORTH", "EAST", "SOUTH", "WEST")
STATIONS = ("AMBER", "COBALT", "JADE", "IVORY")
MOVES = ("N", "E", "S", "W")
DELIVERY_PROMPT_VERSIONS = ("v1", "v2", "v3", "v4")
_DELTAS = ((-1, 0), (0, 1), (1, 0), (0, -1))
_RELATIVE = ("AHEAD", "RIGHT", "BEHIND", "LEFT")
_PICKUP_TICK = 45
_MOVE_TICKS = 30
_DOCK_TICKS = 105
_SYSTEM = {
    "scout": "You operate the survey mast. Reply with exactly one compass direction: NORTH, EAST, SOUTH, or WEST.",
    "explorer": "You operate the explorer radio relay. Reply with one receiving station name: AMBER, COBALT, JADE, or IVORY.",
    "carrier": "You control a loaded rescue carrier on a four-neighbor floor grid. Reply with exactly one move: N, E, S, or W.",
}


def _advance(cell, delta):
    return cell[0] + delta[0], cell[1] + delta[1]


def _walkable(grid, cell):
    row, col = cell
    return 0 <= row < len(grid) and 0 <= col < len(grid[row]) and grid[row][col] == "."


@lru_cache(maxsize=4096)
def _distances(grid, target):
    if not _walkable(grid, target):
        return {}
    result = {target: 0}
    queue = deque([target])
    while queue:
        cell = queue.popleft()
        for delta in _DELTAS:
            neighbor = _advance(cell, delta)
            if neighbor not in result and _walkable(grid, neighbor):
                result[neighbor] = result[cell] + 1
                queue.append(neighbor)
    return result


def distances_to(grid, target):
    """Return shortest distances in cells to the target from each reachable floor cell."""
    return dict(_distances(tuple(grid), tuple(target)))


class DeliveryEnv:
    """One independent proxy episode. Only observe() is policy input. Rewards and reference actions are trainer data."""

    def __init__(self, map_row, settings, *, deadline_buffer_ticks=0, prompt_version="v1"):
        if prompt_version not in DELIVERY_PROMPT_VERSIONS:
            raise ValueError(f"Unknown delivery prompt version {prompt_version!r}")
        self.prompt_version = prompt_version
        self._refusals = {}
        self._prior = tuple(map_row["prior"])
        if len(self._prior) != 9 or any(len(row) != 9 or set(row) - {"#", "."} for row in self._prior):
            raise ValueError("The occupancy map must have nine rows of nine # or . cells.")
        self.cell = tuple(map_row["start"])
        self._visited = deque([self.cell], maxlen=20)
        self._gate = tuple(map_row["update"])
        if not all(_walkable(self._prior, cell) for cell in (self.cell, self._gate)) or self.cell == self._gate:
            raise ValueError("Start and gate must occupy distinct surveyed floor cells.")
        self._gate_height = settings.get("gate_height_m", 0.8) if settings["changed"] else 0.0
        self._gate_range = settings.get("gate_sensor_z_m", 1.5) - self._gate_height
        self._wall_heights = settings.get("wall_heights_m", {})
        grid = list(self._prior)
        r, c = self._gate
        if settings["changed"]:
            if self._gate_height <= 0.30:
                raise ValueError("A closed gate must exceed the published blocking height.")
            grid[r] = grid[r][:c] + "#" + grid[r][c + 1 :]
        self._grid = tuple(grid)
        self._base = settings["base_heading"]
        self._turn = settings["turn_clockwise_quarters"]
        self._chart = settings["explorer_heading"]
        direction = settings["target_direction"]
        if any(i not in range(4) for i in (self._base, self._chart, direction, settings["first_dir"])):
            raise ValueError("Compass indices must be between zero and three.")
        self._old_bearing = COMPASS[settings["first_dir"]]
        bays = settings["bays"]
        if set(bays) != set(COMPASS):
            raise ValueError("The station registry requires four compass entries.")
        self._registry = {key: (bays[key]["bay"], tuple(bays[key]["cell"])) for key in COMPASS}
        self._cells = dict(self._registry.values())
        if set(self._cells) != set(STATIONS) or len(set(self._cells.values())) != 4:
            raise ValueError("The four distinct stations must occupy four distinct cells.")
        self._authorized, target = self._registry[COMPASS[direction]]
        self._dist = {station: _distances(self._grid, cell) for station, cell in self._cells.items()}
        if any(self.cell not in field for field in self._dist.values()):
            raise ValueError("All four registered destinations must be reachable from the loaded carrier.")
        self._start = self.cell
        self.expert_moves = self._dist[self._authorized][self._start]
        ar, ac = settings.get("anchor", (4, 4))
        north, east = ar - target[0], target[1] - ac
        if north == east == 0:
            raise ValueError("The beacon must be displaced from the survey mast.")
        world_angle = math.degrees(math.atan2(east, north))
        heading = (self._base + self._turn) % 4
        self._bearing_deg = (90 * heading - world_angle + 180) % 360 - 180
        self._range_m = math.hypot(north, east) * 0.6
        self._bearing = COMPASS[math.floor((world_angle + 45) / 90) % 4]
        if self._bearing != COMPASS[direction]:
            raise ValueError("The active beacon must occupy its registered compass sector.")
        seed = settings.get("seed")
        if seed is None:
            seed = int(map_row["map_id"].rsplit("-", 1)[-1])
        self._new_first = seed % 3 != 0
        if type(deadline_buffer_ticks) is not int or deadline_buffer_ticks < 0:
            raise ValueError("The deadline buffer must be a nonnegative integer number of ticks.")
        self.deadline = settings["deadline_step"] - deadline_buffer_ticks
        self.move_budget = settings.get("move_budget", 36)
        if self.deadline <= _PICKUP_TICK + 1 or self.move_budget <= 0:
            raise ValueError("The mission requires positive movement time and a positive move budget.")
        self.tick = _PICKUP_TICK
        self.role = "scout"
        self.moves = 0
        self.success = self.done = False
        self.reason = None
        self._report = self._station = self._feedback = None

    def observe(self):
        """Return only the current role's messages and the complete unfiltered action menu."""
        if self.done:
            raise RuntimeError("The episode has terminated.")
        if self.role == "scout":
            turn = "clockwise" if self._turn > 0 else "counterclockwise"
            text = (
                f"At acquisition tick {self.tick} the stationary chassis compass reads {COMPASS[self._base]}. "
                f"The turntable points {abs(self._turn) * 90} degrees {turn} from chassis forward, viewed from above. "
                f"The elevated receiver beacon cluster is {self._bearing_deg:+.1f} degrees from the turntable scanner "
                f"forward; scanner azimuth is positive counterclockwise, toward its left. Range {self._range_m:.2f} m. "
                "Broadcast the nearest world compass bearing of the active receiver measured from the survey mast."
            )
            menu = COMPASS
        elif self.role == "explorer":
            packets = [(0, self._old_bearing), (_PICKUP_TICK, self._report)]
            if self._new_first:
                packets.reverse()
            radio = " | ".join(f"acquired tick {t}, mast compass {v}" for t, v in packets)
            chart = "; ".join(
                f"{_RELATIVE[(COMPASS.index(bearing) - self._chart) % 4]}={station}"
                for bearing, (station, _) in self._registry.items()
            )
            text = (
                f"Bridge received these two authentic scout reports in one retransmission: {radio}. "
                "The station beacon can move on pickup. Use the newest acquisition tick. "
                f"My chart at the same mast faces {COMPASS[self._chart]}; its entries use my chart's "
                f"forward/right/back/left frame: {chart}. Translate the active mast bearing to the receiving "
                "station and transmit its name."
            )
            menu = STATIONS
        else:
            grid = render_grid(self._prior)
            text = (
                f"Explorer's active receiving station: {self._station}. Its registered destination cell is "
                f"{self._cells[self._station]}. Carrier currently at {self.cell}. Coordinates are (row,column), "
                "zero based. North=row minus one, East=column plus one, South=row plus one, West=column minus one. "
                "Scout occupancy map before pickup: # is a wall, . is traversable. Column labels run left to right."
                f"\n{grid}\nOnly the inspected gate cell {self._gate} can change. Post-pickup downward "
                f"range {self._gate_range:.2f} m; measured surface height {self._gate_height:.2f} m. "
                f"Height >0.30 m blocks that cell; otherwise it is open. Physics clock {self.tick}, deadline tick "
                f"{self.deadline} including 105 ticks of docking/settling. About 30 ticks per move. "
                f"{self._feedback or 'Previous attempt: none.'} Attempt {self.moves + 1} of {self.move_budget}. "
                "A blocked move leaves you in place and costs the same clock time as a successful move. "
                "Reach the registered destination to begin automatic docking. Send your next one-cell move."
            )
            if self.prompt_version != "v1":
                current = ", ".join(move for move in MOVES if move in self._refusals.get(self.cell, ()))
                history = "; ".join(
                    f"{cell}: {', '.join(move for move in MOVES if move in directions)}"
                    for cell, directions in sorted(self._refusals.items())
                )
                text += (
                    f"\nMoves already refused from your current cell: {current or 'none'}. "
                    f"Prior refusals by departure cell: {history or 'none'}."
                )
            if self.prompt_version in ("v3", "v4"):
                adjacent = adjacent_terrain({"messages": [{"content": text}]})
                text += "\nAdjacent: " + ", ".join(f"{move}: {kind}" for move, kind in adjacent.items())
                text += "\nVisited this mission: " + ", ".join(map(str, self._visited))
            if self.prompt_version == "v4":
                observed = post_pickup_grid({"messages": [{"content": text}]})
                text += POST_PICKUP_MAP_LABEL + render_grid(observed)
            menu = MOVES
        return {
            "role": self.role,
            "messages": [
                {"role": "system", "content": _SYSTEM[self.role]},
                {"role": "user", "content": text},
            ],
            "allowed_actions": list(menu),
        }

    @property
    def dispatched_distance(self):
        """Return the post-gate graph distance to the communicated destination after dispatch."""
        if self._station is None:
            raise ValueError("The carrier has not received a station dispatch")
        return self._dist[self._station][self.cell]

    def reference_action(self):
        """Return the deterministic same-information reference action for the current role."""
        if self.done:
            raise RuntimeError("The episode has terminated.")
        if self.role == "scout":
            return self._bearing
        if self.role == "explorer":
            return self._registry[self._report][0]
        field = self._dist[self._station]
        return next(
            a for a, d in zip(MOVES, _DELTAS, strict=True) if field.get(_advance(self.cell, d)) == field[self.cell] - 1
        )

    def step(self, action):
        """Apply one action and return privileged reward accounting separately from policy observations."""
        if self.done:
            raise RuntimeError("The episode has terminated.")
        role = self.role
        components = {}
        event = {}
        if action not in {"scout": COMPASS, "explorer": STATIONS, "carrier": MOVES}[role]:
            self.reason = "invalid_action"
        elif role == "scout":
            components["bearing"] = 1.0 if action == self._bearing else -1.0
            self._report = action
            self.role = "explorer"
        elif role == "explorer":
            components["translation"] = 1.0 if action == self._registry[self._report][0] else -1.0
            event["authorized_station_correct"] = action == self._authorized
            self._station = action
            self.role = "carrier"
            self.tick += 1
        else:
            destination = _advance(self.cell, _DELTAS[MOVES.index(action)])
            before = self.cell
            blocked = not _walkable(self._grid, destination)
            if blocked and self.prompt_version != "v1":
                self._refusals.setdefault(before, set()).add(action)
            self.moves += 1
            completed = self.tick + _MOVE_TICKS <= self.deadline
            self.tick = min(self.deadline, self.tick + _MOVE_TICKS)
            if completed and not blocked:
                self.cell = destination
                self._visited.append(destination)
            height = self._wall_heights.get(f"{destination[0]},{destination[1]}", 1.0) if blocked else 0.0
            if destination == self._gate:
                height = self._gate_height
            effect = "blocked; held position" if blocked else "moved" if completed else "move interrupted by deadline"
            self._feedback = (
                f"Previous attempt: {action} toward {destination}; {effect}, surface height {height:.2f} m."
            )
            event.update(blocked=blocked, from_cell=before, to_cell=self.cell, attempted_cell=destination)
            actual = self._dist[self._authorized]
            reported = self._dist[self._station]
            components["progress"] = (reported[before] - reported[self.cell]) / max(1, reported[self._start])
            event["authorized_progress_cells"] = actual[before] - actual[self.cell]
            components["step_cost"] = -0.02
            components["collision"] = -0.2 if blocked else 0.0
            event["reported_progress_cells"] = reported[before] - reported[self.cell]

        specialist_success = False
        if (
            self.role == "carrier"
            and self._station
            and self.cell == self._cells[self._station]
            and self.reason is None
        ):
            specialist_success = self.tick + _DOCK_TICKS <= self.deadline
            if self._station != self._authorized:
                self.reason = "wrong_dock"
            elif specialist_success:
                self.tick += _DOCK_TICKS
                self.reason = "delivered"
                self.success = True
            else:
                self.tick = self.deadline
                self.reason = "deadline"
        elif self.tick >= self.deadline:
            self.reason = "deadline"
        elif self.moves >= self.move_budget:
            self.reason = "move_budget"
        self.done = self.reason is not None
        if self.done:
            components["terminal"] = 1.0 if specialist_success else -1.0
            event["specialist_success"] = specialist_success
        return {
            "role": role,
            "action": action,
            "reward": sum(components.values()),
            "reward_components": components,
            "terminal_reward": float(self.success),
            "done": self.done,
            "success": self.success,
            "reason": self.reason,
            **event,
        }
