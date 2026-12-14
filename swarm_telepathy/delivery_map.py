"""Read carrier geometry from the visible radio and map text."""

import re

MOVES = dict(zip("NESW", ((-1, 0), (0, 1), (1, 0), (0, -1)), strict=True))
ADJACENCY_HEADER = "Survey graph (row,column): open neighbors; unlisted cells are walls."
POST_PICKUP_MAP_LABEL = "\nPost-pickup map\n"


def render_grid(rows):
    return "  012345678\n" + "\n".join(f"{r} {row}" for r, row in enumerate(rows))


def displayed_grid(observation):
    """Validate the coverage invariant on the actual serialized carrier prompt."""
    text = observation["messages"][-1]["content"].partition(POST_PICKUP_MAP_LABEL)[0]
    if ADJACENCY_HEADER in text:
        graph = text.split(ADJACENCY_HEADER + "\n", 1)[1].split("\nOnly the inspected gate cell", 1)[0]
        opened = {}
        for line in graph.splitlines():
            match = re.fullmatch(r"\(([0-8]),([0-8])\): (none|[NESW](?: [NESW])*)", line)
            if match is None:
                raise ValueError("Malformed survey graph line")
            cell = int(match[1]), int(match[2])
            if cell in opened:
                raise ValueError("Repeated survey graph cell")
            opened[cell] = match[3]
        for (r, c), neighbors in opened.items():
            expected = " ".join(move for move, (dr, dc) in MOVES.items() if (r + dr, c + dc) in opened)
            if neighbors != (expected or "none"):
                raise ValueError("Survey graph edges disagree with its listed cells")
        return tuple("".join("." if (r, c) in opened else "#" for c in range(9)) for r in range(9))
    lines = [line for line in text.splitlines() if re.fullmatch(r"[0-8] (?:[#.]{9}|[#.](?: [#.]){8})", line)]
    rows = [line[2:].replace(" ", "") for line in lines]
    if (
        len(rows) != 9
        or any(line[0] != str(index) for index, line in enumerate(lines))
        or any(set(row) - {"#", "."} for row in rows)
    ):
        raise ValueError("Carrier prompt must contain the complete indexed grid")
    return tuple(rows)


def displayed_cells(observation):
    text = observation["messages"][-1]["content"]
    goal_match = re.search(r"registered destination cell is \((\d+),\s*(\d+)\)", text)
    cell_match = re.search(r"Carrier currently at \((\d+),\s*(\d+)\)", text)
    if goal_match is None or cell_match is None:
        raise ValueError("Carrier prompt must expose the current cell and relayed destination")
    return tuple(map(int, cell_match.groups())), tuple(map(int, goal_match.groups()))


def displayed_gate(observation):
    text = observation["messages"][-1]["content"]
    gate = re.search(r"Only the inspected gate cell \((\d+),\s*(\d+)\)", text)
    height = re.search(r"measured surface height ([+-]?[\d.]+) m", text)
    if gate is None or height is None:
        raise ValueError("Carrier prompt must expose the inspected gate cell and its measured height")
    return tuple(map(int, gate.groups())), float(height.group(1))


def post_pickup_grid(observation):
    """Apply the reported gate measurement to a copy of the displayed survey map."""
    rows = list(displayed_grid(observation))
    (r, c), height = displayed_gate(observation)
    if not (0 <= r < len(rows) and 0 <= c < len(rows[r])):
        raise ValueError("The reported gate lies outside the displayed map")
    cell = "#" if height > 0.30 else "."
    rows[r] = rows[r][:c] + cell + rows[r][c + 1 :]
    return tuple(rows)


def adjacent_terrain(observation):
    """Classify the four neighboring cells from the serialized carrier prompt."""
    current, _ = displayed_cells(observation)
    prior = displayed_grid(observation)
    gate, height = displayed_gate(observation)
    terrain = {}
    for move, (dr, dc) in MOVES.items():
        r, c = current[0] + dr, current[1] + dc
        if not (0 <= r < len(prior) and 0 <= c < len(prior[r])) or prior[r][c] == "#":
            value = "wall"
        elif (r, c) == gate:
            value = "gate closed" if height > 0.30 else "gate open"
        else:
            value = "open"
        terrain[move] = value
    return terrain


def known_blocked_reason(observation, action):
    """Classify a forbidden move using only the serialized map and gate measurement."""
    return {"wall": "wall", "gate closed": "closed_gate"}.get(adjacent_terrain(observation)[action])


def resolve_move_menu(observation, *, legal_mask=False, revisit_guard=False):
    """Return allowed moves and separate empty-legal and visited-only fallback flags."""
    if revisit_guard and not legal_mask:
        raise ValueError("The revisit guard requires the legal move mask")
    if not legal_mask:
        return tuple(MOVES), False, False
    terrain = adjacent_terrain(observation)
    legal = tuple(action for action, value in terrain.items() if value not in ("wall", "gate closed"))
    if not legal:
        return tuple(MOVES), True, False
    if not revisit_guard:
        return legal, False, False
    (r, c), _ = displayed_cells(observation)
    visited = observation["visited_cells"]
    fresh = tuple(action for action in legal if (r + MOVES[action][0], c + MOVES[action][1]) not in visited)
    return fresh or legal, False, not fresh
