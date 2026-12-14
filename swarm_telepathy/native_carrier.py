"""Prepare native role observations and constrain carrier moves using the communicated map."""

from .delivery_env import COMPASS, STATIONS, distances_to
from .delivery_map import MOVES, adjacent_terrain, displayed_cells, post_pickup_grid, resolve_move_menu


def route_move_menu(observation, visited, refusals):
    """Prefer shortest moves on the observed map, breaking ties in favor of unseen cells."""
    current, dock = displayed_cells(observation)
    grid = list(post_pickup_grid(observation))
    # A refused native translation identifies an obstructed destination on this mission.
    for (row, column), refused in refusals.items():
        for move in refused:
            dr, dc = MOVES[move]
            r, c = row + dr, column + dc
            if 0 <= r < len(grid) and 0 <= c < len(grid[r]) and (r, c) != current:
                grid[r] = grid[r][:c] + "#" + grid[r][c + 1 :]
    distance = distances_to(grid, dock)
    neighbors = {move: (current[0] + dr, current[1] + dc) for move, (dr, dc) in MOVES.items()}
    if current in distance and distance[current] > 0:
        progress = tuple(move for move, cell in neighbors.items() if distance.get(cell) == distance[current] - 1)
        fresh = tuple(move for move in progress if neighbors[move] not in visited)
        return fresh or progress, False, not fresh

    # Without a known route, keep local exploration available and honor measured obstructions.
    local = tuple(
        move
        for move, (r, c) in neighbors.items()
        if 0 <= r < len(grid) and 0 <= c < len(grid[r]) and grid[r][c] == "."
    )
    fresh = tuple(move for move in local if neighbors[move] not in visited)
    if local:
        return fresh or local, False, not fresh
    return resolve_move_menu({**observation, "visited_cells": visited}, legal_mask=True, revisit_guard=True)


def prepare_turn(role, messages, visited, refusals):
    """Return the v3 role prompt and the action menu for the native policy server."""
    if role in ("scout", "explorer"):
        menu = COMPASS if role == "scout" else STATIONS
        return {
            "messages": messages,
            "allowed_actions": list(menu),
            "empty_fallback": False,
            "revisit_fallback": False,
        }
    if role != "carrier" or len(messages) != 2:
        raise ValueError("Expected a native carrier turn with system and user messages")
    observation = {"messages": messages}
    current, _ = displayed_cells(observation)
    visits = [tuple(cell) for cell in visited]
    if not visits or visits[-1] != current:
        raise ValueError("Measured visit history must end at the observed carrier cell")
    text = messages[-1]["content"]
    if "Moves already refused from your current cell" in text:
        raise ValueError("Expected the archived native observation before v3 history")
    here = ", ".join(move for move in MOVES if move in refusals.get(current, ()))
    history = "; ".join(
        f"{cell}: {', '.join(move for move in MOVES if move in directions)}"
        for cell, directions in sorted(refusals.items())
        if directions
    )
    text += (
        f"\nMoves already refused from your current cell: {here or 'none'}. "
        f"Prior refusals by departure cell: {history or 'none'}."
    )
    text += "\nAdjacent: " + ", ".join(f"{move}: {kind}" for move, kind in adjacent_terrain(observation).items())
    text += "\nVisited this mission: " + ", ".join(map(str, visits[-20:]))
    eligible, empty, revisit = route_move_menu(observation, frozenset(visits), refusals)
    return {
        "messages": [messages[0], {**messages[1], "content": text}],
        "allowed_actions": list(eligible),
        "empty_fallback": empty,
        "revisit_fallback": revisit,
    }
