"""Render equivalent carrier observations from the visible pre-pickup survey."""

from .delivery_map import ADJACENCY_HEADER, MOVES, displayed_grid, render_grid

MAP_FORMATS = ("F0", "F1", "F2", "F3")


def open_directions(grid, cell):
    r, c = cell
    if grid[r][c] != ".":
        return ()
    return tuple(
        move
        for move, (dr, dc) in MOVES.items()
        if 0 <= r + dr < len(grid) and 0 <= c + dc < len(grid[r]) and grid[r + dr][c + dc] == "."
    )


def render_survey(grid, map_format):
    if map_format == "F0":
        return render_grid(grid)
    if map_format == "F3":
        return "\n".join(
            [ADJACENCY_HEADER]
            + [
                f"({r},{c}): {' '.join(open_directions(grid, (r, c))) or 'none'}"
                for r, row in enumerate(grid)
                for c, cell in enumerate(row)
                if cell == "."
            ]
        )
    if map_format not in ("F1", "F2"):
        raise ValueError(f"Unknown map format {map_format}")
    survey = "  " + " ".join(map(str, range(len(grid[0])))) + "\n"
    survey += "\n".join(f"{r} {' '.join(row)}" for r, row in enumerate(grid))
    if map_format == "F2":
        walls = [f"({r},{c})" for r, row in enumerate(grid) for c, cell in enumerate(row) if cell == "#"]
        survey += "\nSurvey wall coordinates: " + " ".join(walls)
    return survey


def format_observation(observation, map_format):
    """Replace only the original survey block; preserve every radio message verbatim."""
    if map_format not in MAP_FORMATS:
        raise ValueError(f"Unknown map format {map_format}")
    if map_format == "F0" or observation["role"] != "carrier":
        return observation
    grid = displayed_grid(observation)
    messages = observation["messages"]
    last = messages[-1]
    prior = "\n" + render_grid(grid) + "\n"
    if last["content"].count(prior) != 1:
        raise ValueError("Expected exactly one v3 survey block before formatting")
    text = last["content"].replace(prior, "\n" + render_survey(grid, map_format) + "\n")
    return {**observation, "messages": [*messages[:-1], {**last, "content": text}]}
