"""Plan-format training targets and assistant-only labels for carrier navigation."""

from .delivery_env import distances_to
from .delivery_map import MOVES, displayed_cells, post_pickup_grid

ROUTE_INSTRUCTION = (
    "Reply with two lines:\n"
    "ROUTE: <shortest sequence of moves from the current cell to the dispatched dock, e.g. N N W S>\n"
    "MOVE: <first move of that route>"
)


def route_observation(observation):
    """Append only the fixed response format to the carrier's v3 user message."""
    if observation["role"] != "carrier":
        return observation
    messages = observation["messages"]
    last = messages[-1]
    if last["role"] != "user":
        raise ValueError("A route request must end in a user message")
    return {
        **observation,
        "messages": [*messages[:-1], {**last, "content": last["content"] + "\n" + ROUTE_INSTRUCTION}],
    }


def canonical_route_target(messages, first_move):
    """Continue a specified shortest first move in north, east, south, west tie order."""
    observation = {"messages": messages}
    current, goal = displayed_cells(observation)
    distances = distances_to(post_pickup_grid(observation), goal)
    route = []
    while current != goal:
        for move, (dr, dc) in MOVES.items():
            neighbor = current[0] + dr, current[1] + dc
            if (route or move == first_move) and distances.get(neighbor) == distances[current] - 1:
                route.append(move)
                current = neighbor
                break
        else:
            raise ValueError("Carrier training label does not continue a shortest path")
    return f"ROUTE: {' '.join(route)}\nMOVE: {route[0]}"


def route_label_row(menu, max_length):
    """Supervise every generated assistant token and EOS at the same inference boundary."""
    if len(menu.tokens) != 1:
        raise ValueError("A full-route label requires exactly one assistant response")
    target = list(menu.tokens[0])
    ids = [*menu.prompt, *target]
    if len(ids) > max_length:
        raise ValueError(f"Exact route row has {len(ids)} tokens and exceeds the fixed length {max_length}")
    return {"input_ids": ids, "attention_mask": [1] * len(ids), "labels": [-100] * len(menu.prompt) + target}
