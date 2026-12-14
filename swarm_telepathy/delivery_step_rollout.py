"""Branch every on-policy carrier decision and measure independent current-policy suffix returns."""

from copy import deepcopy
from dataclasses import dataclass

from .delivery_env import DeliveryEnv


@dataclass
class MoveSample:
    action: str
    menu: object
    logps: tuple
    reply: str | None = None
    route_prefix_tokens: tuple = ()

    def route_event(self):
        return {
            "reply": self.reply,
            "move_prefix_tokens": self.route_prefix_tokens,
            "move_token_ids": [tokens[0] for tokens in self.menu.tokens] if self.menu is not None else [],
            "behavior_menu_logps": self.logps,
        }


@dataclass
class FocalState:
    case_id: str
    geometry: str
    index: int
    distance: int
    samples: list
    branches: list


def suffix_return(distance_before, distance_after, delivered, decisions):
    """Sum physical post-gate potential differences with gamma one at all terminals."""
    return float(delivered) + distance_before - distance_after - 0.02 * decisions


def collect_focal_states(cases, draw):
    """Sample eight moves per visited state; independently complete every candidate until termination."""
    active = []
    for case in cases:
        env = DeliveryEnv(case["map_row"], case["settings"], prompt_version="v3", deadline_buffer_ticks=18)
        for _ in range(2):
            env.step(env.reference_action())
        if not env.done:
            active.append((case, env))
    states, suffixes = [], []
    while active:
        samples = draw([env for _, env in active], 8)
        next_active = []
        for (case, env), moves in zip(active, samples, strict=True):
            if len(moves) != 8:
                raise ValueError("A focal carrier state requires eight sampled candidates")
            state = FocalState(
                case["case_id"], case["geometry_sha256"], env.moves + 1, env.dispatched_distance, moves, []
            )
            states.append(state)
            for move in moves:
                branch = deepcopy(env)
                branch.step(move.action)
                trace = {"actions": [move.action]}
                if move.reply is not None:
                    trace["route_samples"] = [move.route_event()]
                state.branches.append(trace)
                suffixes.append((state, branch, trace))
            env.step(moves[0].action)
            if not env.done:
                next_active.append((case, env))
        active = next_active
    while suffixes:
        live = []
        for state, env, trace in suffixes:
            if env.done:
                trace.update(
                    reason=env.reason,
                    delivered=env.success,
                    final_distance=env.dispatched_distance,
                    return_value=suffix_return(
                        state.distance, env.dispatched_distance, env.success, len(trace["actions"])
                    ),
                )
            else:
                live.append((state, env, trace))
        if not live:
            break
        chosen = draw([env for _, env, _ in live], 1)
        for (_, env, trace), (move,) in zip(live, chosen, strict=True):
            env.step(move.action)
            trace["actions"].append(move.action)
            if move.reply is not None:
                trace["route_samples"].append(move.route_event())
        suffixes = live
    return states
