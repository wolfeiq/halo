"""Score frozen radios and a role-specific carrier, or collect expert-labelled DAgger training visits."""

import random
from argparse import Namespace
from contextlib import nullcontext
from importlib.metadata import version

import torch

from .delivery_dagger_data import PAIR_SEEDS
from .delivery_data import accepted_carrier_moves
from .delivery_env import DeliveryEnv
from .delivery_evaluation import prompt_sha256
from .delivery_map import MOVES, adjacent_terrain, displayed_cells
from .delivery_policy import action_menus
from .delivery_policy_eval import CheckpointPolicy
from .evaluate import BASE_MODEL, BASE_REVISION, hash_file
from .unaided_controller import move_menu

RADIO_SHA = "b1135bf7a43295011576848b482f0c855f3a40060010b6d7736bd699188aa86b"


class Roles:
    def __init__(self, radio, carrier, expected):
        if hash_file(radio / "adapter_model.safetensors") != RADIO_SHA:
            raise ValueError("Frozen radio hash differs")
        policy = CheckpointPolicy(
            Namespace(
                model=BASE_MODEL,
                revision=BASE_REVISION,
                profile="sft",
                adapter=radio,
                checkpoint=None,
                dtype="bfloat16",
                device="cuda",
            )
        )
        self.model, self.tokenizer = policy.model, policy.tokenizer
        if carrier is not None and hash_file(carrier / "adapter_model.safetensors") != expected:
            raise ValueError("Carrier adapter hash differs")
        self.carrier = "shared" if expected == RADIO_SHA else "carrier" if carrier is not None else None
        if self.carrier == "carrier":
            self.model.load_adapter(str(carrier), adapter_name="carrier", is_trainable=False)
        self.model.eval().requires_grad_(False)
        self.identity = {
            "base": policy.identity,
            "runtime": {
                "torch": version("torch"),
                "transformers": version("transformers"),
                "peft": version("peft"),
                "model_class": self.model.get_base_model().__class__.__name__,
                "gpu": torch.cuda.get_device_name(),
                "dtype": str(next(self.model.parameters()).dtype),
                "trainable_parameters": sum(p.numel() for p in self.model.parameters() if p.requires_grad),
            },
            "carrier_sha256": expected,
            "role_to_adapter": {"scout": RADIO_SHA, "explorer": RADIO_SHA, "carrier": expected},
        }

    @torch.inference_mode()
    def choose(self, role, observations, width):
        adapter = self.carrier if role == "carrier" else "shared"
        if adapter:
            self.model.set_adapter(adapter)
            self.model.requires_grad_(False)
        with self.model.disable_adapter() if adapter is None else nullcontext():
            laws = action_menus(self.model, self.tokenizer, observations, forward_batch_size=width)
        return [dict(zip(law.actions, law.logps.cpu().tolist(), strict=True)) for law in laws]


def roll(cases, roles, mode, *, arm=None, seed=1, number=1, diagnostic_seed=None, beta=0.05):
    """Inference consumes only observe() and measured visits. Oracle calls follow model decisions."""
    if diagnostic_seed is not None and any(c.get("split_slot") != "S6" for c in cases):
        raise ValueError("Diagnostic recollection requires the S6 selection roster")
    if arm and diagnostic_seed is None and any(c["split"] != "train" for c in cases):
        raise ValueError("Training requires an exclusively training roster")
    if mode == "ceiling" and arm:
        raise ValueError("DAgger collection requires raw policy")
    mix = random.Random(PAIR_SEEDS[seed - 1] if diagnostic_seed is None else diagnostic_seed)
    inject = random.Random(20261211 + 10000 * seed + number + (diagnostic_seed or 0))
    envs = [DeliveryEnv(c["map_row"], c["settings"], prompt_version="v3", deadline_buffer_ticks=18) for c in cases]
    histories = [[env.cell] for env in envs]
    refusals = [{} for _ in cases]
    records = [[] for _ in cases]
    visits = []
    width = 16 if arm else 1
    while active := [i for i, e in enumerate(envs) if not e.done]:
        observations = [envs[i].observe() for i in active]
        role = observations[0]["role"]
        if any(o["role"] != role for o in observations):
            raise ValueError("Batched environments are out of phase")
        for i, obs, scores in zip(active, observations, roles.choose(role, observations, width), strict=True):
            e = envs[i]
            menu = obs["allowed_actions"]
            if role == "carrier":
                if mode == "ceiling":
                    # The ceiling is the only mode that may load the planner.
                    from .native_carrier import route_move_menu  # noqa: PLC0415

                    menu = route_move_menu(obs, frozenset(histories[i]), refusals[i])[0]
                else:
                    menu = move_menu(mode, obs, histories[i])[0]
            chosen = max(menu, key=scores.__getitem__)
            expert_dispatch = arm is not None and role in ("scout", "explorer")
            action = e.reference_action() if expert_dispatch else chosen
            before = e.cell
            tick = e.tick
            row = {
                "role": role,
                "messages": obs["messages"],
                "allowed_actions": list(menu),
                "menu_logps": scores,
                "policy_action": chosen,
                "dispatch_source": ("v5-expert" if expert_dispatch else "frozen-radio") if role != "carrier" else None,
                "prompt_sha256": prompt_sha256(obs["messages"]),
                "cell_before": list(before),
                "tick": tick,
            }
            if role == "carrier":
                # These labels are never passed to the inference backend.
                accepted = list(accepted_carrier_moves(obs))
                terrain = adjacent_terrain(obs)
                legal = [m for m in MOVES if terrain[m] not in ("wall", "gate closed")]
                alternatives = [m for m in legal if m not in accepted]
                expert = e.reference_action()
                if expert not in accepted:
                    raise ValueError("Expert and shortest-move labels disagree")
                injection = arm == "N" and inject.random() < 0.15 and bool(alternatives)
                takeover = bool(arm and not injection and mix.random() < beta)
                if injection:
                    action = inject.choice(alternatives)
                elif takeover:
                    action = expert
                cur, goal = displayed_cells(obs)
                dr, dc = MOVES[action]
                dest = cur[0] + dr, cur[1] + dc
                closer = sum((a - b) ** 2 for a, b in zip(dest, goal, strict=True)) < sum(
                    (a - b) ** 2 for a, b in zip(cur, goal, strict=True)
                )
                row.update(
                    accepted_actions=accepted,
                    reference_action=expert,
                    expert_takeover=takeover,
                    injection=injection,
                    known_blocked=action not in legal,
                    legal_exits=len(legal),
                    closer=closer,
                )
            event = e.step(action)
            row.update(action=action, event=event, cell_after=list(e.cell), tick_after=e.tick)
            if role == "carrier":
                row["revisit"] = e.cell != before and e.cell in histories[i]
                row["junction_error"] = len(legal) >= 2 and closer and event.get("reported_progress_cells", 0) < 0
                row["oscillation"] = (
                    e.cell != before
                    and len(histories[i]) > 1
                    and histories[i][-2] == e.cell
                    and records[i][-1].get("cell_before") == list(e.cell)
                )
                if e.cell != before:
                    histories[i].append(e.cell)
                elif event.get("blocked"):
                    refusals[i].setdefault(before, set()).add(action)
                if arm:
                    visits.append(
                        {
                            **obs,
                            **row,
                            "case_id": cases[i]["case_id"],
                            "split": cases[i]["split"],
                            "round": number,
                            "decision_index": e.moves - 1,
                            "geometry_sha256": cases[i]["geometry_sha256"],
                            "prompt_version": "v3",
                        }
                    )
            records[i].append(row)
    episodes = []
    for c, e, trace in zip(cases, envs, records, strict=True):
        carrier = [t for t in trace if t["role"] == "carrier"]
        advances = sum(t["event"].get("reported_progress_cells") == 1 for t in carrier)
        episodes.append(
            {
                "case_id": c["case_id"],
                "delivered": e.success,
                "reason": e.reason,
                "terminal_tick": e.tick,
                "deadline": e.deadline,
                "trace": trace,
                "carrier_attempts": len(carrier),
                "progress_moves": advances,
                "revisits": sum(t["revisit"] for t in carrier),
                "loop": sum(t["oscillation"] for t in carrier) >= 3,
                "known_blocked": sum(t["known_blocked"] for t in carrier),
                "junction_errors": sum(t["junction_error"] for t in carrier),
                "first_deviation": next(
                    (i for i, t in enumerate(carrier, 1) if t["action"] not in t["accepted_actions"]), None
                ),
            }
        )
    attempts = sum(e["carrier_attempts"] for e in episodes)
    summary = {
        "scheduled": len(cases),
        "delivered": sum(e["delivered"] for e in episodes),
        "carrier_attempts": attempts,
        "progress_rate": sum(e["progress_moves"] for e in episodes) / attempts if attempts else None,
    }
    return episodes, visits, summary
