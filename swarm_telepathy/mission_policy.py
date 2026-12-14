"""Render role-local mission observations and parse high-level robot actions."""

import json
from dataclasses import asdict

from .mission import Action

ROLE_GUIDANCE = {
    "scout": "Use scan with target A, B, or C to inspect one site from the air. Report a confirmed site as TARGET:A, TARGET:B, or TARGET:C.",
    "explorer": "Clear blocked routes needed by the team. Report a cleared route as OPEN:A, OPEN:B, or OPEN:C.",
    "manipulator": "Use received reports to find the item, pick it up, and return home to drop it.",
}
ACTION_SYSTEM = (
    "You control the {role} in a simulated rescue team. {guidance} "
    "Use only this role's observation and inbox. Move only to an adjacent node. "
    "Output exactly one JSON object with string keys kind, target, message and no other text. "
    "Choose kind from valid_kinds. Set unused target and message to empty strings. "
    "Messages are optional ASCII radio payloads; do not claim a fact you did not observe."
)


def action_messages(role, observation):
    if observation["role"] != role:
        raise ValueError("Observation role does not match the requested policy role")
    visible = {key: value for key, value in observation.items() if key != "case_id"}
    return [
        {"role": "system", "content": ACTION_SYSTEM.format(role=role, guidance=ROLE_GUIDANCE[role])},
        {"role": "user", "content": json.dumps(visible, sort_keys=True, separators=(",", ":"), ensure_ascii=True)},
    ]


def action_text(action):
    return json.dumps(asdict(action), sort_keys=True, separators=(",", ":"), ensure_ascii=True)


def parse_action(text):
    try:
        value = json.loads(text.strip())
    except (ValueError, TypeError):
        return Action("invalid")
    if not isinstance(value, dict) or set(value) != {"kind", "target", "message"}:
        return Action("invalid")
    if not all(isinstance(value[key], str) for key in value):
        return Action("invalid")
    return Action(value["kind"], value["target"], value["message"])
