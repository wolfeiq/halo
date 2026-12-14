"""Backend-neutral mission action bridge; no Isaac Sim runtime is bundled or run."""

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Protocol

from .mission import ROLES, SITES, Action, Mission


@dataclass(frozen=True)
class PhysicalCommand:
    tick: int
    role: str
    kind: str
    target: str
    waypoint: tuple[float, float, float] | None


@dataclass(frozen=True)
class PhysicalOutcome:
    completed: bool
    node: str | None = None
    effect: bool | None = None


class ControllerBackend(Protocol):
    def run_many(self, commands: tuple[PhysicalCommand, ...]) -> Mapping[str, PhysicalOutcome]:
        """Complete one batch of high-level commands and return one outcome per role."""


class EmbodiedMissionBridge:
    """Advance the symbolic mission only after a controller confirms matching effects."""

    def __init__(self, mission: Mission, backend: ControllerBackend, node_poses: Mapping[str, tuple[float, float, float]]):
        missing = set(mission.graph) - set(node_poses)
        if missing:
            raise ValueError(f"node_poses is missing mission nodes: {sorted(missing)}")
        self.mission = mission
        self.backend = backend
        self.node_poses = dict(node_poses)
        self.events = []

    def _command(self, role: str, action: Action, observation: dict) -> PhysicalCommand | None:
        if not isinstance(action, Action) or action.kind not in observation["valid_kinds"] or action.kind == "hold":
            return None
        if action.kind in ("move", "clear"):
            if action.target not in observation["neighbors"]:
                return None
            if action.kind == "move" and action.target in observation["blocked_neighbors"]:
                return None
        elif action.kind == "scan":
            if action.target not in SITES:
                return None
        elif action.target:
            return None
        waypoint = self.node_poses[action.target] if action.target else None
        return PhysicalCommand(self.mission.tick, role, action.kind, action.target, waypoint)

    def _expected_effect(self, command: PhysicalCommand) -> bool:
        mission = self.mission
        if command.kind == "scan":
            return command.target == mission.case.target
        if command.kind == "clear":
            edge = tuple(sorted((mission.positions[command.role], command.target)))
            return edge in mission.blocked
        if command.kind == "pickup":
            return mission.positions[command.role] == mission.case.target and not mission.picked
        if command.kind == "drop":
            return mission.positions[command.role] == "H" and mission.carrying and mission.known_target is not None
        raise ValueError(f"no effect check for {command.kind!r}")

    def step(self, actions: Mapping[str, Action]) -> bool:
        """Send supported actions to a controller, then apply confirmed actions together."""
        if self.mission.done:
            raise RuntimeError("mission has already ended")
        unknown = set(actions) - set(ROLES)
        if unknown:
            raise ValueError(f"unknown mission roles: {sorted(unknown)}")
        requested = {role: actions.get(role, Action("hold")) for role in ROLES}
        commands = tuple(
            command
            for role in ROLES
            if (command := self._command(role, requested[role], self.mission.observe(role))) is not None
        )
        outcomes = self.backend.run_many(commands) if commands else {}
        if set(outcomes) != {command.role for command in commands}:
            raise ValueError("controller must return exactly one outcome per commanded role")
        confirmed = dict(requested)
        turn_events = []
        for command in commands:
            outcome = outcomes[command.role]
            if not isinstance(outcome, PhysicalOutcome) or not isinstance(outcome.completed, bool):
                raise ValueError("controller outcome must be PhysicalOutcome with a boolean completion")
            if not outcome.completed:
                confirmed[command.role] = Action("hold")
            elif command.kind == "move":
                if outcome.node != command.target:
                    raise ValueError("controller move did not reach the requested mission node")
            elif outcome.effect is not self._expected_effect(command):
                raise ValueError(f"controller {command.kind} effect disagrees with mission state")
            turn_events.append(
                {"tick": command.tick, "role": command.role, "kind": command.kind, "completed": outcome.completed}
            )
        done = self.mission.step(confirmed)
        self.events.extend(turn_events)
        return done
