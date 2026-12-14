"""Run the role-local tunnel mission as one Halo multi-turn team episode."""

import importlib

from halo.entrypoints.script import with_distributed_teardown
from halo.environments.environment_base import EnvironmentBase
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import Message, StepOutcome
from halo.environments.registry import register_environment
from halo.inference.response import ENGINE_CUT_FINISH_REASONS
from scripts.training.grpo.environmental import main as training_main

from .mission import ROLES, Mission, case_from_dict
from .mission_policy import action_messages, parse_action


class HaloMissionEnvironment(EnvironmentBase):
    """Alternate robot turns, then apply their actions together for one team grade."""

    DEFAULT_MAX_TURNS = 192
    LENGTH_CUTOFF_NUDGE = "Your response was cut off. Return one complete action JSON object for this role."
    EMPTY_TURN_NUDGE = "Return one action JSON object for this role."
    rewrites_history_in_view = True

    def _reset_single(self, prompt, context=None):
        if not isinstance(context, dict) or not isinstance(context.get("case"), dict):
            raise ValueError("Mission episodes require a case object in context_fields")
        case = case_from_dict(context["case"])
        if prompt != case.id:
            raise ValueError("Mission prompt must equal the case ID")
        if case.deadline * len(ROLES) > self.max_turns:
            raise ValueError("max_turns must cover every role turn through the mission deadline")
        mission = Mission(case, failed_roles=tuple(context.get("failed_roles", ())))
        return self._init_trajectory(
            action_messages(ROLES[0], mission.observe(ROLES[0])),
            extra_info={
                "_mission": mission,
                "_role_index": 0,
                "_pending_actions": {},
                "case_id": case.id,
                "actions": [],
                "mission_result": mission.result(),
            },
        )

    def _step_single(self, trajectory, action, context=None):
        if context and context.get("finish_reason") in ENGINE_CUT_FINISH_REASONS:
            return self._recover_length_cutoff(trajectory)
        if not action.strip() and not (context or {}).get("tool_calls"):
            return self._recover_empty_turn(trajectory)
        mission = trajectory.info["_mission"]
        role_index = trajectory.info["_role_index"]
        role = ROLES[role_index]
        parsed = parse_action(action)
        trajectory.info["_pending_actions"][role] = parsed
        trajectory.info["actions"].append(
            {
                "tick": mission.tick,
                "role": role,
                "raw": action,
                "kind": parsed.kind,
                "target": parsed.target,
                "message": parsed.message,
            }
        )
        role_index += 1
        if role_index == len(ROLES):
            done = mission.step(trajectory.info["_pending_actions"])
            trajectory.info["_pending_actions"] = {}
            trajectory.info["mission_result"] = mission.result()
            role_index = 0
        else:
            done = False
        trajectory.info["_role_index"] = role_index
        if not done:
            next_role = ROLES[role_index]
            for message in action_messages(next_role, mission.observe(next_role)):
                trajectory.add_message(Message.from_dict(message))
        return StepOutcome(trajectory=trajectory, reward=0.0, done=done, truncated=False, info={})

    def _grade_episode(self, trajectory, context=None):
        mission = trajectory.info["_mission"]
        trajectory.info["mission_result"] = {**mission.result(), "truncated": trajectory.truncated}
        return EpisodeGrade(float(mission.success))

    def observation_view(self, messages):
        """Expose only the active role's prompt and any recovery turns for it."""
        latest_system = max(
            (index for index, message in enumerate(messages) if message.role == "system"), default=None
        )
        if latest_system is None:
            raise ValueError("Mission trajectory has no active role system message")
        return super().observation_view(messages[latest_system:])

    def rollout_metrics(self, trajectory):
        metrics = super().rollout_metrics(trajectory)
        result = trajectory.info["mission_result"]
        metrics.update(
            {
                "outcome/solve_rate": float(result["success"]),
                "episode/mission_ticks": float(result["ticks"]),
                "episode/wire_bytes": float(result["bytes_sent"]),
                "episode/unsupported_actions": float(result["unsupported_actions"]),
            }
        )
        return metrics


def build_halo_mission(env_config):
    return HaloMissionEnvironment(**env_config)


def register_halo_mission():
    register_environment("swarm_mission", build_halo_mission)


def main():
    # Under `python -m`, register the importable module's factory for Ray actors.
    importlib.import_module("swarm_telepathy.halo_mission").register_halo_mission()
    with_distributed_teardown(training_main)()


if __name__ == "__main__":
    main()
