"""Expert labelling, round lineage and exposure accounting for on-policy carrier training."""

import json
import random
from collections import Counter, defaultdict

from .delivery_data import accepted_carrier_moves
from .delivery_env import DeliveryEnv
from .delivery_evaluation import ACTION_CLASSES, prompt_sha256
from .delivery_route_training import canonical_route_target, route_observation
from .evaluate import hash_file

WARM_START_SHA256 = "b301b467c7513c1939f78e5955538a759df29be56281c31f848d607c979da5ea"
ORIGINAL_TRAIN_SHA256 = "b9dc7286036d982c110adaedb0c93439241e7032723078c4a7ed8a70b5db4d6a"
EXCLUSIONS_SHA256 = "0902d271a70761beb86ba569ff1edb24f9bafd6afa5673a71b3308ee2a73cf9f"
PAIR_SEEDS = (81072026, 81082026, 81092026)
MATCHED_ARMS = {f"{arm}-s{i}": seed for arm in ("P", "C") for i, seed in enumerate(PAIR_SEEDS, start=1)}
PROMPTS = {
    **dict.fromkeys(MATCHED_ARMS, "v3"),
    "A": "v1",
    "B": "v2",
    "Bprime": "v2",
    "D": "v3",
    "Ds2": "v3",
    "Dg": "v3",
    "E": "v4",
}
FIXED_LOOP_ARMS = frozenset({*MATCHED_ARMS, "Bprime", "D", "Ds2", "Dg", "E"})
FIXED_LOOP_BETAS = (0.5, 0.3, 0.15, 0.05)
LAYOUT_SEED = 39587


def write_json(path, value):
    path.write_text(json.dumps(value, indent=2, sort_keys=True, allow_nan=False) + "\n")


def round_dir(root, arm, number):
    return root / arm / f"round-{number}"


def parent_adapter(study, root, arm, number, *, training=False):
    if number == 1 or (training and arm in FIXED_LOOP_ARMS):
        directory = study / "adapters" / "checkpoint-612"
        expected = WARM_START_SHA256
    else:
        previous = round_dir(root, arm, number - 1)
        directory = previous / "checkpoint"
        expected = json.loads((previous / "checkpoint-receipt.json").read_bytes())["adapter_sha256"]
    if hash_file(directory / "adapter_model.safetensors") != expected:
        raise ValueError(f"Adapter checksum mismatch at {directory}")
    return directory, expected


def takeover_probability(arm, number):
    if arm in FIXED_LOOP_ARMS:
        return FIXED_LOOP_BETAS[number - 1]
    return 0.5 if number == 1 else 0


def round_seed(arm, number):
    """Return the registered seed for policy mixing, balancing and the trainer."""
    if arm in MATCHED_ARMS:
        return MATCHED_ARMS[arm]
    return 71062026 if arm == "Ds2" else LAYOUT_SEED + number


def collect_visits(cases, choose, arm, number, seed, *, transform=None, beta=None):
    """Run correct-dispatch missions and retain a labelled record for every visited carrier state."""
    beta = takeover_probability(arm, number) if beta is None else beta
    rng = random.Random(seed)
    envs = []
    summaries = []
    rows = []
    for case in cases:
        if case["split"] != "train":
            raise ValueError("DAgger collection accepts only training layouts")
        env = DeliveryEnv(
            case["map_row"],
            case["settings"],
            prompt_version=PROMPTS[arm],
            deadline_buffer_ticks=18 if arm in FIXED_LOOP_ARMS else 0,
        )
        prefix = []
        for role in ("scout", "explorer"):
            obs = env.observe()
            if obs["role"] != role:
                raise ValueError("Malformed radio prefix")
            action = env.reference_action()
            prefix.append({"observation": obs, "event": env.step(action)})
        envs.append(env)
        summaries.append({"case_id": case["case_id"], "scripted_prefix": prefix})

    while active := [i for i, env in enumerate(envs) if not env.done]:
        observations = [envs[i].observe() for i in active]
        base_observations = observations
        if transform is not None:
            observations = [transform(obs) for obs in observations]
        elif arm.startswith("P-s"):
            observations = [route_observation(obs) for obs in observations]
        actions = choose(observations)
        for i, obs, base, decision in zip(active, observations, base_observations, actions, strict=True):
            env = envs[i]
            accepted = list(accepted_carrier_moves(obs))
            expert = env.reference_action()
            route = decision if arm.startswith("P-s") else {}
            action = route["action"] if route else decision
            invalid_route = route and not route["route_parsed"] and action == "INVALID_ROUTE"
            if (action not in obs["allowed_actions"] and not invalid_route) or not accepted or expert not in accepted:
                raise ValueError("A policy action or reference label disagrees with the carrier menu")
            takeover = rng.random() < beta
            executed = expert if takeover else action
            rows.append(
                {
                    "case_id": cases[i]["case_id"],
                    "split": "train",
                    "round": number,
                    "decision_index": env.moves,
                    "geometry_sha256": cases[i]["geometry_sha256"],
                    "prompt_version": PROMPTS[arm],
                    **({"base_prompt_sha256": prompt_sha256(base["messages"])} if transform else {}),
                    **obs,
                    "prompt_sha256": prompt_sha256(obs["messages"]),
                    "accepted_actions": accepted,
                    "reference_action": expert,
                    "policy_action": action,
                    **({"route_decision": route} if route else {}),
                    "expert_takeover": takeover,
                    "event": env.step(executed),
                }
            )
    for summary, env in zip(summaries, envs, strict=True):
        summary.update(delivered=env.success, reason=env.reason, moves=env.moves, ticks=env.tick)
    return rows, summaries


def training_examples(originals, visits, seed, *, weight_disagreement=False, plan=False, transform=None):
    """Balance original action buckets and expand shortest labels with the registered visit weights."""
    buckets = defaultdict(list)
    by_action = {action: role for role, actions in ACTION_CLASSES.items() for action in actions}
    for item in originals:
        messages = item["messages"]
        if messages[-1]["role"] != "assistant":
            raise ValueError("Invalid original demonstration")
        action = messages[-1]["content"]
        role = by_action[action]
        prompt = messages[:-1]
        if transform is not None:
            prompt = transform({"role": role, "messages": prompt})["messages"]
        elif plan and role == "carrier":
            prompt = route_observation({"role": role, "messages": prompt})["messages"]
        if plan and role == "carrier" and accepted_carrier_moves({"messages": prompt})[0] != action:
            raise ValueError("Original carrier demonstration differs from the canonical reference")
        buckets[role, action].append(prompt)
    if set(by_action) != {action for _, action in buckets}:
        raise ValueError("Original demonstrations do not cover every role and action")
    rng = random.Random(seed)
    target = max(map(len, buckets.values()))
    examples = []
    seen = {}
    for (role, action), messages in sorted(buckets.items()):
        for prompt in messages:
            key = prompt_sha256(prompt)
            if key in seen:
                raise ValueError("Duplicate original demonstration")
            seen[key] = (action,)
        times, extra = divmod(target, len(messages))
        examples.extend((role, prompt, action) for prompt in [*messages * times, *rng.sample(messages, extra)])
    original_count = len(examples)
    disagreements = extra_exposures = 0
    visit_keys = set()
    for row in visits:
        if row["split"] != "train" or row["role"] != "carrier":
            raise ValueError("DAgger dataset contains a non-training carrier row")
        prompt = row["messages"]
        key = prompt_sha256(prompt)
        targets = tuple(row["accepted_actions"])
        if key != row["prompt_sha256"] or not targets or not set(targets) <= set(ACTION_CLASSES["carrier"]):
            raise ValueError("Invalid DAgger prompt or shortest-path label")
        if len(set(targets)) != len(targets):
            raise ValueError("Repeated DAgger label")
        if key in seen and targets != seen[key]:
            raise ValueError("Inconsistent labels for identical prompts")
        if key in seen and not weight_disagreement:
            continue
        seen[key] = targets
        visit_keys.add(key)
        weight = 1
        if weight_disagreement:
            invalid_route = (
                plan and row["policy_action"] == "INVALID_ROUTE" and row["route_decision"]["route_parsed"] is False
            )
            if row["policy_action"] not in ACTION_CLASSES["carrier"] and not invalid_route:
                raise ValueError("Invalid DAgger policy proposal")
            if row["policy_action"] not in targets:
                weight = 2
                disagreements += 1
                extra_exposures += len(targets)
        examples.extend(("carrier", prompt, action) for _ in range(weight) for action in targets)
    rng.shuffle(examples)
    counts = {
        "original_unique_rows": len(originals),
        "original_exposures_per_epoch": original_count,
        "original_exposures_per_role_action": target,
        "dagger_visited_rows": len(visits),
        "dagger_distinct_prompts": len(visit_keys),
        "dagger_disagreement_visits": disagreements if weight_disagreement else None,
        "dagger_additional_disagreement_exposures": extra_exposures,
        "dagger_accepted_label_exposures_per_epoch": len(examples) - original_count,
        "total_exposures_per_epoch": len(examples),
        "classes": dict(sorted(Counter(f"{role}/{action}" for role, _, action in examples).items())),
        "tie_handling": (
            "one branch-token CE example per accepted label per visit, doubled on policy disagreement"
            if weight_disagreement
            else "one branch-token CE example per distinct accepted label per distinct prompt"
        ),
    }
    if plan:
        examples = [
            (role, prompt, canonical_route_target(prompt, action) if role == "carrier" else action)
            for role, prompt, action in examples
        ]
        counts["tie_handling"] = (
            "one canonical full-route CE target per accepted first move per visit, doubled on disagreement"
        )
    return examples, counts
