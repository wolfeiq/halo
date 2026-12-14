"""Generate, score and compare fixed map-reading questions on fresh carrier layouts."""

import argparse
import hashlib
import json
import logging
import random
from collections import Counter, defaultdict
from fractions import Fraction
from pathlib import Path

import torch

from .delivery_env import DeliveryEnv, distances_to
from .delivery_evaluation import prompt_sha256
from .delivery_map import MOVES, displayed_cells, post_pickup_grid
from .delivery_map_formats import MAP_FORMATS, format_observation, open_directions
from .delivery_policy_eval import CheckpointPolicy
from .evaluate import BASE_MODEL, BASE_REVISION, hash_file
from .mission_data import read_jsonl, write_jsonl

logger = logging.getLogger(__name__)

BANDS = ("1", "2", "3", "4+")
TYPES = ("wall", "neighbors", "reachability")
SUBSETS = tuple("".join(m for bit, m in enumerate(MOVES) if (mask >> bit) & 1) for mask in range(16))
CODES = tuple(chr(65 + n) for n in range(16))
SYSTEM = "Answer the carrier's map-reading question using the displayed survey and post-pickup gate measurement."


def _choose(candidates, preferred, avoid, rng):
    fresh = [x for x in candidates if x not in avoid]
    pool = fresh or candidates
    return rng.choice([x for x in pool if x in preferred] or pool)


def _reachable_question(grid, target, yes, rng, seen):
    field = distances_to(grid, target)
    starts = [(r, c) for (r, c), d in sorted(field.items()) if 1 <= d <= 8]
    if not starts:
        raise ValueError(f"No nontrivial exact-step question from {target}")
    options = []
    for origin in starts:
        d = field[origin]
        for k in range(1, 9):
            reachable = k >= d and (k - d) % 2 == 0
            if reachable == yes and (origin, target, k) not in seen:
                options.append((origin, k, d))
    if not yes and rng.randrange(2) == 0:
        hard = [(o, k, d) for o, k, d in options if (k - d) % 2 == 0]
        if hard:
            options = hard
    origin, k, _ = rng.choice(options)
    seen.add((origin, target, k))
    return origin, k


def probe_questions(case):
    """Build twenty paired questions before applying any representation change."""
    env = DeliveryEnv(case["map_row"], case["settings"], prompt_version="v3", deadline_buffer_ticks=18)
    for _ in range(2):
        env.step(env.reference_action())
    observation = env.observe()
    grid = post_pickup_grid(observation)
    current, _ = displayed_cells(observation)
    rng = random.Random(case["seed"])
    kinds = list(TYPES) * 6 + list(TYPES[:2])
    rotation = case["seed"] % 20
    kinds = kinds[rotation:] + kinds[:rotation]
    seen = defaultdict(set)
    used = Counter()
    wall_blue = bool(rng.randrange(2))
    reach_blue = bool(rng.randrange(2))
    rows = []
    for i, kind in enumerate(kinds):
        band = i // 5 + 1
        cells = [
            (r, c)
            for r, row in enumerate(grid)
            for c in range(len(row))
            if min(4, abs(r - current[0]) + abs(c - current[1])) == band
        ]
        opened = [(r, c) for r, c in cells if grid[r][c] == "."]
        target = None
        if kind == "wall":
            want = wall_blue ^ (used[kind] % 2 == 1)
            target = _choose(cells, [(r, c) for r, c in cells if (grid[r][c] == "#") == want], seen[kind], rng)
            ask = f"Is cell {target} a wall or blocked gate after pickup? Answer Y or N."
            answer = "Y" if grid[target[0]][target[1]] == "#" else "N"
        elif kind == "neighbors":
            # A wall can be the reference coordinate; the queried cells are its four adjacent cells.
            target = _choose(cells, opened, seen[kind], rng)
            r, c = target
            directions = "".join(
                m
                for m, (dr, dc) in MOVES.items()
                if 0 <= r + dr < len(grid) and 0 <= c + dc < len(grid[r]) and grid[r + dr][c + dc] == "."
            )
            answer = CODES[SUBSETS.index(directions)]
            legend = ", ".join(f"{letter}={subset or 'none'}" for letter, subset in zip(CODES, SUBSETS, strict=True))
            ask = (
                f"Which of the four adjacent cells around {target} are open after pickup? "
                f"Consider the adjacent cells even if the named cell is blocked. Reply with the matching letter. {legend}."
            )
        else:
            yes = reach_blue ^ (used[kind] % 2 == 1)
            target = _choose([cell for cell in opened if open_directions(grid, cell)], set(), seen[kind], rng)
            source, k = _reachable_question(grid, target, yes, rng, seen["reach_pairs"])
            ask = (
                f"Is {target} reachable from {source} in exactly {k} one-cell moves after pickup? "
                "Moves must enter open cells. Revisiting cells is allowed. No waiting. Answer Y or N."
            )
            answer = "Y" if yes else "N"
        seen[kind].add(target)
        used[kind] += 1
        rows.append(
            {
                "question_id": f"{case['case_id']}/{i:02}",
                "case_id": case["case_id"],
                "geometry_sha256": case["geometry_sha256"],
                "kind": kind,
                "cell": target,
                "band": BANDS[band - 1],
                "question": ask,
                "answer": answer,
                "choices": CODES if kind == "neighbors" else ("Y", "N"),
            }
        )
    if len({r["question"] for r in rows}) != 20:
        raise ValueError(f"Duplicated question in {case['case_id']}")
    return observation, rows


def render_question(observation, row):
    body = observation["messages"][-1]["content"].replace(" Send your next one-cell move.", "")
    return [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": body + "\nMap-reading question: " + row["question"]},
    ]


def _ratio(rows):
    n = len(rows)
    correct = sum(r["prediction"] == r["answer"] for r in rows)
    return {"n": n, "correct": correct, "accuracy": correct / n if n else None}


def summarize_probe(rows):
    total = _ratio(rows)
    return {
        "decisions": total["n"],
        "correct": total["correct"],
        "accuracy": total["accuracy"],
        "accuracy_2plus": _ratio([r for r in rows if r["band"] != "1"])["accuracy"],
        "far": _ratio([r for r in rows if r["band"] != "1"]),
        "by_type": {t: _ratio([r for r in rows if r["kind"] == t]) for t in TYPES},
        "by_distance": {b: _ratio([r for r in rows if r["band"] == b]) for b in BANDS},
        "by_type_distance": {
            t: {b: _ratio([r for r in rows if r["band"] == b and r["kind"] == t]) for b in BANDS} for t in TYPES
        },
    }


def select_formats(summaries):
    if set(summaries) != set(MAP_FORMATS):
        raise ValueError("Format selection requires four step-612 summaries")
    score = {k: Fraction(v["far"]["correct"], v["far"]["n"]) for k, v in summaries.items()}
    ranked = sorted(MAP_FORMATS, key=lambda f: (-score[f], f))
    return [f for f in ranked if score[f] - score["F0"] >= Fraction(1, 10)][:2] or ranked[:1]


@torch.inference_mode()
def score_question(policy, messages, choices):
    token_ids = policy.tokenizer.apply_chat_template(
        messages, tokenize=True, add_generation_prompt=True, return_dict=False
    )
    menu = [policy.tokenizer.encode(ch, add_special_tokens=False) for ch in choices]
    if any(len(x) != 1 for x in menu) or len({x[0] for x in menu}) != len(choices):
        raise ValueError("Probe choices must map to distinct single tokens")
    inputs = torch.tensor([token_ids], device=policy.model.device)
    output = policy.model(input_ids=inputs, attention_mask=torch.ones_like(inputs), use_cache=False, logits_to_keep=1)
    scores = output.logits[0, -1, [x[0] for x in menu]].float().cpu().tolist()
    idx = max(range(len(choices)), key=scores.__getitem__)
    digest = hashlib.sha256(json.dumps(token_ids, separators=(",", ":")).encode()).hexdigest()
    return {
        "prediction": choices[idx],
        "choice_logits": scores,
        "choice_ids": [x[0] for x in menu],
        "prompt_tokens": len(token_ids),
        "rendered_tokens_sha256": digest,
    }


def main():
    logging.basicConfig(level=logging.INFO)
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", required=True, type=Path)
    parser.add_argument("--format", required=True, choices=MAP_FORMATS)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--adapter-sha256")
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    args.model, args.revision, args.dtype, args.device, args.profile, args.checkpoint = (
        BASE_MODEL,
        BASE_REVISION,
        "bfloat16",
        "cuda",
        "sft",
        None,
    )
    policy = None
    if not args.prepare_only:
        if not args.adapter or hash_file(args.adapter / "adapter_model.safetensors") != args.adapter_sha256:
            raise ValueError("Supply the registered adapter directory and SHA-256")
        policy = CheckpointPolicy(args)
        policy.model.set_adapter(policy.role_adapters["carrier"])
    cases = read_jsonl(args.cases)
    if (
        len(cases) != 300
        or len({c["case_id"] for c in cases}) != 300
        or any(c.get("split_slot") != "PR" for c in cases)
    ):
        raise ValueError("Expected the registered 300-case perception roster")
    rows = []
    for case in cases:
        observation, questions = probe_questions(case)
        observation = format_observation(observation, args.format)
        for q in questions:
            messages = render_question(observation, q)
            result = score_question(policy, messages, q["choices"]) if policy else {"messages": messages}
            rows.append({**q, "map_format": args.format, "prompt_sha256": prompt_sha256(messages), **result})
        if len(rows) % 500 == 0:
            logger.info("Scored %d perception questions", len(rows))
    args.output.mkdir(parents=True, exist_ok=True)
    path = args.output / ("decisions.jsonl" if policy else "questions.jsonl")
    write_jsonl(path, rows)
    if policy:
        summary = {
            **summarize_probe(rows),
            "map_format": args.format,
            "width": 1,
            "temperature": 0,
            "policy_sha256": policy.policy_sha256,
            "policy_identity": policy.identity,
            "adapter_sha256": args.adapter_sha256,
            "roster_sha256": hash_file(args.cases),
            "decisions_sha256": hash_file(path),
        }
        (args.output / "summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True, allow_nan=False) + "\n"
        )


if __name__ == "__main__":
    main()
