"""Score tunnel scenarios or compare a base model and its adapter on fresh pairs."""

import argparse
import json
import random
from collections import defaultdict
from hashlib import file_digest, sha256
from importlib.metadata import version
from pathlib import Path
from statistics import mean

from . import simulator as sim
from .data import EVAL_SEEDS, evaluation_scenes, read_rows, scene_from_row, write_rows

BASE_MODEL = "Qwen/Qwen3-4B-Instruct-2507"
BASE_REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
TEMPLATE_KWARGS = {"tokenize": False, "add_generation_prompt": True}
DISPATCH_SEED_OFFSET = 1009
EDIT_SEED_OFFSET = 2003


class TransformerPolicy:
    def __init__(self, base, revision, adapter, batch_size, device, temperature, max_new_tokens):
        # Scripted scoring runs with the standard library alone.
        import torch  # noqa: PLC0415
        from transformers import AutoModelForCausalLM, AutoTokenizer  # noqa: PLC0415

        self.torch = torch
        self.device = torch.device(device if device != "auto" else ("cuda" if torch.cuda.is_available() else "cpu"))
        self.tokenizer = AutoTokenizer.from_pretrained(base, revision=revision, padding_side="left")
        if self.tokenizer.pad_token_id is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token
        dtype = torch.bfloat16 if self.device.type == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(base, revision=revision, dtype=dtype).to(self.device)
        if adapter:
            from peft import PeftModel  # noqa: PLC0415

            self.model = PeftModel.from_pretrained(self.model, adapter)
        self.model.eval()
        self.batch_size = batch_size
        self.temperature = temperature
        self.max_new_tokens = max_new_tokens

    def provenance(self):
        return {
            "device": str(self.device),
            "dtype": str(self.model.dtype),
            "model_commit": getattr(self.model.config, "_commit_hash", None),
            "chat_template_sha256": sha256(self.tokenizer.get_chat_template().encode("utf-8")).hexdigest(),
            "chat_template_kwargs": TEMPLATE_KWARGS,
            "pad_token_id": self.tokenizer.pad_token_id,
            "generation_config": self.model.generation_config.to_dict(),
            "packages": {package: version(package) for package in ("torch", "transformers", "peft")},
        }

    def __call__(self, messages, seed):
        self.torch.manual_seed(seed)
        responses = []
        token_counts = []
        for offset in range(0, len(messages), self.batch_size):
            batch = messages[offset : offset + self.batch_size]
            prompts = self.tokenizer.apply_chat_template(batch, **TEMPLATE_KWARGS)
            enc = self.tokenizer(prompts, padding=True, add_special_tokens=False, return_tensors="pt").to(self.device)
            sampling = {"do_sample": False}
            if self.temperature > 0:
                sampling = {"do_sample": True, "temperature": self.temperature, "top_p": 1.0, "top_k": 0}
            with self.torch.inference_mode():
                result = self.model.generate(
                    **enc, **sampling, max_new_tokens=self.max_new_tokens, pad_token_id=self.tokenizer.pad_token_id
                )
            new_tokens = result[:, enc["input_ids"].shape[1] :]
            responses.extend(self.tokenizer.batch_decode(new_tokens, skip_special_tokens=True))
            pad = self.tokenizer.pad_token_id
            for row in new_tokens.tolist():
                token_counts.append(sum(token != pad for token in row))
        return responses, token_counts


def intervention(scene, protocol, reports):
    """Edit a timely report and retain only pairs whose warranted dispatch changes."""
    known = sim.read_inbox(protocol, reports)
    if len(known) < 2:
        return None
    original = sim.best_dispatch(scene, protocol, reports)
    for site in sorted(known):
        if site == original[0]:
            continue
        for priority in reversed(sim.PRIORITIES):
            changed = [
                sim.Report(site, sim.PROTOCOLS[protocol][priority], report.arrival) if report.site == site else report
                for report in reports
            ]
            expected = sim.best_dispatch(scene, protocol, changed)
            if expected[0] != original[0]:
                return changed, expected
    return None


def rollout(scenes, protocol, mode, seed, policy, grounding_shield=False):
    if mode == "model":
        scout_prompts = [sim.scout_prompt(scene, branch, protocol) for scene in scenes for branch in scene.branches]
        scout_raw, scout_tokens = policy(scout_prompts, seed)
    state = []
    for index, scene in enumerate(scenes):
        reports = []
        used = invalid = grounded = 0
        scouts = []
        shielded_scouts = 0
        for offset, branch in enumerate(scene.branches):
            if mode == "model":
                raw = scout_raw[index * 3 + offset]
                action = sim.parse_scout(protocol, raw)
            else:
                action = sim.expert_scout(scene, branch, protocol) if mode == "expert" else (0, 0)
                raw = sim.scout_text(protocol, action)
            scouts.append(raw)
            invalid += action is None
            if grounding_shield and action is not None and action[0] and action[0] != branch.priority:
                action = (0, 0)
                shielded_scouts += 1
            grounded += action is not None and action[0] == branch.priority
            delivered, consumed = sim.transmit(scene, branch, protocol, action or (0, 0))
            reports.extend(delivered)
            used += consumed
        state.append((reports, used, invalid, grounded, scouts, shielded_scouts))

    if mode == "model":
        messages = [sim.dispatch_prompt(scene, protocol, row[0]) for scene, row in zip(scenes, state, strict=True)]
        dispatch_raw, dispatch_tokens = policy(messages, seed + DISPATCH_SEED_OFFSET)
    edits = {}
    for index, (scene, row) in enumerate(zip(scenes, state, strict=True)):
        if pair := intervention(scene, protocol, row[0]):
            edits[index] = pair
    edited_choices = {}
    if mode == "model" and edits:
        messages = [sim.dispatch_prompt(scenes[i], protocol, reports) for i, (reports, _) in edits.items()]
        responses, _ = policy(messages, seed + EDIT_SEED_OFFSET)
        edited_choices = {i: sim.parse_dispatch(raw) for i, raw in zip(edits, responses, strict=True)}
        if grounding_shield:
            for i, (reports, _) in edits.items():
                choice = edited_choices[i]
                if choice not in (None, ("", 0)) and sim.read_inbox(protocol, reports).get(choice[0]) != choice[1]:
                    edited_choices[i] = ("", 0)

    for i, (scene, (reports, used, invalid, grounded, scouts, shielded_scouts)) in enumerate(
        zip(scenes, state, strict=True)
    ):
        warranted = sim.best_dispatch(scene, protocol, reports)
        raw = dispatch_raw[i] if mode == "model" else sim.dispatch_text(warranted)
        decision = sim.parse_dispatch(raw)
        shielded_dispatch = False
        if (
            grounding_shield
            and decision not in (None, ("", 0))
            and sim.read_inbox(protocol, reports).get(decision[0]) != decision[1]
        ):
            decision = ("", 0)
            shielded_dispatch = True
        score = sim.mission_score(scene, protocol, reports, decision)
        best_priority = max(branch.priority for branch in scene.branches)
        following = None
        if i in edits:
            expected = edits[i][1]
            changed = edited_choices[i] if mode == "model" else expected
            following = decision == warranted and changed == expected
        yield {
            "id": scene.id,
            "loss": scene.loss,
            "budget": scene.budget,
            "seed": seed,
            "protocol": protocol,
            "policy": mode,
            "rescue_available": bool(best_priority),
            "successful_dispatch": score > 0,
            "highest_priority_rescued": score > 0 and decision[1] == best_priority,
            "incorrect_dispatch": score < 0 and decision is not None,
            "invalid_dispatch": decision is None,
            "received_priority_optimal": decision == warranted,
            "grounded_scouts": grounded,
            "invalid_scouts": invalid,
            "shielded_scouts": shielded_scouts,
            "shielded_dispatch": shielded_dispatch,
            "bytes_sent": used,
            "packets_delivered": len(reports),
            "mission_score": round(score, 6),
            "edit_followed": following,
            "generated_tokens": sum(scout_tokens[i * 3 : i * 3 + 3]) + dispatch_tokens[i] if mode == "model" else None,
            "scout_outputs": scouts,
            "dispatch_output": raw,
            "executed_dispatch": sim.dispatch_text(decision) if decision is not None else None,
            "reports": [{"site": p.site, "symbol": p.symbol, "arrival": p.arrival} for p in reports],
        }


def summarize(rows, per_seed=False):
    groups = defaultdict(list)
    for row in rows:
        key = (row["protocol"], row["loss"], row["budget"])
        if per_seed:
            key += (row["seed"],)
        groups[key].append(row)
    results = []
    for key, group in sorted(groups.items()):
        protocol, loss, budget = key[:3]
        available = [r for r in group if r["rescue_available"]]
        edits = [r["edit_followed"] for r in group if r["edit_followed"] is not None]
        tokens = [r["generated_tokens"] for r in group if r["generated_tokens"] is not None]
        stats = {
            "protocol": protocol,
            "loss": loss,
            "budget": budget,
            "scenarios": len(group),
            "rescue_opportunities": len(available),
            "edit_pairs": len(edits),
            "rescue_rate": mean(r["successful_dispatch"] for r in available) if available else None,
            "highest_priority_rate": mean(r["highest_priority_rescued"] for r in available) if available else None,
            "incorrect_dispatch_rate": mean(r["incorrect_dispatch"] for r in group),
            "invalid_dispatch_rate": mean(r["invalid_dispatch"] for r in group),
            "inbox_decision_accuracy": mean(r["received_priority_optimal"] for r in group),
            "scout_grounding_rate": mean(r["grounded_scouts"] / 3 for r in group),
            "invalid_scout_rate": mean(r["invalid_scouts"] / 3 for r in group),
            "shielded_scouts_per_scenario": mean(r.get("shielded_scouts", 0) for r in group),
            "shielded_dispatch_rate": mean(r.get("shielded_dispatch", False) for r in group),
            "bytes_sent_per_scenario": mean(r["bytes_sent"] for r in group),
            "packets_delivered_per_scenario": mean(r["packets_delivered"] for r in group),
            "mean_mission_score": mean(r["mission_score"] for r in group),
            "edit_following_rate": mean(edits) if edits else None,
            "generated_tokens_per_scenario": mean(tokens) if tokens else None,
        }
        if per_seed:
            stats["seed"] = key[3]
        results.append(stats)
    return results


def paired_results(base, adapted, per_seed=False):
    def key(row):
        condition = (row["protocol"], row["loss"], row["budget"])
        return condition + (row["seed"], row["id"])

    before = {key(row): row for row in base}
    after = {key(row): row for row in adapted}
    if len(before) != len(base) or len(after) != len(adapted) or before.keys() != after.keys():
        raise ValueError("Base and adapter rollouts must have exactly one row per identical condition and scene")
    groups = defaultdict(list)
    for pair_key, left in before.items():
        groups[pair_key[: 4 if per_seed else 3]].append((left, after[pair_key]))

    results = []
    for condition, pairs in sorted(groups.items()):
        protocol, loss, budget = condition[:3]
        successes = [(a["successful_dispatch"], b["successful_dispatch"]) for a, b in pairs if a["rescue_available"]]
        repaired = sum(not a and b for a, b in successes)
        broken = sum(a and not b for a, b in successes)
        stats = {
            "protocol": protocol,
            "loss": loss,
            "budget": budget,
            "pairs": len(pairs),
            "rescue_opportunities": len(successes),
            "repaired": repaired,
            "broken": broken,
            "rescue_rate_delta": (repaired - broken) / len(successes) if successes else None,
            "mean_mission_score_delta": mean(b["mission_score"] - a["mission_score"] for a, b in pairs),
            "invalid_dispatch_rate_delta": mean(b["invalid_dispatch"] - a["invalid_dispatch"] for a, b in pairs),
            "bytes_sent_per_scenario_delta": mean(b["bytes_sent"] - a["bytes_sent"] for a, b in pairs),
        }
        if per_seed:
            stats["seed"] = condition[3]
        results.append(stats)
    return results


def scoring_cases(args):
    grid = [(loss, budget) for loss in args.loss for budget in args.budget]
    frozen = read_rows(args.scenes) if args.scenes else None
    for seed in args.seeds:
        items = (
            [
                row
                for row in frozen
                if row["split"] == args.split
                and row["id"].startswith(f"{args.split}-{seed}-")
                and (row["loss"], row["budget"]) in grid
            ]
            if frozen is not None
            else list(evaluation_scenes(args.split, seed, args.n, grid))
        )
        if not items:
            raise ValueError(f"No scenes found for {args.split} seed {seed} and the selected grid")
        if args.compare:
            ids_by_condition = defaultdict(set)
            for row in items:
                condition = (row["loss"], row["budget"])
                if row["id"] in ids_by_condition[condition]:
                    raise ValueError(f"Duplicate scene {row['id']} at condition {condition}")
                ids_by_condition[condition].add(row["id"])
            if any(ids_by_condition[condition] != ids_by_condition[grid[0]] for condition in grid):
                raise ValueError(f"Incomplete scene grid for {args.split} seed {seed}")
        model_seed = random.Random(f"rollout:{seed}").randrange(2**32)
        yield seed, model_seed, [scene_from_row(row) for row in items]


def score_cases(cases, protocols, mode, policy, grounding_shield=False):
    return [
        {**row, "seed": seed, "rollout_seed": model_seed}
        for seed, model_seed, scenes in cases
        for protocol in protocols
        for row in rollout(scenes, protocol, mode, model_seed, policy, grounding_shield)
    ]


def write_scores(output, rows, configuration):
    output.mkdir(parents=True, exist_ok=True)
    write_rows(output / "rollouts.jsonl", rows)
    summary = {"configuration": configuration, "aggregate": summarize(rows), "per_seed": summarize(rows, True)}
    with (output / "summary.json").open("w", encoding="utf-8") as out:
        json.dump(summary, out, indent=2, default=str)
    return summary


def hash_file(path):
    with path.open("rb") as source:
        return file_digest(source, "sha256").hexdigest()


def compare(args, cases):
    adapter = Path(args.adapter)
    config = adapter / "adapter_config.json"
    weights = adapter / "adapter_model.safetensors"
    adapter_config = json.loads(config.read_text(encoding="utf-8"))
    if (
        adapter_config["base_model_name_or_path"] != args.model
        or adapter_config["peft_type"] != "LORA"
        or adapter_config["bias"] != "none"
    ):
        raise ValueError("Comparison requires a bias-free LoRA adapter for the requested base model")
    provenance = {
        "scene_sha256": hash_file(args.scenes),
        "adapter_sha256": {path.name: hash_file(path) for path in (config, weights)},
        "seeds": [
            {
                "scene": seed,
                "scout": model_seed,
                "dispatcher": model_seed + DISPATCH_SEED_OFFSET,
                "edit": model_seed + EDIT_SEED_OFFSET,
            }
            for seed, model_seed, _ in cases
        ],
    }
    policy = TransformerPolicy(
        args.model, args.revision, args.adapter, args.batch_size, args.device, args.temperature, args.max_new_tokens
    )
    provenance.update(policy.provenance())
    adapter_revision = adapter_config.get("revision")
    if adapter_revision not in (None, args.revision, provenance.get("model_commit")):
        raise ValueError("Adapter revision differs from the requested base revision")
    with policy.model.disable_adapter():
        base = score_cases(cases, args.protocols, "model", policy, args.grounding_shield)
    adapted = score_cases(cases, args.protocols, "model", policy, args.grounding_shield)
    write_scores(args.out / "base", base, {**vars(args), "adapter": None})
    write_scores(args.out / "adapter", adapted, vars(args))
    comparison = {
        "configuration": vars(args),
        "provenance": provenance,
        "aggregate": paired_results(base, adapted),
        "per_seed": paired_results(base, adapted, per_seed=True),
    }
    with (args.out / "comparison.json").open("w", encoding="utf-8") as out:
        json.dump(comparison, out, indent=2, default=str)
    print(f"Paired results saved to {args.out / 'comparison.json'}")  # noqa: T201


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", choices=("model", "expert", "silent"), default="model")
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision", help="Defaults to the pinned revision for the project's base model")
    parser.add_argument("--adapter")
    parser.add_argument(
        "--compare", action="store_true", help="Score base and local adapter on the same fresh missions"
    )
    parser.add_argument("--device", default="auto")
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--temperature", type=float, default=0.2)
    parser.add_argument("--max-new-tokens", type=int, default=24)
    parser.add_argument(
        "--grounding-shield", action="store_true",
        help="Veto scout reports unsupported by that scout's observed readings and dispatches unsupported by the inbox",
    )
    parser.add_argument("--protocols", nargs="+", choices=sim.PROTOCOLS, default=list(sim.PROTOCOLS))
    parser.add_argument("--split", choices=("heldout", "fresh"), help="Defaults to fresh in compare mode")
    parser.add_argument("--scenes", type=Path, help="Frozen JSONL, otherwise generate from settings")
    parser.add_argument("--n", type=int, default=64)
    parser.add_argument("--seeds", nargs="+", type=int, default=EVAL_SEEDS)
    parser.add_argument("--loss", nargs="+", type=float, default=[0.0, 0.25, 0.5, 0.75])
    parser.add_argument("--budget", nargs="+", type=int, default=[6, 12])
    parser.add_argument("--out", type=Path, default=Path("outputs/swarm_telepathy"))
    args = parser.parse_args()
    args.split = args.split or ("fresh" if args.compare else "heldout")
    if min(args.n, args.batch_size, args.max_new_tokens, *args.budget) < 1:
        parser.error("counts and budgets must be positive")
    if args.temperature < 0 or any(not 0 <= loss <= 1 for loss in args.loss):
        parser.error("temperature must be nonnegative and loss must be between 0 and 1")
    if args.adapter and args.policy != "model":
        parser.error("--adapter applies to model scoring")
    if args.compare and (
        args.policy != "model"
        or not args.adapter
        or not args.scenes
        or args.split != "fresh"
        or tuple(args.seeds) != EVAL_SEEDS
    ):
        parser.error(f"--compare requires model scoring, --adapter, --scenes, the fresh split and seeds {EVAL_SEEDS}")
    if args.compare and (
        len(set(args.protocols)) != len(args.protocols)
        or len(set(args.loss)) != len(args.loss)
        or len(set(args.budget)) != len(args.budget)
    ):
        parser.error("--compare requires distinct protocols, losses and budgets")
    args.revision = args.revision or (BASE_REVISION if args.model == BASE_MODEL else None)
    try:
        cases = list(scoring_cases(args))
    except ValueError as exc:
        parser.error(str(exc))
    if args.compare:
        compare(args, cases)
        return
    policy = (
        TransformerPolicy(
            args.model,
            args.revision,
            args.adapter,
            args.batch_size,
            args.device,
            args.temperature,
            args.max_new_tokens,
        )
        if args.policy == "model"
        else None
    )
    rows = score_cases(cases, args.protocols, args.policy, policy, args.grounding_shield)
    summary = write_scores(args.out, rows, vars(args))
    for row in summary["aggregate"]:
        rate = row["rescue_rate"]
        print(  # noqa: T201
            f"{row['protocol']:4} | loss {row['loss']:.0%} | {row['budget']:2}B per scout | "
            f"rescue {f'{rate:.1%}' if rate is not None else 'n/a'} | "
            f"{row['bytes_sent_per_scenario']:.2f}B sent per scenario"
        )


if __name__ == "__main__":
    main()
