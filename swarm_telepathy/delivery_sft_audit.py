"""Audit Halo SFT supervision and full-vocabulary action losses against the deployed delivery policy."""

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import mean

import torch
import yaml
from datasets import load_from_disk
from transformers import AutoConfig, AutoTokenizer, GenerationConfig
from trl.trainer.sft_trainer import DataCollatorForLanguageModeling

from halo.data.collators.factory import select_data_collator
from halo.data.pipeline.text_rows import tokenize_training_row
from halo.data.turn_markers import resolve_eos_token_ids

from .delivery_evaluation import ACTION_CLASSES, prompt_sha256
from .delivery_policy import decision_label_row, prepare_menus
from .delivery_policy_eval import CheckpointPolicy
from .evaluate import BASE_MODEL, BASE_REVISION, hash_file
from .mission_data import read_jsonl, write_jsonl


def _digest(ids):
    return hashlib.sha256(json.dumps(ids, separators=(",", ":")).encode()).hexdigest()


def score_predictions(roster, predictions):
    """Report canonical-target confusion, accepted-set accuracy and exact-menu NLL by role."""
    by_id = {r["decision_id"]: r for r in predictions}
    if (
        len(by_id) != len(predictions)
        or len({r["decision_id"] for r in roster}) != len(roster)
        or set(by_id) != {r["decision_id"] for r in roster}
    ):
        raise ValueError("Reference roster and predictions require identical unique IDs")
    reports = {}
    for role, options in ACTION_CLASSES.items():
        matrix = {g: dict.fromkeys(options, 0) for g in options}
        correct = 0
        nll = []
        canonical_nll = []
        for r in (r for r in roster if r["role"] == role):
            p = by_id[r["decision_id"]]
            if (
                p["role"] != role
                or p["allowed_actions"] != r["allowed_actions"]
                or p["prompt_sha256"] != prompt_sha256(r["messages"])
            ):
                raise ValueError("Archived predictions differ from evaluated role, prompt or menu")
            gold = r["target_action"]
            accepted = r.get("accepted_actions", [gold])
            law = p["menu_probabilities"]
            if (
                set(law) != set(options)
                or any(x < 0 or not math.isfinite(x) for x in law.values())
                or not math.isclose(sum(law.values()), 1, abs_tol=1e-6)
            ):
                raise ValueError("Invalid archived action distribution")
            action = p["action"]
            matrix[gold][action] += 1
            correct += action in accepted
            nll.append(-math.log(sum(law[a] for a in accepted)))
            canonical_nll.append(-math.log(law[gold]))
        if nll:
            reports[role] = {
                "decisions": len(nll),
                "correct_in_accepted_set": correct,
                "accepted_accuracy": correct / len(nll),
                "gold_by_prediction": matrix,
                "accepted_menu_nll": mean(nll),
                "canonical_menu_nll": mean(canonical_nll),
            }
    return reports


def _requests(path):
    rows = read_jsonl(path)
    if rows and "decision_id" not in rows[0]:
        roles = {a: r for r, labels in ACTION_CLASSES.items() for a in labels}
        normalized = []
        for row in rows:
            messages = row["messages"]
            if messages[-1]["role"] != "assistant":
                raise ValueError("Expert chat rows require a final assistant action")
            action = messages[-1]["content"]
            role = roles[action]
            digest = prompt_sha256(messages[:-1])
            normalized.append(
                {
                    "messages": messages[:-1],
                    "role": role,
                    "allowed_actions": list(ACTION_CLASSES[role]),
                    "target_action": action,
                    "prompt_sha256": digest,
                    "decision_id": digest,
                }
            )
        return normalized
    return rows


def _baked_dataset(directory):
    receipt = [r for r in read_jsonl(directory / "decision-labels.jsonl") if r["split"] == "validation"]
    ds = load_from_disk(str(directory / "dataset"))["test"]
    corpus = {}
    for entry, row in zip(receipt, ds, strict=True):
        indices = [i for i, v in enumerate(row["labels"]) if v != -100]
        if (
            indices != entry["decision_positions"]
            or [row["labels"][i] for i in indices] != entry["decision_token_ids"]
        ):
            raise ValueError("Saved validation labels disagree with receipt")
        key = entry["prompt_sha256"]
        if key in corpus:
            raise ValueError("Duplicate prompt in baked validation split")
        corpus[key] = (entry, row)
    return corpus


def _prepare_row(row, tokenizer, eos, collator, cfg, baked=None):
    action = row["target_action"]
    field = cfg.get("conversation_field", "messages")
    messages = row["messages"]
    source = "raw_sft_chat"
    if baked is not None:
        menu = prepare_menus(tokenizer, [row])[0]
        expected, _ = decision_label_row(menu, action, cfg["max_length"])
        entry, data = baked.get(row["prompt_sha256"], (None, None))
        if entry and entry["action"] == action:
            if (
                row["role"] != entry["role"]
                or data["input_ids"] != expected["input_ids"]
                or data["labels"] != expected["labels"]
            ):
                raise ValueError("Reconstructed prefix/labels differ from baked validation row")
            encoded = data
            source = "verified_baked_validation"
        else:
            encoded = expected
            source = "development_panel_reconstructed"
    else:
        encoded = tokenize_training_row(
            {field: [*messages, {"role": "assistant", "content": action}]},
            tokenizer,
            eos,
            conversation_field=field,
            **{
                k: cfg[k]
                for k in (
                    "system_prompt",
                    "model_supports_system_role",
                    "interleaved_thinking",
                    "tools_field",
                    "reasoning_effort_field",
                )
                if k in cfg
            },
        )
    ids = list(encoded["input_ids"])
    if len(ids) > cfg["max_length"]:
        raise ValueError(f"{row['decision_id']} exceeds SFT max_length")
    if row["prompt_sha256"] != prompt_sha256(messages):
        raise ValueError("Reference prompt hash mismatch")
    labels = collator([encoded])["labels"][0].tolist()
    if baked is not None and labels != encoded["labels"]:
        raise ValueError("Live collator overwrote precomputed decision-only labels")
    prefix = tokenizer.apply_chat_template(messages, tokenize=True, add_generation_prompt=True, return_dict=False)
    tokens = tokenizer.encode(action, add_special_tokens=False)
    pos = len(prefix)
    supervised = [i for i, y in enumerate(labels) if y != -100]
    if not supervised or not tokens or supervised[0] == 0:
        raise ValueError("No predictable assistant targets")
    gold_positions = list(range(pos, pos + len(tokens)))
    aligned = ids[:pos] == prefix and ids[pos : pos + len(tokens)] == tokens
    evidence = {
        "decision_id": row["decision_id"],
        "role": row["role"],
        "target": action,
        "prompt_sha256": row["prompt_sha256"],
        "rendered_prompt_sha256": _digest(prefix),
        "training_input_ids_sha256": _digest(ids),
        "input_tokens": len(ids),
        "prefix_length": pos,
        "label_source": source,
        "decision_position": pos,
        "expected_action_ids": tokens,
        "assistant_boundary_window_ids": ids[max(0, pos - 4) : pos + len(tokens) + 3],
        "supervised_positions": supervised,
        "supervised_ids": [labels[i] for i in supervised],
        "prefix_and_action_match": aligned,
        "first_label_is_first_action": aligned and supervised[0] == pos and labels[pos] == tokens[0],
        "entire_action_supervised": aligned and all(labels[i] == ids[i] for i in gold_positions),
        "eos_supervised": aligned and pos + len(tokens) < len(labels) and labels[pos + len(tokens)] in eos,
    }
    return ids, labels, evidence


def _losses(model, tokenizer, prepared):
    length = max(len(ids) for ids, _, _ in prepared)
    first = min(length - len(ids) + min(ev["supervised_positions"]) - 1 for ids, _, ev in prepared)
    device = next(model.parameters()).device
    inputs = torch.full(
        (len(prepared), length),
        tokenizer.pad_token_id if tokenizer.pad_token_id is not None else tokenizer.eos_token_id,
        dtype=torch.long,
        device=device,
    )
    mask = torch.zeros_like(inputs)
    for i, (ids, _, _) in enumerate(prepared):
        inputs[i, -len(ids) :] = torch.tensor(ids, device=device)
        mask[i, -len(ids) :] = 1
    logits = model(
        input_ids=inputs,
        attention_mask=mask,
        position_ids=(mask.cumsum(-1) - 1).clamp(min=0),
        use_cache=False,
        logits_to_keep=length - first,
    ).logits
    for i, (ids, labels, ev) in enumerate(prepared):
        pos = ev["supervised_positions"]
        logit_pos = torch.tensor([length - len(ids) + j - 1 - first for j in pos], device=device)
        targets = torch.tensor([labels[j] for j in pos], device=device)
        losses = torch.nn.functional.cross_entropy(logits[i, logit_pos].float(), targets, reduction="none").tolist()
        ev["supervised_full_vocab_nll"] = losses
        if ev["prefix_and_action_match"] and ev["decision_position"] in pos:
            decision = pos.index(ev["decision_position"])
            ev["decision_full_vocab_nll"] = losses[decision]
            ev["decision_full_vocab_argmax"] = int(logits[i, logit_pos[decision]].argmax())
        if ev["entire_action_supervised"]:
            index = dict(zip(pos, losses, strict=True))
            ev["action_full_vocab_nll"] = [
                index[j]
                for j in range(ev["decision_position"], ev["decision_position"] + len(ev["expected_action_ids"]))
            ]


def _audit(args):
    cfg = yaml.safe_load(args.recipe.read_bytes())
    if not cfg.get("train_on_completions_only") or cfg.get("packing") or cfg.get("padding_free"):
        raise ValueError("This audit requires the padded, completion-only SFT recipe")
    model = None
    if args.command == "checkpoint":
        policy = CheckpointPolicy(args)
        model, tokenizer = policy.model, policy.tokenizer
        mc, gc = model.config, model.generation_config
    else:
        tokenizer = AutoTokenizer.from_pretrained(args.tokenizer, local_files_only=True)
        mc = AutoConfig.from_pretrained(args.tokenizer, local_files_only=True)
        gc = GenerationConfig.from_pretrained(args.tokenizer, local_files_only=True)
    collator = select_data_collator(
        tokenizer,
        train_on_completions_only=args.decision_dataset is None,
        assistant_message_template=cfg["assistant_message_template"],
        train_on_last_assistant_only=cfg.get("train_on_last_assistant_only", False),
        model_config=mc,
        generation_config=gc,
        per_device_train_batch_size=cfg.get("per_device_train_batch_size", 1),
    )
    if collator is None:
        collator = DataCollatorForLanguageModeling(pad_token_id=tokenizer.pad_token_id)
    baked = _baked_dataset(args.decision_dataset) if args.decision_dataset else None
    eos = resolve_eos_token_ids(tokenizer, mc, gc)
    rows = _requests(args.requests)
    if not rows or args.batch_size < 1:
        raise ValueError("Nonempty roster and positive batch size required")
    evidence = []
    predictions = []
    for start in range(0, len(rows), args.batch_size):
        batch = rows[start : start + args.batch_size]
        prepared = [_prepare_row(r, tokenizer, eos, collator, cfg, baked) for r in batch]
        if model is not None:
            with torch.inference_mode():
                _losses(model, tokenizer, prepared)
            predictions.extend(policy.predict(batch, args.batch_size))
        evidence.extend(ev for _, _, ev in prepared)
    archived = read_jsonl(args.predictions) if args.predictions else predictions
    if archived:
        by_id = {r["decision_id"]: r for r in archived}
        for e in evidence:
            if by_id[e["decision_id"]]["rendered_prompt_sha256"] != e["rendered_prompt_sha256"]:
                raise ValueError("Actual SFT comparison prefix does not match archived deployed prompt")
    metrics = score_predictions(rows, predictions or archived) if predictions or archived else {}
    for role in ACTION_CLASSES:
        subset = [e for e in evidence if e["role"] == role]
        if not subset:
            continue
        entry = metrics.setdefault(role, {"decisions": len(subset)})
        for key in (
            "prefix_and_action_match",
            "first_label_is_first_action",
            "entire_action_supervised",
            "eos_supervised",
        ):
            entry[key] = sum(r[key] for r in subset)
        loss = [r["decision_full_vocab_nll"] for r in subset if "decision_full_vocab_nll" in r]
        if loss:
            entry["mean_decision_full_vocab_nll"] = mean(loss)
            entry["decision_loss_rows"] = len(loss)
            by_target = {
                a: [
                    r["decision_full_vocab_nll"] for r in subset if r["target"] == a and "decision_full_vocab_nll" in r
                ]
                for a in ACTION_CLASSES[role]
            }
            entry["mean_decision_full_vocab_nll_by_target"] = {a: mean(v) for a, v in by_target.items() if v}
            entry["macro_decision_full_vocab_nll"] = mean(entry["mean_decision_full_vocab_nll_by_target"].values())
            entry["mean_supervised_full_vocab_nll"] = mean(v for r in subset for v in r["supervised_full_vocab_nll"])
    args.output.mkdir(parents=True, exist_ok=False)
    write_jsonl(args.output / "token-audit.jsonl", evidence)
    if predictions:
        write_jsonl(args.output / "predictions.jsonl", predictions)
    report = {
        "roster_sha256": hash_file(args.requests),
        "recipe_sha256": hash_file(args.recipe),
        "collator": type(collator).__name__,
        "roles": metrics,
        "policy": policy.identity if model is not None else None,
    }
    (args.output / "summary.json").write_text(json.dumps(report, indent=2) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("checkpoint", "alignment", "archive"))
    parser.add_argument("--requests", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--recipe", type=Path)
    parser.add_argument("--predictions", type=Path)
    parser.add_argument("--tokenizer", type=Path)
    parser.add_argument(
        "--decision-dataset", type=Path, help="Prepared corpus root with dataset/ and decision-labels.jsonl"
    )
    parser.add_argument("--profile", choices=("frozen", "sft"), default="frozen")
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--dtype", choices=("float32", "bfloat16"), default="bfloat16")
    parser.add_argument("--device", default="cuda")
    parser.set_defaults(checkpoint=None)
    args = parser.parse_args()
    if args.command == "archive":
        if not args.predictions:
            parser.error("archive requires --predictions")
        summary = score_predictions(read_jsonl(args.requests), read_jsonl(args.predictions))
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x") as f:
            json.dump(summary, f, indent=2)
        return
    if not args.recipe or (args.command == "alignment" and not args.tokenizer):
        parser.error("supply --recipe and, for alignment, --tokenizer")
    _audit(args)


if __name__ == "__main__":
    main()
