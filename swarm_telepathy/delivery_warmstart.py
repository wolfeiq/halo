"""Prepare the disjoint expert splits, run Halo SFT, and export a full warm-start model."""

import argparse
import hashlib
import json
import random
import re
import subprocess
import sys
from collections import Counter, defaultdict
from dataclasses import asdict
from pathlib import Path

import yaml
from datasets import Dataset, DatasetDict, load_dataset
from transformers import AutoConfig, AutoTokenizer, GenerationConfig

from halo.data.chat_render import resolve_final_turn_closers
from halo.data.preprocessed.metadata import PreprocessedDatasetMetadata, PreprocessingConfig
from halo.data.preprocessed.shard_index import write_stamped_sidecar
from halo.data.sources.paths import METADATA_FILE
from halo.data.turn_markers import resolve_eos_token_ids

from .delivery_evaluation import ACTION_CLASSES, prompt_sha256
from .delivery_policy import decision_label_row, prepare_menus

MODEL = "Qwen/Qwen3-4B-Instruct-2507"
REVISION = "cdbee75f17c01a7cc42f958dc650907174af0554"
MAX_LENGTH = 2048
BALANCE_SEED = 1559
ASSISTANT_TEMPLATE = "<|im_start|>assistant\n"


def _action_rows(dataset):
    seen = set()
    roles = {action: role for role, actions in ACTION_CLASSES.items() for action in actions}
    for split, rows in dataset.items():
        local = set()
        for index, row in enumerate(rows):
            messages = row["messages"]
            if not messages or messages[-1]["role"] != "assistant":
                raise ValueError(f"{split} row {index} lacks an expert action")
            action = messages[-1]["content"]
            role = roles.get(action)
            if role is None:
                raise ValueError(f"{split} row {index} has an unknown expert action {action!r}")
            prompt = messages[:-1]
            key = prompt_sha256(prompt)
            instruction = prompt[0]["content"] if prompt[0]["role"] == "system" else ""
            if not all(re.search(rf"\b{re.escape(value)}\b", instruction) for value in ACTION_CLASSES[role]):
                raise ValueError(f"{split} row {index} system instructions do not expose the {role} menu")
            if key in seen or key in local:
                raise ValueError(f"{split} row {index} repeats an exact expert prompt")
            local.add(key)
            yield split, role, action, prompt, key
        if not local:
            raise ValueError(f"{split} lacks expert examples")
        seen.update(local)


def _balanced_indices(buckets, seed):
    if not buckets or any(not bucket for bucket in buckets.values()):
        raise ValueError("Every role/action class needs a nonempty training bucket")
    target = max(map(len, buckets.values()))
    rng = random.Random(seed)
    selected = []
    for _, indices in sorted(buckets.items()):
        complete, remaining = divmod(target, len(indices))
        selected.extend(indices * complete)
        selected.extend(rng.sample(indices, remaining))
    rng.shuffle(selected)
    return selected


def _prepare_decision_dataset(dataset, tokenizer):
    encoded = {"train": [], "validation": []}
    audit = {"train": [], "validation": []}
    buckets = {(role, action): [] for role, actions in ACTION_CLASSES.items() for action in actions}
    for split, role, action, messages, key in _action_rows(dataset):
        menu = prepare_menus(tokenizer, [{"messages": messages, "allowed_actions": ACTION_CLASSES[role]}])[0]
        row, positions = decision_label_row(menu, action, MAX_LENGTH)
        if split == "train":
            buckets[role, action].append(len(encoded[split]))
        encoded[split].append(row)
        audit[split].append(
            {
                "role": role,
                "action": action,
                "prompt_sha256": key,
                "decision_positions": positions,
                "decision_token_ids": [row["labels"][position] for position in positions],
            }
        )
    indices = _balanced_indices(buckets, BALANCE_SEED)
    occurrences = Counter(indices)
    for split, rows in audit.items():
        for index, row in enumerate(rows):
            row["rows_per_epoch"] = occurrences[index] if split == "train" else 1
    return DatasetDict(
        {
            "train": Dataset.from_list(encoded["train"]).select(indices).flatten_indices(),
            "test": Dataset.from_list(encoded["validation"]),
        }
    ), audit


def _write_decision_dataset(output, dataset, tokenizer, tokenizer_source, model_revision):
    preprocess = PreprocessingConfig(
        model_name_or_path=tokenizer_source,
        max_length=MAX_LENGTH,
        conversation_field="messages",
        train_on_completions_only=True,
        assistant_message_template=ASSISTANT_TEMPLATE,
    )
    model_config = AutoConfig.from_pretrained(tokenizer_source, revision=model_revision, trust_remote_code=False)
    generation_config = GenerationConfig.from_pretrained(tokenizer_source, revision=model_revision)
    eos = resolve_eos_token_ids(tokenizer, model_config, generation_config)
    metadata = PreprocessedDatasetMetadata(
        model_name=MODEL,
        tokenizer_vocab_size=len(tokenizer),
        rendered_chat_template=tokenizer.chat_template,
        eos_token_ids=sorted(eos),
        final_turn_closer_ids=resolve_final_turn_closers(tokenizer, eos),
        max_length=MAX_LENGTH,
        train_on_completions_only=True,
        total_train_examples=len(dataset["train"]),
        total_test_examples=len(dataset["test"]),
        config=asdict(preprocess),
    )
    dataset.save_to_disk(str(output))
    write_stamped_sidecar(str(output / METADATA_FILE), metadata)


def _write_decision_receipt(output, audit, paths):
    exposure = {}
    with (output / "decision-labels.jsonl").open("w", encoding="utf-8") as stream:
        for split, rows in audit.items():
            classes = defaultdict(lambda: {"unique_examples": 0, "rows_per_epoch": 0, "decision_tokens_per_epoch": 0})
            for row in rows:
                count = classes[f"{row['role']}/{row['action']}"]
                count["unique_examples"] += 1
                count["rows_per_epoch"] += row["rows_per_epoch"]
                count["decision_tokens_per_epoch"] += len(row["decision_token_ids"]) * row["rows_per_epoch"]
                print(json.dumps({"split": split, **row}), file=stream)
            exposure[split] = {
                "sha256": hashlib.sha256(paths[split].read_bytes()).hexdigest(),
                "rows": len(rows),
                "unique_examples": len(rows),
                "rows_per_epoch": sum(row["rows_per_epoch"] for row in rows),
                "classes": dict(sorted(classes.items())),
            }
    (output / "source-splits.json").write_text(json.dumps(exposure, indent=2) + "\n", encoding="utf-8")


def prepare(data, output, epochs, tokenizer_path=None, *, batch_size=4, gradient_accumulation_steps=4):
    paths = {split: data / f"sft_{name}.jsonl" for split, name in (("train", "train"), ("validation", "development"))}
    dataset = load_dataset("json", data_files={k: str(v) for k, v in paths.items()})
    tokenizer_source = str(tokenizer_path) if tokenizer_path is not None else MODEL
    model_revision = None if tokenizer_path is not None else REVISION
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_source, revision=model_revision, trust_remote_code=False)
    baked, audit = _prepare_decision_dataset(dataset, tokenizer)
    output.mkdir(parents=True, exist_ok=False)
    _write_decision_dataset(output / "dataset", baked, tokenizer, tokenizer_source, model_revision)
    _write_decision_receipt(output, audit, paths)
    config = {
        "model_name_or_path": MODEL,
        "model_revision": REVISION,
        "dataset": str(output / "dataset"),
        "conversation_field": "messages",
        "assistant_message_template": ASSISTANT_TEMPLATE,
        "train_on_completions_only": True,
        "use_peft": True,
        "lora_r": 32,
        "lora_alpha": 64,
        "lora_target_modules": ["q_proj", "k_proj", "v_proj", "o_proj"],
        "bf16": True,
        "dtype": "bfloat16",
        "attn_implementation": "sdpa",
        "max_length": MAX_LENGTH,
        "packing": False,
        "per_device_train_batch_size": batch_size,
        "gradient_accumulation_steps": gradient_accumulation_steps,
        "dataloader_drop_last": False,
        "gradient_checkpointing": True,
        "gradient_checkpointing_kwargs": {"use_reentrant": False},
        "learning_rate": 0.0001,
        "num_train_epochs": epochs,
        "eval_strategy": "no",
        "save_strategy": "epoch",
        "save_total_limit": epochs,
        "logging_steps": 1,
        "report_to": "none",
        "seed": 1559,
        "data_seed": 1559,
        "output_dir": str(output / "adapter"),
    }
    config_path = output / "sft.yaml"
    config_path.write_text(yaml.safe_dump(config, sort_keys=False))
    return config_path


def select_radio_checkpoint(output, cases, epochs):
    """Score each complete epoch, ranking the weaker radio first and preferring earlier ties."""
    checkpoints = sorted((output / "adapter").glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[-1]))
    ranked = []
    for checkpoint in checkpoints:
        state = json.loads((checkpoint / "trainer_state.json").read_bytes())
        if not (checkpoint / "adapter_model.safetensors").is_file():
            raise ValueError(f"{checkpoint} lacks adapter weights")
        epoch = round(state["epoch"])
        if abs(state["epoch"] - epoch) > 1e-5 or epoch != len(ranked) + 1:
            raise ValueError(f"Unexpected checkpoint epoch {state['epoch']}")
        receipt = output / f"radio-epoch-{epoch}.json"
        completed = subprocess.run(
            [
                sys.executable,
                "-m",
                "swarm_telepathy.delivery_stages",
                "gate",
                "--phase",
                "carrier",
                "--cases",
                str(cases),
                "--sft-adapter",
                str(checkpoint),
                "--output",
                str(receipt),
            ],
            check=False,
        )
        if completed.returncode not in (0, 1) or not receipt.is_file():
            raise RuntimeError(f"Could not score radio checkpoint {checkpoint}")
        measured = json.loads(receipt.read_bytes())
        if bool(measured["passed"]) != (completed.returncode == 0):
            raise ValueError(f"Radio gate exit status disagrees with {receipt}")
        scores = [measured["role_scores"][role]["balanced_accuracy"] for role in ("scout", "explorer")]
        ranked.append((min(scores), sum(scores), -epoch, checkpoint))
    if len(ranked) != epochs:
        raise ValueError(f"Expected {epochs} scored epoch checkpoints, got {len(ranked)}")
    return max(ranked)[-1]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument(
        "--tokenizer", type=Path, help="Local tokenizer and model config snapshot at the pinned revision"
    )
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--gradient-accumulation-steps", type=int, default=4)
    parser.add_argument("--prepare-only", action="store_true")
    args = parser.parse_args()
    if min(args.epochs, args.batch_size, args.gradient_accumulation_steps) < 1:
        parser.error("Epochs, batch size, and accumulation steps must be positive")
    output = args.output.resolve()
    config = prepare(
        args.data.resolve(),
        output,
        args.epochs,
        args.tokenizer,
        batch_size=args.batch_size,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
    )
    if args.prepare_only:
        return
    subprocess.run([sys.executable, "-m", "scripts.training.sft", str(config)], check=True)
    adapter = select_radio_checkpoint(output, args.data.resolve() / "development_cases.jsonl", args.epochs)
    (output / "adapter-path.txt").write_text(str(adapter) + "\n")
    subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.after_training.merge_peft_adapters",
            "--adapter_dir",
            str(adapter),
            "--output_dir",
            str(output / "merged"),
            "--base_revision",
            REVISION,
            "--streaming",
        ],
        check=True,
    )


if __name__ == "__main__":
    main()
