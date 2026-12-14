"""Train and save one shared delivery adapter using Halo decision-token SFT."""

import json
import math
from argparse import Namespace

import torch
from datasets import Dataset
from peft import PeftModel
from transformers import AutoTokenizer, DataCollatorForTokenClassification
from trl import SFTConfig

from halo.distributed.parallelism_config import ParallelismConfig
from halo.model_loading.model_preparation import apply_family_patches, auto_load_model, resolve_build_config
from halo.trainers.sft import DistributedSFTTrainer

from .delivery_dagger_data import FIXED_LOOP_ARMS, round_seed, write_json
from .delivery_evaluation import ACTION_CLASSES
from .delivery_policy import action_menus, decision_label_row, prepare_menus
from .delivery_policy_eval import CheckpointPolicy, resolve_pinned_snapshot
from .delivery_route_policy import route_choices
from .delivery_route_training import route_label_row
from .delivery_warmstart import MAX_LENGTH
from .evaluate import BASE_MODEL, BASE_REVISION, hash_file


def _load_trainable(adapter):
    snapshot = resolve_pinned_snapshot(BASE_MODEL, BASE_REVISION)
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True)
    config = resolve_build_config(str(snapshot), revision=BASE_REVISION, trust_remote_code=False)
    backend = apply_family_patches(config, "sdpa")
    base = auto_load_model(
        str(snapshot), config=config, dtype=torch.bfloat16, attn_implementation=backend, local_files_only=True
    ).to("cuda")
    model = PeftModel.from_pretrained(base, adapter, is_trainable=True)
    return model, tokenizer


def build_chooser(adapter, batch_size, *, plan=False):
    policy = CheckpointPolicy(
        Namespace(
            model=BASE_MODEL,
            revision=BASE_REVISION,
            profile="sft",
            adapter=adapter,
            checkpoint=None,
            device="cuda",
            dtype="bfloat16",
        )
    )
    policy.model.set_adapter("shared")

    @torch.inference_mode()
    def choose(observations):
        if plan:
            return route_choices(policy.model, policy.tokenizer, observations, forward_batch_size=batch_size)
        laws = action_menus(policy.model, policy.tokenizer, observations, forward_batch_size=batch_size)
        return [law.actions[int(law.logps.argmax().item())] for law in laws]

    return choose


def train_checkpoint(args, directory, adapter, parent_hash, examples):
    output = directory / "checkpoint"
    if output.exists():
        raise FileExistsError(f"DAgger checkpoint already exists at {output}")
    fixed_loop = args.arm in FIXED_LOOP_ARMS
    if fixed_loop and json.loads((adapter / "adapter_config.json").read_bytes())["r"] != 32:
        raise ValueError("The fixed loop requires a rank-32 warm-start adapter")
    model, tokenizer = _load_trainable(adapter)
    tokenizer.padding_side = "right"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = tokenizer.eos_token
    baked = []
    for role, prompt, action in examples:
        if args.arm.startswith("P-s") and role == "carrier":
            menu = prepare_menus(tokenizer, [{"messages": prompt, "allowed_actions": [action]}])[0]
            baked.append(route_label_row(menu, MAX_LENGTH))
            continue
        menu = prepare_menus(tokenizer, [{"messages": prompt, "allowed_actions": ACTION_CLASSES[role]}])[0]
        row, _ = decision_label_row(menu, action, MAX_LENGTH)
        baked.append(row)
    dataset = Dataset.from_list(baked)
    config = SFTConfig(
        output_dir=str(directory / "trainer"),
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size or 32,
        gradient_accumulation_steps=args.gradient_accumulation_steps,
        learning_rate=args.learning_rate,
        bf16=True,
        seed=round_seed(args.arm, args.round),
        data_seed=round_seed(args.arm, args.round),
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataset_kwargs={"skip_prepare_dataset": True},
        max_length=MAX_LENGTH,
        packing=False,
        save_strategy="epoch",
        save_only_model=False,
        save_total_limit=1,
        eval_strategy="no",
        logging_steps=5,
        report_to="none",
        dataloader_drop_last=False,
    )
    write_json(directory / "train-config.json", config.to_dict())
    trainer = DistributedSFTTrainer(
        model=model,
        args=config,
        data_collator=DataCollatorForTokenClassification(tokenizer, pad_to_multiple_of=8),
        processing_class=tokenizer,
        train_dataset=dataset,
        parallelism_config=ParallelismConfig(),
    )
    trainer.train()
    if fixed_loop and trainer.state.global_step != args.epochs * math.ceil(len(examples) / 32):
        raise RuntimeError("The trained optimizer step count differs from the registered number of aggregate epochs")
    source = directory / "trainer" / f"checkpoint-{trainer.state.global_step}"
    required = (
        "adapter_model.safetensors",
        "adapter_config.json",
        "optimizer.pt",
        "scheduler.pt",
        "rng_state.pth",
        "trainer_state.json",
    )
    if any(not (source / name).is_file() for name in required):
        raise RuntimeError(f"Incomplete resumable Halo checkpoint {source}")
    files = {str(p.relative_to(source)): hash_file(p) for p in sorted(source.rglob("*")) if p.is_file()}
    if files["adapter_model.safetensors"] == parent_hash:
        raise RuntimeError("The adapter did not change during DAgger training")
    source.rename(output)
    write_json(
        directory / "checkpoint-receipt.json",
        {
            "arm": args.arm,
            "round": args.round,
            "parent_adapter_sha256": parent_hash,
            "adapter_sha256": files["adapter_model.safetensors"],
            "global_step": trainer.state.global_step,
            "epochs": trainer.state.epoch,
            "files": files,
            "exposures_sha256": hash_file(directory / "exposures.json"),
            "collection_sha256": hash_file(directory / "collection.json"),
        },
    )
