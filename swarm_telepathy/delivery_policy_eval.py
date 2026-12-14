"""Run delivery checkpoint inference and compare matched complete action distributions."""

import argparse
import hashlib
import json
import math
import os
import sys
import tempfile
import time
from collections import defaultdict
from pathlib import Path
from statistics import mean

from .delivery_evaluation import ACTION_CLASSES, prompt_sha256
from .evaluate import BASE_MODEL, BASE_REVISION, hash_file
from .mission_data import read_jsonl


def _publish(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(mode="w", encoding="utf-8", dir=path.parent, delete=False) as out:
        temporary = Path(out.name)
        try:
            for row in rows:
                out.write(json.dumps(row, ensure_ascii=False, allow_nan=False, sort_keys=True) + "\n")
            out.flush()
            os.fsync(out.fileno())
        except BaseException:
            temporary.unlink(missing_ok=True)
            raise
    os.replace(temporary, path)


def _index(rows):
    indexed = {}
    for row in rows:
        key = row["decision_id"]
        if not isinstance(key, str) or not key or key in indexed:
            raise ValueError(f"Missing or duplicate decision ID {key!r}")
        indexed[key] = row
    if not indexed:
        raise ValueError("Empty decision set")
    return indexed


def _law(row, menu):
    values = row["menu_probabilities"]
    if set(values) != set(menu) or any(not math.isfinite(p) or not 0 <= p <= 1 for p in values.values()):
        raise ValueError("A finite probability for every action in the role menu is required")
    total = sum(values.values())
    if not math.isclose(total, 1, abs_tol=1e-6):
        raise ValueError("Action probabilities do not sum to one")
    if row["action"] not in values or values[row["action"]] < max(values.values()):
        raise ValueError("A greedy profile disagrees with its recorded action")
    return {action: values[action] / total for action in menu}


def _kl(p, q):
    if any(v > 0 and q[a] == 0 for a, v in p.items()):
        return "Infinity"
    return max(0.0, math.fsum(v * (math.log(v) - math.log(q[a])) for a, v in p.items() if v))


def compare_profiles(roster, frozen, trained):
    """Compare two complete distributions on every identical input, representing infinite KL explicitly."""
    requests, base, candidate = map(_index, (roster, frozen, trained))
    if requests.keys() != base.keys() or requests.keys() != candidate.keys():
        raise ValueError("Frozen, trained, and reference decision IDs must match exactly")
    for profile in (base, candidate):
        if len({r.get("policy_sha256") for r in profile.values()}) != 1:
            raise ValueError("A comparison profile mixes different checkpoints")
    results = []
    for key, req in requests.items():
        old, new = base[key], candidate[key]
        digest = prompt_sha256(req.get("messages", req.get("prompt")))
        role = req["role"]
        menu = req["allowed_actions"]
        if len(menu) != len(ACTION_CLASSES[role]) or set(menu) != set(ACTION_CLASSES[role]):
            raise ValueError(f"Incomplete action menu for {key}")
        for row in (old, new):
            if row["prompt_sha256"] != digest or row["role"] != role or row["allowed_actions"] != menu:
                raise ValueError(f"Policy input differs from roster for {key}")
        if old["rendered_prompt_sha256"] != new["rendered_prompt_sha256"]:
            raise ValueError(f"Policy forward passes used different rendered inputs for {key}")
        if old["menu_first_token_ids"] != new["menu_first_token_ids"]:
            raise ValueError(f"Policy token identities differ for {key}")
        ids = old["menu_first_token_ids"]
        if set(ids) != set(menu) or any(type(token) is not int or token < 0 for token in ids.values()):
            raise ValueError("Every action needs a valid tokenizer ID")
        p, q = _law(old, menu), _law(new, menu)
        shifts = {a: q[a] - p[a] for a in menu}
        item = {
            "decision_id": key,
            "role": role,
            "geometry_id": req.get("geometry_id", req.get("layout_id")),
            "prompt_sha256": digest,
            "rendered_prompt_sha256": old["rendered_prompt_sha256"],
            "allowed_actions": menu,
            "geometry_sha256": req.get("geometry_sha256"),
            "frozen_policy_sha256": old.get("policy_sha256"),
            "trained_policy_sha256": new.get("policy_sha256"),
            "frozen_action": old["action"],
            "trained_action": new["action"],
            "frozen_probabilities": p,
            "trained_probabilities": q,
            "action_changed": old["action"] != new["action"],
            "kl_trained_to_frozen_nats": _kl(q, p),
            "kl_frozen_to_trained_nats": _kl(p, q),
            "total_variation": 0.5 * sum(abs(x) for x in shifts.values()),
            "action_probability_shifts": shifts,
            "first_token_probability_shifts": {
                str(token): {
                    "actions": [a for a in menu if ids[a] == token],
                    "delta": sum(shifts[a] for a in menu if ids[a] == token),
                }
                for token in sorted(set(ids.values()))
            },
        }
        accepted = req.get(
            "accepted_actions", req.get("target_actions", [req["target_action"]] if "target_action" in req else [])
        )
        if accepted:
            if not set(accepted) <= set(menu) or len(set(accepted)) != len(accepted):
                raise ValueError(f"Invalid target actions for {key}")
            item.update(
                accepted_actions=accepted,
                frozen_correct=old["action"] in accepted,
                trained_correct=new["action"] in accepted,
                winning_probability_delta=sum(shifts[a] for a in accepted),
            )
        results.append(item)
    return results


def summarize(rows):
    """Report arithmetic mean KL and probability shifts by role without pooling different tasks."""
    by_role = defaultdict(list)
    for row in rows:
        by_role[row["role"]].append(row)
    report = {}
    for role, subset in by_role.items():
        metrics = {}
        for key in ("kl_trained_to_frozen_nats", "kl_frozen_to_trained_nats", "total_variation"):
            values = [r[key] for r in subset]
            metrics[key] = "Infinity" if "Infinity" in values else mean(values)
        report[role] = {
            "decisions": len(subset),
            "argmax_changes": sum(r["action_changed"] for r in subset),
            **metrics,
        }
        if all("winning_probability_delta" in r for r in subset):
            report[role]["mean_winning_probability_delta"] = mean(r["winning_probability_delta"] for r in subset)
    return report


def _comparison(args):
    groups = compare_profiles(read_jsonl(args.roster), read_jsonl(args.frozen), read_jsonl(args.trained))
    _publish(args.output, groups)
    return summarize(groups)


def _digest(value):
    return hashlib.sha256(
        json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False).encode()
    ).hexdigest()


def _checkpoint_adapters(directory, model_id, revision):
    manifest = json.loads((directory / "manifest.json").read_bytes())
    if (manifest["model_name_or_path"], manifest["model_revision"]) != (model_id, revision):
        raise ValueError("Checkpoint base identifier or revision differs from the requested parent")
    if set(manifest["adapters"]) != set(ACTION_CLASSES):
        raise ValueError("Checkpoint must bind all three role adapters")
    paths = {}
    for role, record in manifest["adapters"].items():
        folder = (directory / record["path"]).resolve()
        if not folder.is_relative_to(directory.resolve()):
            raise ValueError("Adapter path escapes its checkpoint")
        if (
            hash_file(folder / "adapter_model.safetensors") != record["sha256"]
            or hash_file(folder / "adapter_config.json") != record["config_sha256"]
        ):
            raise ValueError(f"{role} adapter differs from its manifest")
        paths[role] = folder
    return paths


def resolve_pinned_snapshot(model, revision):
    """Resolve the locally cached weights, tokenizer and config for one exact Hub revision."""
    from huggingface_hub import snapshot_download  # noqa: PLC0415

    source = Path(
        snapshot_download(
            model,
            revision=revision,
            local_files_only=True,
            allow_patterns=["*.safetensors", "*.json", "*.txt", "*.jinja"],
        )
    )
    if source.name != revision:
        raise ValueError("Cached snapshot did not resolve to the requested commit")
    return source


class CheckpointPolicy:
    """Load a frozen, SFT or role-specific online policy in the local Halo runtime."""

    def __init__(self, args):
        # The archive-only comparison also runs in simulator images without model packages.
        import torch  # noqa: PLC0415
        from transformers import AutoTokenizer  # noqa: PLC0415

        from halo.model_loading.model_preparation import auto_load_model  # noqa: PLC0415

        source = Path(args.model)
        if not source.is_dir():
            source = resolve_pinned_snapshot(args.model, args.revision)
        files = sorted(source.glob("*.safetensors"))
        if not files:
            raise ValueError("Base checkpoint must contain safetensors weights")
        metadata = {
            "model": args.model,
            "revision": args.revision,
            "base_files": {f.name: hash_file(f) for f in files},
            "profile": args.profile,
            "base_config_sha256": hash_file(source / "config.json"),
        }
        self.tokenizer = AutoTokenizer.from_pretrained(source, local_files_only=True, trust_remote_code=False)
        self.model = auto_load_model(
            str(source), dtype=getattr(torch, args.dtype), local_files_only=True, trust_remote_code=False
        ).to(args.device)
        self.role_adapters = {}
        if args.profile == "trained":
            if args.checkpoint is None or args.adapter is not None:
                raise ValueError("trained requires --checkpoint with a role manifest")
            paths = _checkpoint_adapters(args.checkpoint, args.model, args.revision)
            metadata["checkpoint_sha256"] = hash_file(args.checkpoint / "manifest.json")
        elif args.profile == "sft":
            if args.adapter is None or args.checkpoint is not None:
                raise ValueError("sft requires --adapter pointing to its PEFT directory")
            paths = {"shared": args.adapter}
        else:
            if args.adapter is not None or args.checkpoint is not None:
                raise ValueError("frozen accepts only original base weights")
            paths = {}
        if paths:
            from peft import PeftModel  # noqa: PLC0415

            fingerprints = {}
            for i, (name, folder) in enumerate(paths.items()):
                fingerprints[name] = {
                    f: hash_file(folder / f) for f in ("adapter_config.json", "adapter_model.safetensors")
                }
                if i == 0:
                    self.model = PeftModel.from_pretrained(
                        self.model, str(folder), adapter_name=name, is_trainable=False
                    )
                else:
                    self.model.load_adapter(str(folder), adapter_name=name, is_trainable=False)
            metadata["adapters"] = fingerprints
            self.role_adapters = {role: role if role in paths else "shared" for role in ACTION_CLASSES}
        metadata["chat_template_sha256"] = hashlib.sha256(self.tokenizer.get_chat_template().encode()).hexdigest()
        self.policy_sha256 = _digest(metadata)
        self.identity = metadata
        self.model.eval()

    def predict(self, requests, batch_size, *, legal_mask=False):
        import torch  # noqa: PLC0415

        from .delivery_policy import action_menus, controller_logps  # noqa: PLC0415

        indexed = _index(requests)
        outputs = {}
        by_role = defaultdict(list)
        for row in indexed.values():
            role = row["role"]
            labels = row["allowed_actions"]
            if len(labels) != len(ACTION_CLASSES[role]) or set(labels) != set(ACTION_CLASSES[role]):
                raise ValueError(f"Incomplete action menu for {row['decision_id']}")
            messages = row.get("messages", row.get("prompt"))
            raw_hash = prompt_sha256(messages)
            if row.get("prompt_sha256", raw_hash) != raw_hash:
                raise ValueError(f"Stale native prompt hash for {row['decision_id']}")
            by_role[role].append((row, {"messages": messages, "allowed_actions": labels}, raw_hash))
        with torch.inference_mode():
            for role, entries in by_role.items():
                if self.role_adapters:
                    self.model.set_adapter(self.role_adapters[role])
                for offset in range(0, len(entries), batch_size):
                    chunk = entries[offset : offset + batch_size]
                    distributions = action_menus(
                        self.model, self.tokenizer, [x[1] for x in chunk], forward_batch_size=batch_size
                    )
                    for (row, obs, raw_hash), law in zip(chunk, distributions, strict=True):
                        logps, fallback = controller_logps(law, row, legal_mask=legal_mask)
                        index = int(logps.argmax().item())
                        label = law.actions[index]
                        enc = self.tokenizer.apply_chat_template(
                            obs["messages"], tokenize=True, add_generation_prompt=True, return_dict=False
                        )
                        out = {
                            k: row[k]
                            for k in (
                                "geometry_id",
                                "geometry_sha256",
                                "layout_id",
                                "role",
                                "episode_id",
                                "case_id",
                                "decision_id",
                                "step",
                            )
                            if k in row
                        }
                        out.update(
                            profile=self.identity["profile"],
                            interface="visible_legal_moves"
                            if legal_mask and role == "carrier"
                            else "complete_action_menu",
                            all_illegal_fallback=fallback,
                            action=label,
                            parsed_action=label,
                            raw_completion=label,
                            parser_status="accepted_bare",
                            prompt_sha256=raw_hash,
                            rendered_prompt_sha256=_digest(enc),
                            allowed_actions=list(law.actions),
                            policy_sha256=self.policy_sha256,
                            menu_probabilities=dict(zip(law.actions, logps.double().exp().tolist(), strict=True)),
                            menu_first_token_ids={
                                a: tokens[0] for a, tokens in zip(law.actions, law.tokens, strict=True)
                            },
                            generated_token_ids_including_eos=list(law.tokens[index]),
                            token_log_probabilities=(
                                [logps[index].item(), 0.0]
                                if legal_mask and role == "carrier"
                                else law.token_logps[index].tolist()
                            ),
                            emitted_eos=True,
                            action_log_probability=logps[index].item(),
                            do_sample=False,
                            temperature=1.0,
                        )
                        outputs[row["decision_id"]] = out
        return [outputs[key] for key in indexed]


def _predict_file(policy, source, output, batch_size):
    original = source.read_bytes()
    requests = [json.loads(line) for line in original.splitlines() if line.strip()]
    replies = policy.predict(requests, batch_size)
    if original != source.read_bytes():
        raise ValueError(f"Native requests changed during inference: {source}")
    _publish(output, replies)


def serve(policy, spool, batch_size, idle_timeout):
    """Serve atomic native request files until the simulator publishes its terminal marker."""
    if not spool.is_dir() or not math.isfinite(idle_timeout) or idle_timeout <= 0:
        raise ValueError("A native spool directory and positive idle timeout are required")
    identity_file = spool / "serving-policy.json"
    if identity_file.exists() and read_jsonl(identity_file) != [policy.identity]:
        raise ValueError(f"Native spool already bound to another policy: {spool}")
    _publish(identity_file, [policy.identity])
    verified = {}
    deadline = time.monotonic() + idle_timeout
    while True:
        for source in sorted(spool.glob("requests-*.jsonl")):
            checksum = hash_file(source)
            if source in verified:
                if verified[source] != checksum:
                    raise ValueError(f"Native producer changed a previously served wave: {source}")
                continue
            reply = source.with_name(source.name.replace("requests-", "replies-", 1))
            if reply.exists():
                actions = _index(read_jsonl(reply))
                requests = _index(read_jsonl(source))
                if actions.keys() != requests.keys() or any(
                    actions[key].get("policy_sha256") != policy.policy_sha256
                    or actions[key]["prompt_sha256"] != prompt_sha256(row["messages"])
                    or actions[key]["allowed_actions"] != row["allowed_actions"]
                    or actions[key]["role"] != row["role"]
                    for key, row in requests.items()
                ):
                    raise ValueError(
                        f"Existing native replies belong to a different checkpoint or observation: {reply}"
                    )
            else:
                _predict_file(policy, source, reply, batch_size)
            verified[source] = checksum
            deadline = time.monotonic() + idle_timeout
        if any((spool / name).is_file() for name in ("scorecard.json", "DONE")):
            return
        if time.monotonic() >= deadline:
            raise TimeoutError(f"No native requests or terminal marker before timeout in {spool}")
        time.sleep(0.25)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    compare = commands.add_parser("compare", help="Compare two exact-menu profiles against the same roster")
    for key in ("roster", "frozen", "trained", "output"):
        compare.add_argument(f"--{key}", type=Path, required=True)
    for name in ("predict", "serve"):
        cmd = commands.add_parser(name)
        cmd.add_argument("--model", default=BASE_MODEL)
        cmd.add_argument("--revision", default=BASE_REVISION)
        cmd.add_argument("--profile", choices=("frozen", "sft", "trained"), required=True)
        cmd.add_argument("--checkpoint", type=Path)
        cmd.add_argument("--adapter", type=Path)
        cmd.add_argument("--device", default="cuda")
        cmd.add_argument("--dtype", choices=("bfloat16", "float32"), default="bfloat16")
        cmd.add_argument("--batch-size", type=int, default=16)
        if name == "predict":
            cmd.add_argument("--requests", type=Path, required=True)
            cmd.add_argument("--output", type=Path, required=True)
        else:
            cmd.add_argument("--spool", type=Path, required=True)
            cmd.add_argument("--idle-timeout", type=float, default=900)
    args = parser.parse_args()
    if args.command == "compare":
        sys.stdout.write(json.dumps(_comparison(args), indent=2) + "\n")
        return
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    policy = CheckpointPolicy(args)
    if args.command == "predict":
        _predict_file(policy, args.requests, args.output, args.batch_size)
        _publish(args.output.with_suffix(".policy.json"), [policy.identity])
    else:
        serve(policy, args.spool, args.batch_size, args.idle_timeout)


if __name__ == "__main__":
    main()
