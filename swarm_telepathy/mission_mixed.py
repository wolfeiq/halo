"""Score old and mixed-role LoRA fleets on identical frozen tunnel missions."""

import argparse
import json
from contextlib import nullcontext
from pathlib import Path

import torch
from safetensors.torch import load_file

from .evaluate import BASE_MODEL, BASE_REVISION, TransformerPolicy, hash_file
from .mission import ROLES, case_from_dict
from .mission_data import read_jsonl, write_jsonl
from .mission_evaluate import paired_results, run_cases, save_run


def adapter_provenance(paths):
    """Verify adapters share the pinned Qwen base, layout and finite tensor shapes."""
    records = {}
    reference_config = reference_shapes = None
    for path in sorted({Path(path).resolve() for path in paths if path is not None}):
        config_path = path / "adapter_config.json"
        weights_path = path / "adapter_model.safetensors"
        config = json.loads(config_path.read_text(encoding="utf-8"))
        if (
            config.get("peft_type") != "LORA"
            or config.get("bias") != "none"
            or config.get("base_model_name_or_path") != BASE_MODEL
            or config.get("revision") != BASE_REVISION
        ):
            raise ValueError(f"{path}: requires a bias-free LoRA adapter on the pinned Qwen base and revision")
        if reference_config is not None and config != reference_config:
            raise ValueError(f"{path}: adapter config differs from the first fleet adapter")
        tensors = load_file(weights_path, device="cpu")
        if not tensors:
            raise ValueError(f"{path}: adapter has no tensors")
        shapes = {key: (tuple(tensor.shape), str(tensor.dtype)) for key, tensor in tensors.items()}
        if reference_shapes is not None and shapes != reference_shapes:
            raise ValueError(f"{path}: adapter tensor keys, shapes or dtypes differ from the first fleet adapter")
        if any(
            not tensor.is_floating_point() or not torch.isfinite(tensor).all().item() for tensor in tensors.values()
        ):
            raise ValueError(f"{path}: adapter contains non-finite or non-floating tensors")
        reference_config, reference_shapes = config, shapes
        records[str(path)] = {
            "adapter_config_sha256": hash_file(config_path),
            "adapter_model_sha256": hash_file(weights_path),
            "tensor_count": len(tensors),
        }
    return records


class RoleAdapterPolicy:
    """Batch each role under its selected adapter on one base model."""

    def __init__(self, engine, adapter_names):
        self.engine = engine
        self.adapter_names = adapter_names
        self.role_adapters = dict.fromkeys(ROLES)

    def set_role_adapters(self, paths):
        if set(paths) != set(ROLES):
            raise ValueError("An adapter selection is required for every mission role")
        unknown = {Path(path).resolve() for path in paths.values() if path is not None} - self.adapter_names.keys()
        if unknown:
            raise ValueError(f"Adapters were not loaded: {sorted(map(str, unknown))}")
        self.role_adapters = {
            role: self.adapter_names.get(Path(path).resolve()) if path is not None else None
            for role, path in paths.items()
        }

    def __call__(self, messages, seed):
        responses = [None] * len(messages)
        counts = [None] * len(messages)
        groups = {role: [] for role in ROLES}
        for index, prompt in enumerate(messages):
            if not isinstance(prompt, list) or not prompt or prompt[-1].get("role") != "user":
                raise ValueError("Role policy requires a role-local user observation")
            role = json.loads(prompt[-1]["content"]).get("role")
            if role not in groups:
                raise ValueError(f"Unknown mission role in policy observation: {role!r}")
            groups[role].append(index)
        for role, indices in groups.items():
            if not indices:
                continue
            name = self.role_adapters[role]
            if name is None:
                scope = self.engine.model.disable_adapter() if self.adapter_names else nullcontext()
            else:
                self.engine.model.set_adapter(name, inference_mode=True)
                scope = nullcontext()
            with scope:
                output, tokens = self.engine([messages[index] for index in indices], seed)
            if len(output) != len(indices) or len(tokens) != len(indices):
                raise ValueError(f"Role policy returned misaligned {role} outputs")
            for index, response, count in zip(indices, output, tokens, strict=True):
                responses[index] = response
                counts[index] = count
        return responses, counts


def build_policy(adapter_paths, batch_size, max_new_tokens):
    """Load one pinned base and every distinct compatible adapter exactly once."""
    from peft import PeftModel  # noqa: PLC0415

    engine = TransformerPolicy(BASE_MODEL, BASE_REVISION, None, batch_size, "auto", 0.0, max_new_tokens)
    names = {}
    for index, path in enumerate(sorted({Path(path).resolve() for path in adapter_paths if path is not None})):
        name = f"fleet_{index}"
        if index == 0:
            engine.model = PeftModel.from_pretrained(
                engine.model, str(path), adapter_name=name, is_trainable=False, strict_adapter_check="error"
            )
        else:
            engine.model.load_adapter(str(path), adapter_name=name, is_trainable=False, strict_adapter_check="error")
        names[path] = name
    engine.model.eval()
    return RoleAdapterPolicy(engine, names)


def paired_mixed_cases(cases, policy, reference, mixed):
    """Return paired rows after verifying each case and impairment trace matches."""
    policy.set_role_adapters(reference)
    before = run_cases(cases, "model", policy)
    policy.set_role_adapters(mixed)
    after = run_cases(cases, "model", policy)
    for left, right in zip(before, after, strict=True):
        if (
            left["case_id"] != right["case_id"]
            or left["case_sha256"] != right["case_sha256"]
            or left["trace_identity"] != right["trace_identity"]
        ):
            raise ValueError("Mixed-fleet comparison lost its paired mission case or radio trace")
    return before, after, paired_results(before, after)


def pair_rows(before, after):
    for left, right in zip(before, after, strict=True):
        yield {
            "case_id": left["case_id"],
            "case_sha256": left["case_sha256"],
            "trace_identity": left["trace_identity"],
            "reference": {
                key: left[key]
                for key in ("success", "ticks", "bytes_sent", "unsupported_actions", "unsupported_claims")
            },
            "mixed": {
                key: right[key]
                for key in ("success", "ticks", "bytes_sent", "unsupported_actions", "unsupported_claims")
            },
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--cases", type=Path, required=True, help="Frozen heldout or fresh mission JSONL")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--reference-adapter", type=Path, help="Adapter used by all roles in the reference fleet")
    for role in ROLES:
        parser.add_argument(f"--{role}-adapter", type=Path, help=f"Mixed fleet {role} adapter; omitted means base")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("Batch size and token cap must be positive")
    if args.out.exists():
        parser.error("Output directory must not already exist")
    cases = [case_from_dict(row) for row in read_jsonl(args.cases)]
    if not cases or len({case.id for case in cases}) != len(cases):
        parser.error("Case file must contain unique cases")
    if any(case.split not in ("heldout", "fresh") for case in cases):
        parser.error("Mixed-fleet evaluation requires heldout or fresh frozen cases")
    reference = dict.fromkeys(ROLES, args.reference_adapter)
    mixed = {role: getattr(args, f"{role}_adapter") for role in ROLES}
    paths = [*reference.values(), *mixed.values()]
    try:
        provenance = adapter_provenance(paths)
    except (OSError, ValueError, KeyError) as error:
        parser.error(str(error))
    policy = build_policy(paths, args.batch_size, args.max_new_tokens)
    before, after, paired = paired_mixed_cases(cases, policy, reference, mixed)
    args.out.mkdir(parents=True)
    reference_summary = save_run(args.out, "reference", before)
    mixed_summary = save_run(args.out, "mixed", after)
    write_jsonl(args.out / "pairs.jsonl", pair_rows(before, after))
    report = {
        "question": "policy replacement across robot roles on fixed missions, not asynchronous federated updates",
        "model": BASE_MODEL,
        "revision": BASE_REVISION,
        "case_file_sha256": hash_file(args.cases),
        "adapters": provenance,
        "reference_roles": {role: str(path.resolve()) if path else None for role, path in reference.items()},
        "mixed_roles": {role: str(path.resolve()) if path else None for role, path in mixed.items()},
        "model_provenance": policy.engine.provenance(),
        "paired": paired,
        "reference": reference_summary,
        "mixed": mixed_summary,
    }
    (args.out / "comparison.json").write_text(json.dumps(report, indent=2, default=str) + "\n", encoding="utf-8")
    print(f"Paired mixed-fleet results saved to {args.out / 'comparison.json'}")  # noqa: T201


if __name__ == "__main__":
    main()
