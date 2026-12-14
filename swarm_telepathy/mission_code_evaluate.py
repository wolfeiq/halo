"""Score a Qwen adapter on frozen fresh missions with wire-only packet prompts."""

import argparse
import json
from functools import partial
from hashlib import sha256
from pathlib import Path

from .evaluate import BASE_MODEL, BASE_REVISION, TransformerPolicy, hash_file
from .mission import case_from_dict
from .mission_channel_eval import ClaimCodec, build_codecs
from .mission_code_data import WIRE_BUDGET, action_messages, case_hash
from .mission_data import read_jsonl
from .mission_evaluate import paired_results, run_cases, save_run


def load_dataset(directory, protocol):
    """Verify the frozen fresh manifest and return cases, codec and artifact hashes."""
    if protocol not in ("fixed", "text", "learned"):
        raise ValueError(f"unknown packet protocol {protocol!r}")
    directory = Path(directory)
    manifest_path = directory / "manifest.json"
    cases_path = directory / "fresh_cases.jsonl"
    codebook_path = directory / "codebook.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    cases = [case_from_dict(row) for row in read_jsonl(cases_path)]
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("fresh case manifest must contain unique cases")
    if any(case.split != "fresh" or case.budget != WIRE_BUDGET for case in cases):
        raise ValueError("fresh code-channel cases must use a three-byte wire budget")
    if manifest["wire_budget_bytes"] != WIRE_BUDGET or case_hash(cases) != manifest["fresh_case_sha256"]:
        raise ValueError("fresh cases differ from the frozen code-channel manifest")
    codebook = json.loads(codebook_path.read_text(encoding="utf-8"))
    if codebook["calibration_case_sha256"] != manifest["calibration_case_sha256"]:
        raise ValueError("codebook calibration differs from the training manifest")
    if protocol == "learned":
        symbols = {claim: bytes.fromhex(value) for claim, value in codebook["claim_to_hex"].items()}
        codec = ClaimCodec("learned", symbols, "train-only calibrated fixed codebook")
    else:
        codec = {item.name: item for item in build_codecs()}[protocol]
    hashes = {
        "fresh_cases_file_sha256": hash_file(cases_path),
        "fresh_cases_content_sha256": case_hash(cases),
        "manifest_sha256": hash_file(manifest_path),
        "codebook_sha256": hash_file(codebook_path),
    }
    return cases, codec, hashes


def adapter_hashes(adapter):
    """Hash the two PEFT files needed to reload this adapter."""
    directory = Path(adapter)
    config = directory / "adapter_config.json"
    weights = directory / "adapter_model.safetensors"
    if not config.is_file() or not weights.is_file():
        raise ValueError("adapter must contain adapter_config.json and adapter_model.safetensors")
    return {"adapter_config_sha256": hash_file(config), "adapter_weights_sha256": hash_file(weights)}


def _radio_attempts(row):
    return {
        (event["tick"], event["role"], event["recipient"]): event["trace_hash"]
        for event in row["events"]
        if event["kind"] == "radio"
    }


def _trace_pairs(before, after):
    left = {row["case_id"]: row for row in before}
    right = {row["case_id"]: row for row in after}
    if left.keys() != right.keys():
        raise ValueError("paired trace check requires identical case IDs")
    common = 0
    for case_id in left:
        base_attempts = _radio_attempts(left[case_id])
        trained_attempts = _radio_attempts(right[case_id])
        overlap = base_attempts.keys() & trained_attempts.keys()
        if any(base_attempts[key] != trained_attempts[key] for key in overlap):
            raise ValueError(f"radio trace changed for shared send opportunities in {case_id}")
        common += len(overlap)
    return {"paired_cases": len(left), "common_send_opportunities": common}


def score_dataset(dataset_dir, protocol, policy, output, *, model, revision, adapter, limit=None):
    """Pair adapter-disabled and enabled policies, then ablate enabled messages."""
    cases, codec, hashes = load_dataset(dataset_dir, protocol)
    config = json.loads((Path(adapter) / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("base_model_name_or_path") != model or config.get("revision") not in (None, revision):
        raise ValueError("adapter base model or revision differs from the requested pinned model")
    artifact_hashes = {**hashes, **adapter_hashes(adapter)}
    if limit is not None:
        if limit < 1:
            raise ValueError("limit must be positive")
        selected = cases[:limit]
    else:
        selected = cases
    if not selected:
        raise ValueError("selected fresh case set is empty")
    prompts = partial(action_messages, codec=codec)
    options = {"codec": codec, "packet_view": "wire", "prompt_builder": prompts}
    if not hasattr(policy.model, "disable_adapter"):
        raise ValueError("paired code scorer requires a reloadable PEFT adapter")
    provenance = policy.provenance()
    if provenance.get("model_commit") not in (None, revision):
        raise ValueError("loaded model revision differs from the requested pinned revision")
    with policy.model.disable_adapter():
        base = run_cases(selected, "model", policy, **options)
    adapted = run_cases(selected, "model", policy, **options)
    no_message = run_cases(selected, "model", policy, no_message=True, **options)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    result = {
        "evidence": "Qwen model scoring; verify adapter provenance",
        "protocol": protocol,
        "model": model,
        "model_revision": revision,
        "adapter_path": str(adapter),
        "artifact_hashes": artifact_hashes,
        "policy_provenance": provenance,
        "frozen_fresh_cases": len(cases),
        "evaluated_cases": len(selected),
        "subset": len(selected) != len(cases),
        "scored_case_ids_sha256": sha256(json.dumps([case.id for case in selected]).encode()).hexdigest(),
        "radio_trace_pairing": _trace_pairs(base, adapted),
        "paired_base_to_adapter": paired_results(base, adapted),
        "paired_adapter_to_no_message": paired_results(adapted, no_message),
        "base": save_run(output, "base", base),
        "adapter": save_run(output, "adapter", adapted),
        "no_message": save_run(output, "no_message", no_message),
        "channel_limit": "fixed calibrated token codebook; no trainable hidden-state VQ encoder",
    }
    (output / "comparison.json").write_text(
        json.dumps(result, indent=2, sort_keys=True, default=str) + "\n", encoding="utf-8"
    )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset-dir", type=Path, required=True)
    parser.add_argument("--protocol", choices=("fixed", "text", "learned"), required=True)
    parser.add_argument("--adapter", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=BASE_MODEL)
    parser.add_argument("--revision", default=BASE_REVISION)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=80)
    args = parser.parse_args()
    if args.batch_size < 1 or args.max_new_tokens < 1:
        parser.error("batch size and generation cap must be positive")
    config = json.loads((args.adapter / "adapter_config.json").read_text(encoding="utf-8"))
    if config.get("base_model_name_or_path") != args.model:
        parser.error("adapter base model differs from requested model")
    policy = TransformerPolicy(
        args.model, args.revision, str(args.adapter), args.batch_size, "auto", 0.0, args.max_new_tokens
    )
    result = score_dataset(
        args.dataset_dir,
        args.protocol,
        policy,
        args.out,
        model=args.model,
        revision=args.revision,
        adapter=args.adapter,
        limit=args.limit,
    )
    print(  # noqa: T201
        json.dumps(
            {
                "protocol": result["protocol"],
                "subset": result["subset"],
                "base": result["base"]["aggregate"],
                "adapter": result["adapter"]["aggregate"],
                "no_message": result["no_message"]["aggregate"],
            },
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
