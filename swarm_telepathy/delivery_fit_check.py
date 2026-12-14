"""Measure checkpoint decisions on its unweighted training visits and matched S5 collection states."""

import argparse
import gc
import gzip
import json
from hashlib import sha256
from pathlib import Path
from tempfile import NamedTemporaryFile

from .delivery_dagger_data import ORIGINAL_TRAIN_SHA256, write_json
from .delivery_dagger_sft import build_chooser
from .delivery_data import case_footprints
from .delivery_evaluation import prompt_sha256
from .delivery_fit_visits import (
    COLLECTION_SEED,
    FIT_SIZE,
    SAMPLE_SEED,
    expert_fit_visits,
    replay_visits,
    sample_quotas,
    sample_selection,
    selection_pass,
    summarize_fit,
)
from .delivery_map_training_data import carrier_observation
from .evaluate import hash_file
from .mission_data import read_jsonl, write_jsonl


def _digest(obj):
    return sha256(json.dumps(obj, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


def _verify(path, expected):
    if hash_file(path) != expected:
        raise ValueError(f"Unexpected digest for {path}")


def _source_records(source, excluded):
    kind = source["kind"]
    if kind == "expert":
        cases_path = Path(source["cases"])
        demonstrations = Path(source.get("demonstrations", cases_path.with_name("sft_train.jsonl")))
        _verify(demonstrations, ORIGINAL_TRAIN_SHA256)
    else:
        folder = Path(source["directory"])
        cases_path = folder / "cases.jsonl"
    cases = read_jsonl(cases_path)
    if any(c["split"] != "train" or excluded.intersection(case_footprints(c)) for c in cases):
        raise ValueError("A fit training source crosses into the S5 evaluation set")
    identity = {"kind": kind, "cases_sha256": hash_file(cases_path)}
    if kind == "expert":
        records = expert_fit_visits(cases, read_jsonl(demonstrations))
        identity["demonstrations_sha256"] = ORIGINAL_TRAIN_SHA256
    else:
        identity["visits_sha256"] = hash_file(folder / "visits.jsonl")
        if kind == "dagger":
            receipt = json.loads((folder / "collection.json").read_bytes())
            if (
                receipt["files"]["visits.jsonl"] != identity["visits_sha256"]
                or receipt["files"]["cases.jsonl"] != identity["cases_sha256"]
                or receipt["parent_adapter_sha256"] != source["behavior_sha256"]
                or receipt["beta"] != source["beta"]
            ):
                raise ValueError(f"Training collection does not match fit source {folder}")
        elif kind != "rl":
            raise ValueError(f"Unsupported fit source {kind!r}")
        records = replay_visits(cases, read_jsonl(folder / "visits.jsonl"), rl=kind == "rl")
    return records, identity


def _predictor(adapter, digest, width, plan):
    path = Path(adapter)
    _verify(path / "adapter_model.safetensors", digest)
    return build_chooser(path, width, plan=plan)


def _action(value):
    return value["action"] if isinstance(value, dict) else value


def _selection_set(spec, source, idx, count, cases):
    plan = source.get("plan", spec["plan"])
    fmt = source.get("map_format", spec["map_format"])
    expert = source["kind"] == "expert"
    beta = 1.0 if expert else source["beta"]
    key = {
        "behavior": "expert" if expert else source["behavior_sha256"],
        "format": fmt,
        "plan": plan,
        "s5": spec["s5_sha256"],
        "sample_quota": count,
        "source_index": idx,
        "beta": beta,
        "collection_seed": COLLECTION_SEED,
        "sample_seed": SAMPLE_SEED + idx,
        "kind": source["kind"],
        "collection_width": 16,
    }
    cache = Path(spec["s5_cache"]) / (_digest(key) + ".json.gz") if spec.get("s5_cache") else None
    if cache and cache.is_file():
        with gzip.open(cache, "rt") as stream:
            block = json.load(stream)
        if block["identity"] != key or _digest(block["sample"]) != block["sample_sha256"]:
            raise ValueError(f"Corrupted fit diagnostic cache {cache}")
        return block["sample"], block["sampling"]
    behavior = None if expert else _predictor(source["behavior_adapter"], key["behavior"], 16, plan)

    def choose(observations):
        rendered = [carrier_observation(obs, fmt, plan=plan) for obs in observations]
        return [_action(value) for value in behavior(rendered)]

    def collect(seed):
        return selection_pass(cases, choose, beta=beta, seed=seed, expert_only=expert)

    sample, sampling = sample_selection(collect, count, idx)
    sampling.update(key)
    if cache:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with (
            NamedTemporaryFile(dir=cache.parent, delete=False) as tmp,
            gzip.open(tmp, "wt", compresslevel=2) as stream,
        ):
            json.dump(
                {"identity": key, "sample_sha256": _digest(sample), "sample": sample, "sampling": sampling}, stream
            )
        Path(tmp.name).replace(cache)
    return sample, sampling


def run_fit(spec, out):
    cases_file = Path(spec["s5_cases"])
    _verify(cases_file, spec["s5_sha256"])
    cases = read_jsonl(cases_file)
    excluded = {shape for c in cases for shape in case_footprints(c)}
    if len(cases) != 256 or len(excluded) != 512 or any(c["split"] != "selection" for c in cases):
        raise ValueError("Require the complete registered S5 selection roster")
    out.mkdir(parents=True, exist_ok=True)
    identity = _digest(spec)
    summary = out / "fit-summary.json"
    if summary.exists():
        saved = json.loads(summary.read_bytes())
        if saved["spec_sha256"] != identity:
            raise ValueError("A fit receipt already exists for a different specification")
        for file, digest in saved["files"].items():
            _verify(out / file, digest)
        return saved
    own, additional, receipt = [], [], []
    for i, source in enumerate(spec["sources"]):
        records, source_id = _source_records(source, excluded)
        for rec in records:
            rec.update(source_index=i, source_kind=source["kind"])
        (additional if source["kind"] == "rl" else own).extend(records)
        receipt.append(dict(source_id, count=len(records)))
    supervised = [i for i, s in enumerate(spec["sources"]) if s["kind"] != "rl"]
    quotas = sample_quotas([receipt[i]["count"] for i in supervised])
    selection = []
    for i, quota in zip(supervised, quotas, strict=True):
        sample, sampling = _selection_set(spec, spec["sources"][i], i, quota, cases)
        for rec in sample:
            rec.update(source_index=i, source_kind=spec["sources"][i]["kind"])
        selection.extend(sample)
        receipt[i]["s5_sampling"] = sampling
    gc.collect()
    policy = _predictor(spec["adapter"], spec["adapter_sha256"], 1, spec["plan"])
    predictions = []
    cache = {}
    write_jsonl(out / "s5-sample.jsonl", selection)
    results = {}
    for panel, rows in (("training", own), ("s5", selection), ("rl_training", additional)):
        if not rows:
            continue
        scored = []
        for record in rows:
            base = record["observation"]
            rendered = carrier_observation(base, spec["map_format"], plan=spec["plan"])
            key = prompt_sha256(rendered["messages"])
            source = spec["sources"][record["source_index"]]
            if (
                record.get("training_prompt_sha256")
                and source.get("map_format", spec["map_format"]) == spec["map_format"]
                and source.get("plan", spec["plan"]) == spec["plan"]
                and key != record["training_prompt_sha256"]
            ):
                raise ValueError("Checkpoint fit query differs from the original training prompt")
            if key not in cache:
                cache[key] = _action(policy([rendered])[0])
            event = {k: v for k, v in record.items() if k != "observation"}
            event.update(panel=panel, prompt_sha256=key, prediction=cache[key])
            scored.append(event)
        results[panel] = summarize_fit(scored)
        predictions.extend(scored)
    if len(selection) != FIT_SIZE:
        raise ValueError("S5 fit sample size differs from the registered panel")
    write_jsonl(out / "predictions.jsonl", predictions)
    write_json(out / "fit-spec.json", spec)
    files = {f: hash_file(out / f) for f in ("s5-sample.jsonl", "predictions.jsonl", "fit-spec.json")}
    result = {
        **results,
        "sources": receipt,
        "spec_sha256": identity,
        "adapter_sha256": spec["adapter_sha256"],
        "files": files,
        "greedy_width": 1,
        "unique_scored_prompts": len(cache),
        "own_below_95": 100 * results["training"]["correct"] < 95 * results["training"]["count"],
    }
    tmp = out / "fit-summary.json.tmp"
    write_json(tmp, result)
    tmp.replace(summary)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--spec", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    run_fit(json.loads(args.spec.read_bytes()), args.output)
