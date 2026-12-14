"""Reproduce the scored radio decisions from the cache and export the complete likelihood ledger."""

import json
import math
import sqlite3
from hashlib import sha256

from swarm_telepathy.delivery_env import COMPASS, STATIONS
from swarm_telepathy.unaided_registration import write_once

from .common import CACHE, REPO, RESULT, key, rows, save, save_rows
from .panel import panel
from .regimes import inference


def compare_archived(db):
    path = REPO / ".cache/recovery-controls-v2/policy/decisions.jsonl"
    prior = {
        r["prompt_sha256"]: r
        for r in map(json.loads, path.read_bytes().splitlines())
        if r["role"] in ("scout", "explorer")
    }
    comparisons = []
    for role, system, user, raw in db.execute(
        "SELECT role,system,prompt,probabilities FROM calls WHERE model='adapted' AND role!='carrier'"
    ):
        messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
        digest = sha256(
            json.dumps(messages, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
        ).hexdigest()
        if digest not in prior:
            continue
        reference = prior[digest]
        menu = COMPASS if role == "scout" else STATIONS
        probs = json.loads(raw)
        action = menu[probs.index(max(probs))]
        differences = [abs(math.exp(reference["menu_logps"][a]) - p) for a, p in zip(menu, probs, strict=True)]
        comparisons.append(
            {
                "role": role,
                "prompt": digest,
                "archived": reference["action"],
                "study": action,
                "max_abs_probability_difference": max(differences),
            }
        )
    save(
        "archived-prompt-comparison.json",
        {
            "n": len(comparisons),
            "argmax_differences": sum(r["archived"] != r["study"] for r in comparisons),
            "max_abs_probability_difference": max(r["max_abs_probability_difference"] for r in comparisons),
            "comparisons": comparisons,
        },
    )


def verify_panels(records):
    class Audit:
        def score(self, model, role, texts):
            ids = [key(model, role, p) for p in texts]
            self.requests += len(ids)
            self.ids.update(ids)
            return [records[i] for i in ids]

    audit = Audit()
    sections = {}
    for split in ("calibration", "stage2", "stage3", "stage1"):
        audit.ids = set()
        audit.requests = 0
        if split == "stage3":
            inference(audit)
        else:
            panel(audit, split)
        sections[split] = {
            "logical_requests": audit.requests,
            "distinct_complete_prompts": len(audit.ids),
            "within_panel_reuses": audit.requests - len(audit.ids),
        }
    return sections


def verify():
    records = {}
    for row in rows("inference-ledger.jsonl.gz"):
        ident = key(row["model"], row["role"], (row["system"], row["user"]))
        assert ident == row["id"] and ident not in records
        records[ident] = row["probabilities"]
    expected = json.loads((RESULT / "runtime.json").read_bytes())["panels"]
    assert verify_panels(records) == expected
    print("All scored radio panels reproduced from the committed ledger.", flush=True)  # noqa: T201


def export():
    db = sqlite3.connect(f"file:{(CACHE / 'radio.sqlite').as_posix()}?mode=ro", uri=True)
    compare_archived(db)
    records = {i: json.loads(p) for i, p in db.execute("SELECT id,probabilities FROM calls")}
    sections = verify_panels(records)
    save_rows(
        "inference-ledger.jsonl.gz",
        (
            {"id": i, "model": m, "role": r, "system": s, "user": u, "probabilities": json.loads(p)}
            for i, m, r, s, u, p in db.execute("SELECT * FROM calls ORDER BY id")
        ),
    )
    stats = [
        {"model": m, "role": r, "unique_forwards": n, "gpu_seconds": s}
        for m, r, n, s in db.execute("SELECT model,role,sum(n),sum(seconds) FROM timing GROUP BY model,role")
    ]
    native = CACHE / "isaac-policy"
    controller = {}
    for filename in ("native_prompt.py", "native_carrier.py"):
        files = sorted((CACHE / "native").glob("*/*/*/" + filename))
        hashes = {sha256(p.read_bytes()).hexdigest() for p in files}
        assert len(files) == 24 and len(hashes) == 1
        reference = REPO / ".cache/recovery-controls-v2/native/stale/timestamp" / filename
        assert hashes == {sha256(reference.read_text(encoding="utf-8").encode()).hexdigest()}
        controller[filename] = hashes.pop()
    for filename in (
        "delivery_env.py",
        "delivery_map.py",
        "delivery_policy.py",
        "recovery_pair/controller.py",
        "recovery_pair/signals.py",
    ):
        controller[filename] = sha256(
            (REPO / "swarm_telepathy" / filename).read_text(encoding="utf-8").encode()
        ).hexdigest()
    save(
        "controller-identity.json",
        {"prompt_version": "v3", "revisit_guard": True, "authorized_native_pairs": 12, "sha256_utf8_lf": controller},
    )
    timing = [json.loads(line) for line in (native / "gpu.jsonl").read_bytes().splitlines()]
    calls = [json.loads(line) for line in (native / "decisions.jsonl").read_bytes().splitlines()]
    assert len(timing) == len(calls)
    scheduler_path = native / "gpu-engine.jsonl"
    samples = (
        [json.loads(line) for line in scheduler_path.read_bytes().splitlines()] if scheduler_path.exists() else []
    )
    if samples:
        assert all(r["counter_type"] == 0x20510500 for r in samples)
        assert all(a["raw_100ns"] <= b["raw_100ns"] for a, b in zip(samples[:-1], samples[1:], strict=True))
        save_rows("isaac-gpu-scheduler.jsonl.gz", samples)
    last_sample = samples[-1] if samples else None
    meta = json.loads((native / "runtime.json").read_bytes())
    placement = json.loads((RESULT / "cuda-placement-check.json").read_bytes())
    placement_seconds = placement["all_resident_cuda_seconds"] + placement["staged_cuda_seconds"]
    save(
        "runtime.json",
        {
            "inference": stats,
            "panels": sections,
            "shared_worker_cuda_seconds": sum(r["gpu_seconds"] for r in stats) + placement_seconds,
            "cuda_placement_probe_seconds": placement_seconds,
            "isaac_policy_cuda_segment_seconds": sum(t["seconds"] for t in timing),
            "isaac_policy_total_serving_seconds": sum(c["seconds"] for c in calls),
            "isaac_policy_scheduler": last_sample,
            "isaac_scheduler_covers_final_call": bool(
                last_sample and last_sample["calls_before"] == last_sample["calls_after"] == len(calls)
            ),
            "isaac_policy_gpu_segment_scope": "16 resident transformer layers, embeddings, final norm and output head; dynamically staged layers excluded from the CUDA-event subtotal",
            "isaac_native_requests": len(timing),
            "isaac_cache_hits": sum(t["cached"] for t in timing),
            "gpu": meta["gpu"],
            "torch": meta["torch"],
            "peft": meta["peft"],
            "transformers": meta["transformers"],
            "dtype": meta["dtype"],
            "native_policy_sha256": meta["policy_sha256"],
            "identity": meta["identity"],
            "hosted_calls": 0,
            "hosted_usd": 0,
        },
    )
    print("Every radio panel reproduced from full prompt keys.", flush=True)  # noqa: T201


def manifest():

    files = [
        p for p in sorted(RESULT.rglob("*")) if p.is_file() and p.name not in ("MANIFEST.sha256", ".gitattributes")
    ]
    data = "".join(sha256(p.read_bytes()).hexdigest() + "  " + p.relative_to(RESULT).as_posix() + "\n" for p in files)
    write_once(RESULT / "MANIFEST.sha256", data.encode())
    for line in (RESULT / "MANIFEST.sha256").read_text().splitlines():
        h, rel = line.split("  ", 1)
        assert sha256((RESULT / rel).read_bytes()).hexdigest() == h
    print("Checksummed", len(files), "files", flush=True)  # noqa: T201


if __name__ == "__main__":
    import sys

    for cmd in sys.argv[1:]:
        {"export": export, "verify": verify, "manifest": manifest}[cmd]()
