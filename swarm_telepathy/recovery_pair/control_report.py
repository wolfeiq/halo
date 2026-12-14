"""Publish evidence and matched contrasts for the recovery tooling run."""

import csv
import gzip
import hashlib
import json
import math
import re
import zipfile
from collections import Counter

from swarm_telepathy.delivery_data import SPLIT_SEEDS

from .control_audit import package
from .control_grid import ARMS, JOBS, panel
from .replay import read, rows
from .survey import CACHE, NATIVE, RESULT, Map


def tally(rs):
    stats = {}
    for kind in ("ordinary", "stale", "conflict"):
        group = [r for r in rs if r["kind"] == kind]
        recovering = [r for r in group if r["reached"]]
        counts = {arm: sum(r["runs"][arm] for r in group) for arm in ARMS}
        pairs = {}
        for arm, base in (
            ("recheck", "resend"),
            ("recheck", "timestamp"),
            ("timestamp", "resend"),
            ("drop", "search"),
        ):
            pairs[arm + "-vs-" + base] = dict(
                gained=sum(r["runs"][arm] and not r["runs"][base] for r in group),
                lost=sum(r["runs"][base] and not r["runs"][arm] for r in group),
            )
            result = pairs[arm + "-vs-" + base]
            discordant = result["gained"] + result["lost"]
            tail = sum(math.comb(discordant, k) for k in range(min(result.values()) + 1))
            result["exact_mcnemar_p_unadjusted"] = min(1.0, 2 * tail / 2**discordant)
        stats[kind] = dict(
            n=len(group),
            initial_correct=sum(r["first"] == r["target"] for r in group),
            asked=len(recovering),
            unnecessary=sum(r["first"] == r["target"] for r in recovering),
            counts=counts,
            pairs=pairs,
            rule_correct=sum(r["rule"] == r["target"] for r in recovering),
            learned_correct=sum(r["learned"] == r["target"] for r in recovering),
            oracle=sum(r["oracle"] for r in group),
            eligible_initial_correct_broken=sum(
                r["first"] == r["target"] and r["runs"]["oneway"] and not r["runs"]["recheck"] for r in group
            ),
        )
    return stats


def archive(engine):
    base = CACHE / "native"
    files = {}
    for kind, arms in JOBS.items():
        for arm in arms:
            d = base / kind / arm
            for p in (d / engine).rglob("*"):
                if not p.is_file() or "__pycache__" in p.parts:
                    continue
                files[p.relative_to(CACHE).as_posix()] = p
            for name in (
                "cases.json",
                "case-registration.json",
                "policy/grid-policy-identity.json",
                "native_prompt.py",
                "native_carrier.py",
            ):
                p = d / name
                files[p.relative_to(CACHE).as_posix()] = p
    for p in (CACHE / "prior-source").rglob("*"):
        if p.is_file() and engine in p.parts:
            files[p.relative_to(CACHE).as_posix()] = p
    for name in ("runtime.json", "grid-policy-identity.json", "regression-turns.json", "serve.py"):
        p = CACHE / "policy" / name
        files["policy/" + name] = p
    files["controls-registration.json"] = RESULT / "controls-registration.json"
    dest = RESULT / (engine + "-evidence.zip")
    sums = {}
    with zipfile.ZipFile(dest, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=7) as z:
        for name, p in sorted(files.items()):
            data = p.read_bytes()
            if re.search(
                rb"(?:\b(?:wk|ws)-[a-zA-Z0-9]{20,}|gh[pousr]_[A-Za-z0-9]{25,}|github_pat_[a-zA-Z0-9_]{40,}|hf_[A-Za-z0-9]{25,}|-----BEGIN [A-Z ]*PRIVATE KEY-----)",
                data,
            ):
                raise ValueError(f"Sensitive data in {name}")
            sums[name] = hashlib.sha256(data).hexdigest()
            z.writestr(name, data)
        z.writestr("SHA256SUMS", "".join(f"{h}  {n}\n" for n, h in sums.items()))
    with zipfile.ZipFile(dest) as z:
        assert z.testzip() is None
        for n, h in sums.items():
            assert hashlib.sha256(z.read(n)).hexdigest() == h
    return dict(files=len(files), bytes=dest.stat().st_size, sha256=hashlib.sha256(dest.read_bytes()).hexdigest())


def main():
    rs = rows(RESULT / "grid-traces.jsonl")
    receipts = rows(CACHE / "policy/decisions.jsonl")
    indexed = {(r["prompt_sha256"], r["action"]): r for r in receipts if not r["smoke"]}
    prompts = {
        (h, action)
        for record in [*rs, *read(RESULT / "tooling-grid.json"), *read(RESULT / "tooling-grid-native-order.json")]
        for _, _, action, h in record["prompts"]
    }
    with gzip.open(RESULT / "grid-inference.jsonl.gz", "wt", encoding="utf-8") as out:
        for key in sorted(prompts):
            receipt = indexed[key]
            assert receipt["action"] == max(receipt["allowed_actions"], key=receipt["menu_logps"].__getitem__)
            out.write(json.dumps(receipt, separators=(",", ":")) + "\n")
    cases = panel()
    assert len(rs) == len(set(r["case"] for r in rs)) == 288
    for (kind, c, sign), r in zip(cases, rs, strict=True):
        assert (r["case"], r["kind"], r["sign"]) == (c["case_id"], kind, sign)
        g = Map(c)
        first_tick = 48 + 30 * g.d["start", r["first"]] + 9
        if r["reached"]:
            assert r["first"] != g.target and first_tick + 3 < g.deadline
            assert r["fresh"][0] > max(p[0] for p in r["initial"])
        if r["first"] == g.target:
            assert len(set(r["runs"].values())) == 1
    stats = tally(rs)
    print(json.dumps(stats), flush=True)
    (RESULT / "grid-summary.json").write_text(json.dumps(stats, indent=2))
    with gzip.open(RESULT / "geometry-cases.csv.gz", "rt", newline="") as fp:
        geom = Counter()
        covered_seeds = set()
        for row in csv.DictReader(fp):
            number = row["case"].rsplit("-", 1)[-1]
            if number.isdigit():
                covered_seeds.add(int(number))
            if row["cohort"] in {"training", "development"}:
                vals = list(map(int, (row["solo_delivery"], row["oracle_delivery"])))
                geom.update(dict(n=1, search=vals[0], oracle=vals[1], only_oracle=int(vals == [0, 1])))
    registered = read(RESULT / "geometry.json")["counts"]["training_and_development"]["registered"]
    assert all(registered[key] == v for key, v in geom.items())
    inventory = NATIVE / "joint-preparation-f01273d7/procedural-exclusions.json"
    historical = set(read(inventory)["seeds"])
    missing = historical - covered_seeds
    assert missing == set(range(SPLIT_SEEDS["test"], SPLIT_SEEDS["test"] + 24))
    coverage = dict(
        historical_index_sha256=hashlib.sha256(inventory.read_bytes()).hexdigest(),
        historical_seeds=len(historical),
        covered=len(historical & covered_seeds),
        omitted_fixed_test_seeds=len(missing),
        other_missing=0,
    )
    (RESULT / "coverage.json").write_text(json.dumps(coverage, indent=2))
    sums = {}
    for engine in ("gazebo", "isaac"):
        for kind in JOBS:
            package(engine, kind)
        sums[engine] = archive(engine)
    (RESULT / "archive-digests.json").write_text(json.dumps(sums, indent=2))
    print("Verified", sums, flush=True)


if __name__ == "__main__":
    main()
