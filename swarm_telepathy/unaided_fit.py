"""Check greedy fit on the complete DAgger aggregate and matched, separately labelled S6 visits."""

from pathlib import Path

from .delivery_fit_visits import sample_quotas, sample_selection, summarize_fit, visit_record
from .delivery_map_training import _receipt
from .mission_data import read_jsonl
from .unaided_grid import Roles, roll
from .unaided_stage import RADIO, ROOT, STUDY, evidence, load_roster, read, release, write_json


def event_record(case, row):
    obs = {k: row[k] for k in ("messages", "allowed_actions", "role")}
    record = visit_record(case, obs, row["decision_index"])
    if record["accepted_actions"] != row["accepted_actions"]:
        raise ValueError("Archived accepted expert labels differ from recomputed labels")
    return record


def diagnostic(arm, seed, number, commit):
    root = ROOT / f"{arm}-s{seed}"
    pick = read(root / "selected.json")
    parent_record = read(Path(__file__).parent / "results/unaided-navigation-v1/protocol-unaided-v1.json")[
        "selected_parents"
    ][str(seed)]
    src = [Path(p) for p in parent_record["aggregate"]] + [root / f"round-{r}" for r in range(1, number + 1)]
    target = src[-1]
    result = target / "fit"
    if (result / "summary.json").exists():
        return read(result / "summary.json")
    result.mkdir(parents=True, exist_ok=True)
    s6 = load_roster("S6")
    by_id = {c["case_id"]: c for c in s6}
    held = []
    own = []
    counts = [_receipt(p)["visited"] for p in src]
    parent = STUDY / "adapters/checkpoint-612"
    for j, (p, quota) in enumerate(zip(src, sample_quotas(counts), strict=True)):
        meta = _receipt(p)
        ids = {c["case_id"]: c for c in read_jsonl(p / "cases.jsonl")}
        visits = read_jsonl(p / "visits.jsonl")
        own.extend(event_record(ids[row["case_id"]], row) for row in visits)
        role = Roles(RADIO, parent, meta["parent_adapter_sha256"])

        source_arm = meta.get("study_arm", "X+")

        def collect(sampling_seed, policy=role, arm_name=source_arm, rnd=j + 1, beta=meta["beta"]):
            _, rows, _ = roll(
                s6, policy, "raw", arm=arm_name, seed=seed, number=rnd, diagnostic_seed=sampling_seed, beta=beta
            )
            return [event_record(by_id[row["case_id"]], row) for row in rows]

        sampled, _ = sample_selection(collect, quota, j)
        held.extend(sampled)
        del collect, role
        release()
        parent = p / "checkpoint"
    sha = read(target / "checkpoint-receipt.json")["adapter_sha256"]
    policy = Roles(RADIO, target / "checkpoint", sha)
    cached = {}
    report = {
        "arm": arm,
        "seed": seed,
        "round": number,
        "adapter_sha256": sha,
        "selected": pick["adapter_sha256"] == sha,
    }
    for name, panel in (("own", own), ("S6", held)):
        if name == "S6" and len(panel) != 2000:
            raise ValueError("Held visit quota differs")
        unique = {r["base_prompt_sha256"]: r["observation"] for r in panel if r["base_prompt_sha256"] not in cached}
        items = list(unique.items())
        for at in range(0, len(items), 64):
            batch = items[at : at + 64]
            laws = policy.choose("carrier", [o for _, o in batch], 1)
            for (key, _), law in zip(batch, laws, strict=True):
                cached[key] = max(law, key=law.__getitem__)
        for r in panel:
            r["prompt_sha256"] = r["base_prompt_sha256"]
            r["prediction"] = cached[r["prompt_sha256"]]
        evidence(result / (name + ".jsonl.gz"), panel)
        report[name] = summarize_fit(panel)
    write_json(result / "summary.json", report)
    commit()
    return report
