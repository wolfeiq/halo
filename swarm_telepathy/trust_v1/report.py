"""Render the study report and lookup tables from the registered evidence."""

import csv
import io
import json
from collections import Counter, defaultdict
from html import escape
from statistics import mean

import numpy as np

from .common import CLUSTERS, OUT, P, readrows


def get(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def rows(name):
    return list(readrows(OUT / (name + ".jsonl.gz")))


def table(head, values):
    def line(v):
        return "| " + " | ".join(map(str, v)) + " |"

    return "\n".join([line(head), line(["---"] * len(head)), *(line(v) for v in values)])


def pct(n):
    return f"{100 * n:.1f}%" if np.isfinite(n) else "—"


def export_csv(name, records):
    f = io.StringIO(newline="")
    writer = csv.DictWriter(f, fieldnames=list(records[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(records)
    (OUT / name).write_bytes(f.getvalue().encode())


def write_md(name, parts):
    (OUT / name).write_bytes(("\n\n".join(parts) + "\n").encode())


def collect(records, keys):
    g = defaultdict(list)
    for r in records:
        g[tuple(r[k] for k in keys)].append(r)
    return g


def run():
    gate = get("stage2-gate")
    lock = get("validation-lock")
    host = get("hosted-summary")
    audit = get("footprint-audit")
    radio = get("frozen-v3-grid-runtime")
    regression = get("regression")
    scores = rows("classifier-metrics")
    cross = rows("cross-deployment")
    orders = rows("classifier-order")
    bayes = rows("bayes")
    grid = rows("grid-arms")
    reference = rows("grid-references")
    lags = rows("classifier-version-lag")
    deliverylag = rows("grid-lag")
    curves = rows("validation-trajectories")
    test_curves = rows("test-trajectories")
    uploads = rows("upload-ledger")
    final = gate["selected"]
    fam = final["family"]
    method = final["method"]
    display = {
        "buff_personal": "FedBuff with a client-local bias",
        "buff": "FedBuff",
        "scaffold": "SCAFFOLD",
        "adam": "FedAdam",
        "prox": "FedProx",
    }.get(method, method)
    sections = []
    add = sections.append

    def pp(x):
        return f"{100 * x:+.2f} pp"

    add("# Learning which teammate report to trust")
    add(
        f"The validation-selected {fam} classifier used {display} ({final['tag']}, server version {final['version']}). On cells a client had never trained on but another client had, its mean accuracy was **{pct(gate['arms'][method])}**, compared with **{pct(gate['arms']['local'])} local** and **{pct(gate['arms']['pooled'])} pooled**. The gain over local was **{pp(gate['local_gain'])}**. The registered Stage 3 decision was **{'advance' if gate['passed'] else 'stop after Stage 2'}**. The roster contains 352 distinct transfer cases, each evaluated under five paired training seeds."
    )
    add(
        table(
            ["Stage 2 criterion", "Observed", "Required", "Passed"],
            [
                ["Candidate minus local", pp(gate["local_gain"]), "+10 pp or more", gate["passes_local"]],
                ["Pooled minus candidate", pp(gate["pooled_minus_candidate"]), "5 pp or less", gate["passes_pooled"]],
            ],
        )
    )
    primary = get("primary-test")
    paired = primary["scores"]
    cluster_rows = []
    for cluster in CLUSTERS:
        rates = {}
        for arm_name in ("local", method, "pooled"):
            trials = [r for r in paired if r["cluster"] == cluster and r["arm"] == arm_name]
            rates[arm_name] = sum(r["correct"] for r in trials) / sum(r["cases"] for r in trials)
        cluster_rows.append(
            [
                cluster,
                pct(rates["local"]),
                pct(rates[method]),
                pct(rates["pooled"]),
                pp(rates[method] - rates["local"]),
            ]
        )
    add(table(["Client", "Local", "Selected federated", "Pooled", "Paired gain"], cluster_rows))
    complete = {
        a: sum(r["complete_correct"] for r in paired if r["arm"] == a)
        / sum(r["complete"] for r in paired if r["arm"] == a)
        for a in ("local", method, "pooled")
    }
    missing = len(primary["incomplete_other_layouts"])
    add(
        f"Of the 352 transfer layouts, {352 - missing} had every requested hosted rendering. Restricting to these cases gave {pct(complete['local'])} local, {pct(complete[method])} federated and {pct(complete['pooled'])} pooled. The paired complete-case gain was {pp(complete[method] - complete['local'])}. [Seed-by-cluster gate counts](primary-test.json)"
    )
    if not gate["passed"]:
        add(
            "The stopping rule ended the study at the classifier gate. Explorer LoRA fitting, the three-seed LLM adoption test, the comparisons with pooled LoRA, and native comparisons of an adopted explorer were conditional on later stages. H200 training time was zero. Joint RL stayed paused and the blind rosters stayed sealed."
        )
    add(
        "The [immutable protocol](protocol-trust-v1.json) was pushed at `92c11e4f` before any model forward or fit. Its SHA-256 is `11786654c89acecef568dfaf131b4a8a2557bdf46ef34466bdda11725d76aebf`. The classifier and checkpoint [validation lock](validation-lock.json) was pushed at `11266166` before candidate test scoring. The selected candidate excludes FedAvg. Checkpoint selection used only per-cluster validation scores."
    )
    add("## How the fault mix changes the value of checking early")
    add(
        "These are expected totals per 1,000 missions from the prior study's 768 paired, combined-noise grid layouts. Ordinary wrong dispatches receive mass 1/192 within ordinary missions. That estimate relies on only three wrong ordinary dispatches in the trace panel. Stale and conflict masses vary independently. Ticks are terminal ticks summed across missions. Bytes are the original mission radio bytes. [Source study](../interaction-v3/README.md)"
    )
    re = get("stage0-reweight")["mixtures"]
    rr = []
    for a, b in zip(re[::2], re[1::2], strict=True):
        assert a["stale"] == b["stale"] and a["arm"] == "dock_timestamp"
        sa, sb = a["per_1000"], b["per_1000"]
        rr.append(
            [
                pct(a["stale"]),
                pct(a["conflict"]),
                f"{sa['delivered']:.1f}",
                f"{sb['delivered']:.1f}",
                f"{sa['tick']:,.0f}",
                f"{sb['tick']:,.0f}",
                f"{sa['wire_bytes']:,.0f}",
                f"{sb['wire_bytes']:,.0f}",
            ]
        )
    add(
        table(
            [
                "Stale",
                "Conflict",
                "Dock deliveries",
                "Departure deliveries",
                "Dock ticks",
                "Departure ticks",
                "Dock bytes",
                "Departure bytes",
            ],
            rr,
        )
    )
    add("## What makes a report reliable")
    add(
        "The new world has one reliability function for all four clusters. Link, delay band, calibration age, path and source are visible. S0 and S1 supply archived reports. S2 acquires a fresh bearing on request at tick 49. Reports in one mission share a condition cell. Each gets an independent exact delay and noisy reading. The newest packet can therefore arrive up to 120 ticks after acquisition, and every mission pays the wait before moving."
    )
    add(
        "For source s, the probability of the drift-shifted correct bearing is the base probability plus one entry from each factor table, clipped to [0.30, 0.94]. Each of the other three bearings has probability (1 − q)/3. The Bayes rule multiplies the three likelihoods and normalizes over the four equally likely authorized directions. Only the Bayes benchmark receives the function. Every classifier fit uses the realized compass label."
    )
    world = P["world"]
    fr = [["Base", "all", *world["base"]]]
    for field, levels in zip(("link", "delay", "age", "path"), P["cells"]["levels"], strict=True):
        fr.extend([field, label, *v] for label, v in zip(levels, world[field], strict=True))
    fr.extend(
        ["Drift (clockwise quarter-turns)", label, *v]
        for label, v in zip(P["cells"]["levels"][2], world["drift"], strict=True)
    )
    add(table(["Factor", "Level", "S0", "S1", "S2"], fr))
    add(
        "Cell IDs are zero-based, in registered link × delay × calibration × path order, with path varying fastest. Each cluster trained in 30 of the 48 eligible cells. Six other cells appeared only at test or in independent evaluation panels. Cell conditions influence report reliability, while cluster identity is absent from both features and prompts."
    )
    add(
        table(
            ["Cluster", "Training cell IDs"],
            [[c, ", ".join(map(str, P["cells"]["training"][c]))] for c in CLUSTERS]
            + [["Globally held out", ", ".join(map(str, P["cells"]["held_from_all_training_and_validation"]))]],
        )
    )
    add(
        f"Each cluster received 512 training, 128 validation, 256 test and 256 separate delivery layouts. Test and delivery splits contained 88 locally seen, 88 seen only by others, and 80 unseen-by-all cases each. Gate state and authorized dock were balanced within split. All {audit['cases']:,} layouts including reserved native cases passed all three exclusion checks, with 9,240 distinct open/closed fingerprints for full maps, native symmetries and unaugmented interiors. The protected generator spans at most seven walkable cells; each new full map spans at least eight. [Footprint audit](footprint-audit.json)"
    )
    rr = []
    for s in ("all", "seen", "other", "unseen"):
        vals = [r for r in bayes if r["stratum"] == s]
        n = sum(r["n"] for r in vals)
        ok = sum(r["correct"] for r in vals)
        exp = sum(r["n"] * r["bayes_expected"] for r in vals) / n
        rr.append([s, f"{ok}/{n}", pct(ok / n), pct(exp)])
    add(table(["Test cells", "Bayes correct", "Realized", "Expected from maximum posterior"], rr))
    transfer = [r for r in bayes if r["stratum"] == "other"]
    conditional_ceiling = sum(r["bayes_expected"] * r["n"] for r in transfer) / sum(r["n"] for r in transfer)
    add(
        f"The observed local transfer score implies a {pct(gate['arms']['local'] + 0.10)} adoption-stage entry threshold. On these same inputs the expected accuracy of the Bayes-optimal selector was {pct(conditional_ceiling)}. Pooling all training data added {pp(gate['arms']['pooled'] - gate['arms']['local'])} over local. The combination of overlapping training conditions and irreducible noise left little attainable room for the registered ten-point gain. A realized finite-sample score can differ from its conditional expectation."
    )
    add("## Classifier comparison")
    add(
        "The fixed parser read the compass, source and clock fields. Models used the registered categorical conditions, including the delay band, and compass-by-source interactions. Logistic regression updated a four-class linear model. The gradient-boosted classifier fit residuals stage by stage over a common bank of conditional compass trees. Common tree coordinates let clients upload numerical leaf changes. Personalized arms retained a four-class bias per client. Five seeds were paired across all arms. The tables average seeds and clusters; their denominators count unique layouts once."
    )

    def metric_group(f, m, s="all", style="mixed"):
        group = [
            r for r in scores if (r["family"], r["method"], r["style"], r["stratum"]) == (f, m, style, s) and r["n"]
        ]
        return sum(r["correct"] for r in group) / sum(r["n"] for r in group) if group else float("nan")

    rr = []
    for arm in lock["arms"]:
        f, m = arm["family"], arm["method"]
        v = [r for r in orders if (r["family"], r["method"]) == (f, m)]
        rr.append(
            [
                f,
                m,
                arm["tag"],
                arm["version"],
                *(pct(metric_group(f, m, s)) for s in ("seen", "other", "unseen", "all")),
                pct(sum(r["unanimous"] for r in v) / sum(r["n"] for r in v)),
                pct(sum(r["plurality_correct"] for r in v) / sum(r["n"] for r in v)),
            ]
        )
    add(
        table(
            [
                "Family",
                "Arm",
                "Configuration",
                "Version",
                "Seen",
                "Other",
                "Unseen",
                "Overall",
                "24 orders unanimous",
                "Plurality correct",
            ],
            rr,
        )
    )
    add(
        "The order test explicitly rebuilt each public direction-to-dock chart in all 24 display orders on 192 cases per cluster. The classifiers work in compass coordinates and translate through that chart. Their invariance measures that interface. A language model reading the displayed chart would need its own order test."
    )
    add("![Reliability diagrams by cell split](reliability.png)")
    add(
        "Each dot represents one occupied confidence bin. The diagonal marks perfect calibration. [Calibration, source-transfer matrices and phrasing tables](classifier-tables.md) · [Per-seed metrics](classifier-metrics.jsonl.gz) · [All clusters, splits and renderings as CSV](classifier-by-cluster.csv)"
    )
    add("## Language and hosted coverage")
    add(
        f"Training and validation used structured packets and 20 training forms. Test adds ten new template families and independently generated held-out paraphrases. OpenRouter returned {host['calls']} logged requests for {host['facts']} unique held-out fact sets. We accepted {host['accepted']} unique paraphrases after checking directions, provenance, all signed times, delay arithmetic and absence of negation. Cost from usage records was USD {host['cost_usd']:.5f}; {host['missing_usage_on_success']} successful calls lacked a billed-usage field. The pinned Qwen3-32B/DeepInfra FP8 route used temperature zero with fallback disabled. No cluster training or validation record was sent. [Call records](hosted-calls.jsonl.gz) · [Routing documentation](https://learn.openrouter.ai/courses/control-routing/provider-selection)"
    )
    parse = rows("parser")
    accepted_examples = rows("heldout-paraphrases")
    if accepted_examples:
        example = min(accepted_examples, key=lambda x: x["fact_hash"])
        add("An accepted held-out paraphrase, selected by lowest fact hash, reads as follows.")
        add("> " + escape(" ".join(example["text"].split())))
    rr = []
    for st in ("structured", "train", "held", "hosted"):
        group = [r for r in parse if r["style"] == st]
        nv = sum(r["reports"].get(st, 0) for r in group)
        nf = sum(r["parse_failures"].get(st, 0) for r in group)
        rr.append([st, nv, nf, pct(nf / nv) if nv else "—", sum(r["complete"] for r in group)])
    add(
        table(
            [
                "All-three-report rendering",
                "Available reports",
                "Parser failures",
                "Failure rate",
                "Complete / 1,024 layouts",
            ],
            rr,
        )
    )
    fallback = sum(r["missing_hosted"] for r in parse if r["style"] == "mixed_complete")
    add(
        f"The primary mixed test contained {fallback} requested hosted report slots without a verified rendering. Where needed the registered local sensitivity used a held-out template. The complete-case scores appear separately. A verified paraphrase could still fail the independently fixed deployed parser. Any such observation was marked missing. The detailed table distinguishes parser failure from missing hosted data."
    )
    add(
        "The generated notes had to preserve exact compass and provenance tokens and unambiguous signed times. The language results therefore apply to checked instrument reports. They leave open how well a classifier or explorer would understand a teammate making a correction, expressing doubt, or using unfamiliar vocabulary."
    )
    add(
        table(
            [
                "Explorer/classifier",
                "Primary mixed",
                "Hosted-complete primary",
                "Structured",
                "Train forms",
                "Held families",
                "Hosted",
            ],
            [
                [
                    n,
                    *(
                        pct(metric_group(fam, n, style=s))
                        for s in ("mixed", "mixed_complete", "structured", "train", "held", "hosted")
                    ),
                ]
                for n in ("local", "pooled", method)
            ],
        )
    )
    paired_language = rows("matched-phrasing")
    matched_rows = []
    for arm_name in ("local", "pooled", method):
        matching = [r for r in paired_language if r["family"] == fam and r["method"] == arm_name]
        n = sum(r["n"] for r in matching)
        matched_rows.append(
            [
                arm_name,
                n // 5,
                pct(sum(r["structured"] for r in matching) / n),
                pct(sum(r["hosted"] for r in matching) / n),
                sum(r["rescued"] for r in matching) / 5,
                sum(r["broken"] for r in matching) / 5,
            ]
        )
    add(
        "The following comparison keeps the layout, sensor facts, checkpoint and authorized dock fixed. It includes only cases with all three fact-verified hosted notes. The last two columns average paired changes over the five seeds. [All paired phrasing counts](matched-phrasing.jsonl.gz)"
    )
    add(table(["Arm", "Matched layouts", "Structured correct", "Hosted correct", "Rescued", "Broken"], matched_rows))
    add("## Federation on the simulated clock")
    add(
        "One job comprised five local minibatches of 32. Speeds A–D were 1, 0.7, 0.4 and 0.25 jobs per time unit. D could compute offline and waited to pull or upload during [14,20) of each 20-unit period. Synchronous arms waited for all four. FedBuff published buffers of two or three with staleness weights 1/√(1+τ). Each run finished 32 jobs per client, 640 minibatch steps in total, under the same 320-unit cap. Faster clients could contribute earlier. The four equal quotas made the slowest client determine the final training completion time."
    )
    add("![Federation accuracy against time, steps and bytes](federation-dynamics.png)")
    add("![Slow-client transfer accuracy](slow-client.png)")
    rr = []
    for a in lock["arms"]:
        if a["family"] != fam or a["conf"][0] in ("local", "pooled"):
            continue
        vs = [v for v in curves if v["family"] == fam and v["tag"] == a["tag"]]
        v = vs[0]
        u = [i for i in uploads if i["family"] == fam and i["tag"] == a["tag"] and i["seed"] == v["seed"]]
        sizes = sorted({i["bytes"] for i in u})
        roundsizes = np.diff([x["bytes"] for x in v["curve"]])
        finalacc = mean(
            sum(k[1] for k in i["curve"][-1]["test"].values()) / 352
            for i in test_curves
            if i["family"] == fam and i["tag"] == a["tag"]
        )
        rr.append(
            [
                a["method"],
                v["curve"][-1]["time"],
                pct(finalacc),
                "/".join(map(str, sizes)),
                f"{min(roundsizes):,}–{max(roundsizes):,}",
                f"{v['total_upload']:,}",
                max(i["tau"] for i in u),
            ]
        )
    add(
        table(
            [
                "Selected settings per arm",
                "Final publish",
                "Other-cell test at cap",
                "Bytes/upload",
                "Bytes/publish",
                "Total uploads, bytes",
                "Max τ",
            ],
            rr,
        )
    )
    add(
        "Pooled fits imported compressed, raw cluster training shards into a central trainer. Local fits transferred zero training bytes. Federated clients exchanged FP32 shared parameter deltas; SCAFFOLD also exchanged control variates. The local personalized bias stayed in its cluster. Upload counts report application payloads. Control plans, downloads and scalar validation summaries are separate. Cross-deployment metrics are computed at the owner using deterministic replicas of the public test scenarios; private heads are absent from the upload ledger. The clock and clients were simulated on one PC. [Per-upload bytes, hashes and staleness](upload-ledger.jsonl.gz) · [Held-out curves](test-trajectories.jsonl.gz) · [Validation trajectories and pooled bytes](validation-trajectories.jsonl.gz)"
    )
    pooled_bytes = next(r["raw_pooled_bytes"] for r in curves if r["conf"][0] == "pooled")
    add(
        f"Each pooled fit imported {pooled_bytes:,} compressed bytes. The local and federated arms each imported zero raw bytes from peers. See the [staleness distribution per cluster](classifier-tables.md) for all asynchronous settings."
    )
    add("## Delivery and version lag")
    rr = []

    def grow(label, gr, nseed):
        return [
            label,
            f"{sum(r['delivered'] for r in gr) / nseed:.1f}/1,024",
            f"{sum(r['broken'] for r in gr) / nseed:.1f}",
            f"{sum(r['rescued'] for r in gr) / nseed:.1f}",
            f"{sum(r['ticks'] for r in gr) / sum(r['n'] for r in gr):.1f}",
            f"{sum(r['mission_radio_bytes'] for r in gr) / sum(r['n'] for r in gr):.1f}",
            f"{sum(r['evidence_utf8_bytes'] for r in gr) / sum(r['n'] for r in gr):.1f}",
            f"{sum(r['total_bytes'] for r in gr) / sum(r['n'] for r in gr):.1f}",
        ]

    for m in ("frozen_v3", "bayes"):
        rr.append(grow(m, [r for r in reference if r["method"] == m], 1))
    for arm in lock["arms"]:
        rr.append(
            grow(
                arm["family"] + " " + arm["method"],
                [r for r in grid if (r["family"], r["method"]) == (arm["family"], arm["method"])],
                5,
            )
        )
    add(
        "Each classifier drove the departure reply on 1,024 independent grid layouts. The unchanged v3 explorer generated the common first packet. The frozen v3 delivery reference also used its original timestamp-directed prompt after reacquisition. The abstract v3 grid scored movement, marker noise, release at the true dock and settlement by the deadline. Early or correct replies alone did not earn delivery. Broken and rescued count paired changes from that frozen v3 reference. Classifier rows are means across five seeds."
    )
    add(get("transport-decision")["description"])
    add(
        "The measured supplementary payload includes a three-byte UTF-8 envelope on every report: two digits for the public condition-cell ID and a separator. Packet receipts record the body length, envelope length and full packet hash. Transport headers beyond these application frames are excluded."
    )
    add(
        table(
            [
                "Arm",
                "Deliveries",
                "Broken",
                "Rescued",
                "Mean terminal tick",
                "Mission bytes",
                "Evidence bytes",
                "Total bytes",
            ],
            rr,
        )
    )
    add(
        table(
            ["Versions behind", "Serving version", "Other-cell accuracy", "Grid deliveries, mean /1,024"],
            [
                [
                    lag,
                    final["version"] - lag,
                    pct(
                        sum(r["correct"] for r in lags if r["lag"] == lag)
                        / sum(r["n"] for r in lags if r["lag"] == lag)
                    ),
                    f"{sum(r['delivered'] for r in deliverylag if r['lag'] == lag) / 5:.1f}",
                ]
                for lag in (0, 1, 2, 4)
            ],
        )
    )
    add("## Regressions, runtime and reproducibility")
    add(
        f"The unchanged C-F0-s3 radio scored {regression['roles']['scout']['accepted']}/32 scout and {regression['roles']['explorer']['accepted']}/128 explorer decisions against the archived accepted actions. Replaying the original ordinary-mission panel through the locked grid scorer gave {regression['ordinary_delivery']['delivered']}/384 against the prior 378/384. The classifier interface consumes the new condition-bearing packets. The archived text-prompt regression applies to the LLM. [Radio checks](regression.json) · [Grid receipts](grid-outcomes.jsonl.gz)"
    )
    add(
        f"Grid-reference and regression forwards used {(radio['cuda_seconds'] + regression['additional_cuda_seconds']) / 60:.2f} CUDA minutes on {radio['gpu']}. Process wall time including startup was {(radio['wall_seconds'] + regression['wall_seconds']) / 60:.2f} minutes. The classifier study trained only CPU models. All measured funding and compute for any follow-on must be counted separately."
    )
    add(
        "Reproduction uses Python modules under `swarm_telepathy.trust_v1`. Run `roster`, `world`, and `reweight` for layouts, observations and the prior-trace reanalysis. Run `fit` and `selection` for the CPU sweeps. The cached hosted-call evidence allows a replay of the held-out language condition. Run `scoring` and `dynamics` for the held-out classifier gate and learning curves and `grid` for the grid scorer. `legacy_radio` and `regression` require the hash-pinned local Qwen environment. Generate figures with `figures` and tables with `report`. The [checksum manifest](MANIFEST.sha256) covers the evidence and report."
    )
    write_md("README.md", sections)
    fields = ("family", "method", "cluster", "stratum", "style")
    summ = []
    for k, gr in collect(scores, fields).items():
        res = dict(zip(fields, k, strict=True))
        res["n_cases"] = gr[0]["n"]
        for col in (
            "correct",
            "bayes_correct",
            "oracle_gap",
            "ece",
            "brier",
            "auc",
            "confidence",
            "posterior_squared_distance",
            "bayes_probability_of_choice",
        ):
            ns = [r[col] for r in gr if r.get(col) is not None]
            res[col] = round(mean(ns), 7) if ns else ""
        summ.append(res)
    export_csv("classifier-by-cluster.csv", summ)
    app = [
        "# Classifier matrices and evaluation details",
        "Rows identify the training cluster or private head owner. Columns identify the test cluster. Each entry is mean correct-dock percentage across five seeds on 256 test layouts. Shared-model rows repeat because clients receive the same published model. Per-split matrices are in the [machine-readable tables](cross-deployment.jsonl.gz).",
    ]
    for a in lock["arms"]:
        gr = [v for v in cross if (v["family"], v["method"]) == (a["family"], a["method"])]
        mat = [
            [
                mean(r["all"][0] / r["all"][1] for r in gr if r["source"] == source and r["cluster"] == dest)
                for dest in CLUSTERS
            ]
            for source in CLUSTERS
        ]
        app.append("## " + a["family"] + " · " + a["method"])
        app.append(
            table(
                ["Owner / test", *CLUSTERS],
                [[s, *(pct(v) for v in row)] for s, row in zip(CLUSTERS, mat, strict=True)],
            )
        )
        app.append(
            f"Diagonal {pct(mean(mat[i][i] for i in range(4)))}. Off-diagonal {pct(mean(mat[i][j] for i in range(4) for j in range(4) if j != i))}."
        )
    app.append("## Asynchronous upload staleness")
    agg = collect(
        [
            r
            for r in uploads
            if r["tag"].startswith("buff") and r["seed"] == P["seeds"]["classifiers"][0] and r["family"] == fam
        ],
        ("tag", "cluster"),
    )
    app.append(
        table(
            ["Configuration", "Client", "τ and upload count"],
            [
                [t, c, ", ".join(f"{tau} ({n})" for tau, n in sorted(Counter(v["tau"] for v in g).items()))]
                for (t, c), g in agg.items()
            ],
        )
    )
    app.append(
        "The scheduler is deterministic across seeds and classifier families. The complete upload ledger includes every seed and hyperparameter combination. [Every cluster and phrasing](classifier-by-cluster.csv) · [All per-seed ECE bins, Brier scores and AUROCs](classifier-metrics.jsonl.gz)"
    )
    write_md("classifier-tables.md", app)


if __name__ == "__main__":
    run()
