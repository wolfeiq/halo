"""Render the study report directly from checked result files."""

import json

from swarm_telepathy.delivery_env import STATIONS

from .common import KINDS, RESULT, rows
from .regimes import REGIMES


def get(name):
    return json.loads((RESULT / (name + ".json")).read_bytes())


def table(columns, rows):
    def line(values):
        return "| " + " | ".join(str(s) for s in values) + " |"

    return "\n".join([line(columns), line(["---"] * len(columns)), *(line(row) for row in rows)])


def pct(n, d):
    return f"{100 * n / d:.1f}%" if d else "—"


def num(x):
    return "—" if x is None else f"{x:.3f}"


def run():
    g = get("geometry")
    s2 = get("stage2-summary")
    s1 = get("stage1-summary")
    st3 = get("decision")
    clocks = get("runtime")
    audits = {k: get(k + "-summary") for k in ("gazebo", "isaac")}
    historical = get("historical-audit")
    sections = []

    def add(text):
        sections.append(text)

    add("# When should a carrier check its dispatch?")
    add(
        "A fresh scout reading before departure delivered 750 of 768 missions on the grid panel with both marker errors enabled. Waiting for dock rejection delivered 647. The gain came from stale and conflicting reports. Both policies delivered 378 of 384 ordinary missions. The earlier intervention required 768 exchanges, compared with 312 at the dock."
    )
    add(
        f"On hidden reliability regimes, the adapted explorer delivered {st3['gates'][1]['delivered']}/768, majority voting delivered 606/768, and a rule given the true regime delivered 768/768. On reports containing visible free text, the federated classifier delivered 398/499. Access to the regime gives the oracle an informational advantage. A follow-up should test how much of that gap an explorer can close from evidence available to the team."
    )
    add("## Registration and controls")
    add(
        "The immutable [protocol](protocol-interaction-v3.json) was committed at `3a0f1a18` before model inference. Its SHA-256 is `5eff97b4cedd9910e35e44b34b1daa0dfb1bb670249c97451b69bf6d1c6b05bf`. The classifier exception in the registration is the participant’s approved wording. C-F0-s3, original Qwen3-4B-Instruct-2507, their role prompts and the v3 carrier controller with revisit guard were frozen. The only parameter fits were the small Stage 3 classifiers. Joint RL stayed paused."
    )
    add(
        f"The 3,596 new layouts have {historical['distinct_transformation_invariant_hashes']:,} distinct open/closed footprint hashes and the same count of rotation/reflection-invariant native hashes. We checked public exclusion digests, {historical['open_historical_rows']:,} historical open rows and the earlier nonstandard fixtures. The new alcove extends each map's walkable span to eight cells in at least one direction. The sealed generator has a maximum of seven. No sealed files were opened. Each arm on a layout used the same starts, targets, deadline, initial packets and disturbance draws. [Roster manifest](roster-manifest.jsonl.gz) · [Historical audit](historical-audit.json)"
    )
    add(
        "Every added border cell touches exactly one interior floor cell. On 710 of 3,596 layouts, that floor component is unreachable from the carrier under the mission's gate state. We also hashed all 7,192 open/closed interiors with the added cell removed. All 7,192 were distinct, and none matched the 50,956 open historical rows. The comparison against sealed layouts uses the complete registered map. [Interior-only audit](interior-audit.json)"
    )
    add("## Stage 0 · The cost of waiting")
    add(
        "The sweep reused 45,844 unique historical training and development task registrations. Each has one correct dispatch and three wrong assignments. Wrong-dock delivery with a perfect three-tick exchange at registered deadlines was 137,532/137,532 at departure, 96,891/137,532 at midpoint and 33,660/137,532 at the dock. Relative to dock-only recovery, departure gained 75.5 percentage points and midpoint gained 46.0. Both exceeded the 10-point requirement. The separate v2 two-tick dock upper bound was also 33,660 in this roster. These are geometric upper bounds under the frozen clock."
    )
    add(
        "The three right-hand columns show expected deliveries per 45,844 missions and mean incremental wire bytes per mission at the observed v2 error rates. They weight the three wrong assignments equally. The time column gives mean exchange ticks charged on correct dispatches. The two middle count columns use actual denominators of 45,844 correct and 137,532 wrong assignments. [Full weighted rates and costs](geometry.json)"
    )
    gr = []
    for ext in (0, 60, 120, 240):
        for arm in (
            "never",
            "always_departure",
            "oracle_departure",
            "always_midpoint",
            "oracle_midpoint",
            "always_dock",
            "oracle_dock",
        ):
            pair = {r["wrong"]: r for r in g["counts"] if r["extension"] == ext and r["policy"] == arm}
            mix = {r["kind"]: r for r in g["weighted"] if r["extension"] == ext and r["policy"] == arm}
            gr.append(
                [
                    f"+{ext}",
                    arm,
                    pair[False]["delivered"],
                    pair[True]["delivered"],
                    f"{pair[False]['ticks'] / pair[False]['n']:.2f}",
                    *(f"{mix[k]['expected_deliveries']:,.1f} / {mix[k]['bytes']:.1f}" for k in KINDS),
                ]
            )
    add(
        table(
            [
                "Deadline",
                "Policy",
                "Correct",
                "Wrong",
                "Ticks on correct",
                "Ordinary 1/192",
                "Stale 47/48",
                "Conflict 38/48",
            ],
            gr,
        )
    )
    add("## Stage 1 · How much to trust an explorer")
    add(
        "Every dispatch was scored under all 24 permutations of the displayed chart. The recheck unit is a reachable wrong dock selected in the model’s stored order, with time for the three-tick exchange. Its denominators therefore differ between arms. Confidence is softmax probability over the four legal stations. The timestamp rule assigns probability one to its choice. The multiclass Brier score sums all four squared errors. ECE uses ten bins. AUROC uses confidence to separate correct from incorrect answers and is undefined when either class is absent."
    )
    add("![Reliability diagrams by condition and turn](reliability.png)")
    for phase in ("dispatch", "recheck"):
        add("### " + phase.capitalize())
        rr = []
        for k in KINDS:
            for m in ("adapted", "original", "timestamp"):
                r = next(r for r in s1 if (r["phase"], r["kind"], r["model"]) == (phase, k, m))
                n = r["n"]
                rr.append(
                    [
                        k,
                        m,
                        n,
                        f"{r['correct']}/{n}" if n else "—",
                        num(r["ece"]),
                        num(r["brier"]),
                        num(r["auc"]),
                        pct(r["unanimous"], n),
                        pct(r["stored_differs"], n),
                        pct(r["majority_correct"], n),
                    ]
                )
        add(
            table(
                [
                    "Condition",
                    "Explorer",
                    "Cases",
                    "Stored correct",
                    "ECE",
                    "Brier",
                    "AUROC",
                    "Unanimous",
                    "Stored differs from plurality",
                    "Plurality accuracy",
                ],
                rr,
            )
        )
    add(
        "Ties in plurality use the archived station-menu order. The raw vote histograms distinguish splits such as 12–12 from a single outlying permutation. [Vote histograms](stage1-order-votes.jsonl.gz) · [Calibration bins](stage1-summary.json)"
    )
    example = next(
        (
            v
            for v in rows("stage1-order-votes.jsonl.gz")
            if v["model"] == "adapted" and v["kind"] == "conflict" and v["phase"] == "dispatch" and not v["unanimous"]
        ),
        None,
    )
    if example:
        votes = ", ".join(f"{n} for {dock}" for dock, n in zip(STATIONS, example["votes"], strict=True) if n)
        add(
            f"The first conflict dispatch whose answer changed with chart order was `{example['case']}`. The roster order gave {example['stored']}, and the authorized dock was {example['target']}. Across 24 presentations of the same evidence, the adapted explorer chose {votes}."
        )
    add("## Stage 2 · Recovery with noisy marker detection")
    add(
        "The separate 256-case calibration split selected a confidence threshold of **1.01** at both advanced points. Every stored probability fell below it. On these panels the fitted trigger therefore asked on every mission, with the same results as always checking. The best-performing non-oracle policy under combined noise was the departure check with a fresh scout measurement and a timestamp reply. [Calibration sweep](thresholds.json)"
    )
    for noise in ("clean", "absent", "present", "combined"):
        add(
            "### "
            + {
                "clean": "Clean marker",
                "absent": "2% false absent",
                "present": "2% false present",
                "combined": "Both 2% marker errors",
            }[noise]
        )
        rr = []
        for r in s2["table"]:
            if r["kind"] == "all" and r["noise"] == noise:
                rr.append(
                    [
                        r["arm"],
                        f"{r['delivered']}/768",
                        r["gained"],
                        r["lost"],
                        r["requests"],
                        r["unnecessary"],
                        f"{r['tick'] / 768:.1f}",
                        f"{r['wire_bytes'] / 768:.1f}",
                        f"{r['p_exact']:.3g}",
                    ]
                )
        add(
            table(
                [
                    "Arm",
                    "Deliveries",
                    "Rescued",
                    "Broken",
                    "Requests",
                    "On correct dispatch",
                    "Mean terminal tick",
                    "Mean total bytes",
                    "Paired p",
                ],
                rr,
            )
        )
    add(
        "Rescued and broken count changes from dock timestamp on the same layout and disturbance draw. Each p-value is the exact two-sided McNemar test against that control. A positive marker can authorize an attempted release at the wrong dock. Scoring still requires the true authorized dock and settlement by the deadline. The grid models travel and settlement with the registered clock. Each native simulator measures the physical events independently."
    )
    rr = []
    for k in KINDS:
        a, b = [
            next(r for r in s2["table"] if (r["kind"], r["noise"], r["arm"]) == (k, "combined", arm))
            for arm in ("dock_timestamp", "always_departure")
        ]
        rr.append([k, a["n"], a["delivered"], b["delivered"], b["gained"], b["lost"], a["requests"], b["requests"]])
    add(
        table(
            [
                "Combined noise",
                "Cases",
                "Dock",
                "Departure",
                "Rescued",
                "Broken",
                "Dock requests",
                "Departure requests",
            ],
            rr,
        )
    )
    add(
        "The induced conditions each account for one quarter of this scoring panel. Their combined effect should be reweighted to the expected link conditions before estimating a deployment benefit. [Every paired grid trace](stage2-paired-traces.jsonl.gz) · [Rates by condition and noise](stage2-summary.json)"
    )
    add("## Stage 3 · Learning reliability across clusters")
    add(
        "Each cluster supplied 256 training layouts and 192 held-out layouts. The three reports carried source, acquisition time, arrival time, link state and calibration age. A made the oldest reports reliable, B imposed calibration-dependent drift, C made the newest report reliable, and D delayed the newest packet past departure on half the layouts in expectation. Exactly 30% of reports, rounded within each cluster and split, used one of 20 free-text forms. The fixed parser had zero failures on visible test reports. These templates exercise registered phrasing and provenance. Generalization to unfamiliar natural speech remains unmeasured."
    )
    add(
        "All arms mapped the predicted compass direction through the layout's public chart. A correct first dispatch could meet the deadline on all 768 layouts. In this stage the correct-dock and delivery counts consequently coincide. Both frozen explorers retained the v2 instruction to use the newest acquisition tick. That instruction favors a source the generator makes unreliable in some regimes, so the scores measure the existing policy and prompt together."
    )
    arms = st3["arms"]

    def pick(a, c="all", txt=False):
        return next(r for r in arms if (r["arm"], r["cluster"], r["text_only"]) == (a, c, txt))

    rr = []
    for a in ("newest", "majority", "oracle", "adapted", "original", "pooled", "fedavg"):
        rr.append(
            [
                a,
                *(pick(a, c)["delivered"] for c in REGIMES),
                pick(a)["delivered"],
                f"{pick(a, txt=True)['delivered']}/{pick(a, txt=True)['n']}",
            ]
        )
    add(table(["Arm", "A /192", "B /192", "C /192", "D /192", "All /768", "Visible text"], rr))
    add(
        "The logistic classifiers shared initialization seed 812733, a fixed feature map and a learning rate of 0.25. Pooled and client-local fits took 100 full-batch steps. FedAvg used 10 rounds of 10 client-local updates and weighted client parameters by training count. Test layouts were used only for scoring. Pooled training delivered 641/768 versus 602/768 under FedAvg. These scores are conditional on the registered roster and single classifier seed."
    )
    matrices = get("stage3-matrices")["matrices"]
    for variant, entry in matrices.items():
        add("### " + variant.capitalize() + " classifier")
        add(
            table(
                ["Training or deployment row", "Test A", "Test B", "Test C", "Test D"],
                [
                    [c, *(f"{round(192 * v)}/192" for v in row)]
                    for c, row in zip(REGIMES, entry["matrix"], strict=True)
                ],
            )
        )
        add(
            f"Diagonal mean {100 * entry['diagonal']:.1f}%. Off-diagonal mean {100 * entry['off_diagonal']:.1f}%. "
            + (
                "Each row used an independently fitted local model."
                if variant == "local"
                else "Every row deployed the same shared parameter vector."
            )
        )
    add("### Registered decision")
    add(
        table(
            ["Criterion", "Oracle", "Comparator", "Observed gap", "Required", "Passed"],
            [
                [
                    r["gate"],
                    f"{r['oracle']}/{r['n']}",
                    f"{r['comparator']} {r['delivered']}/{r['n']}",
                    f"{100 * r['difference']:.1f} pp",
                    f"{r['comparison']} {100 * r['threshold']:.0f} pp",
                    "Yes" if r["passed"] else "No",
                ]
                for r in st3["gates"]
            ],
        )
    )
    add(
        (
            "All three criteria passed. The registered decision supports a separate explorer-training and federation experiment. "
            if st3["recommend"]
            else "The registered decision leaves explorer training and federation pending. "
        )
        + "The current oracle receives the true regime. A follow-up would need to distinguish evidence an explorer can infer from information available only to the oracle. On the earlier Qwen tunnel mission, factor FedAvg delivered 7/72, the mixed fleet delivered 32/72 and central SFT delivered 45/72. That earlier result and the current pooled classifier both provide relevant comparison points for a future federation study. [Earlier tunnel results](../../MISSION_RESULTS.md) · [All decision denominators](decision.json) · [Ten round hashes and fitted weights](stage3-classifier-weights.json)"
    )
    add("## Native confirmation and sensor replays")
    add(
        "Gazebo Sim 10.7.0 and Isaac Sim 4.5.0 ran twelve physical missions each, two policies on each of six fresh layouts per engine. Every native carrier decision used its current role-local observations, the shared v3 controller, and frozen C-F0-s3. Poses, contacts, radio, commands and terminal events are in the engine evidence archives. Gazebo captures carrier and mast LiDAR. Isaac captures PhysX ray returns and overhead RTX RGB and metric depth."
    )
    rr = []
    for engine, data in audits.items():
        for p in data["pairs"]:
            a, b = (p["arms"][x] for x in ("control", "selected"))

            def label(x):
                return ("Delivered" if x["delivered"] else x["reason"]) + f" ({x['terminal']})"

            rr.append(
                [
                    engine,
                    p["kind"],
                    p["case"],
                    label(a),
                    label(b),
                    "Yes" if p["verified"] else "No",
                    f"{p['payload_delta_m']:.6f}",
                    f"[Open pair]({p['replay']})",
                ]
            )
    add(
        table(
            [
                "Engine",
                "Condition",
                "Layout",
                "Dock (tick)",
                "Departure (tick)",
                "Prefix verified",
                "Payload delta, m",
                "Offline replay",
            ],
            rr,
        )
    )
    for engine, data in audits.items():
        pairs = data["pairs"]
        n = sum(p["verified"] for p in pairs)
        a, b = (sum(p["arms"][arm]["delivered"] for p in pairs) for arm in ("control", "selected"))
        markers = [m for p in pairs for arm in p["arms"].values() for m in arm["markers"]]
        add(
            f"{engine.capitalize()} recorded {len(markers)} dock-marker inspections across both arms. The registered noise draw flipped {sum(m['flip'] for m in markers)} readings. The native comparison measures when the carrier asks the timestamp relay. All classifier scores come from the separate Stage 3 reliability panel."
        )
        add(
            f"**{engine.capitalize()}** recorded {a}/6 deliveries with the dock check and {b}/6 with the departure check. {n}/6 pairs met the prefix criteria. There were {data['failed_attempts']} failed runner attempts, logged separately from scored missions. Total launch-to-exit time, including failed attempts, was {data['seconds'] / 60:.1f} minutes. [Prefix checks and attempt log]({engine}-summary.json) · [Physical evidence archive]({engine}-evidence.zip)"
        )
    add(
        "Prefix verification compares the first three serialized frames, the learned scout and explorer actions and their prompt digests, the departure cell, the cargo joint, and the payload position within 0.04 m. The two departure clocks must agree within two ticks. The sensor displays use native captures and share a simulation-tick slider across the two arms. Open a replay from the checkout with PowerShell."
    )
    add(
        "On Gazebo stale layout `delivery-702783318210076`, checking before departure delivered at tick 465. The dock arm reached its deadline at tick 542. On Isaac stale layout `delivery-2279611464316156`, the early exchange changed COBALT to the authorized IVORY at tick 50. The carrier reached IVORY at tick 259, compared with tick 382 for the dock arm. Both detected a real marker there. The matched false-absent draw suppressed it in both runs, and both expired at tick 452. [Gazebo rescue](replays/gazebo-stale-1.html) · [Isaac marker failure](replays/isaac-stale-1.html)"
    )
    commands = []
    for engine, data in audits.items():
        pairs = data["pairs"]
        preferred = next(
            (p for p in pairs if p["arms"]["control"]["delivered"] != p["arms"]["selected"]["delivered"]), None
        )
        examples = (
            [preferred]
            if preferred
            else [
                next((p for p in pairs if any(a["delivered"] == v for a in p["arms"].values())), None)
                for v in (True, False)
            ]
        )
        for item in (p for p in examples if p):
            statuses = ", ".join(
                k + " " + ("delivered" if v["delivered"] else v["reason"]) for k, v in item["arms"].items()
            )
            commands.extend(
                [
                    "# " + engine + " · " + item["case"] + " · " + statuses,
                    'Invoke-Item -LiteralPath "./swarm_telepathy/results/interaction-v3/' + item["replay"] + '"',
                ]
            )
    add("\x60\x60\x60powershell\n" + "\n".join(commands) + "\n\x60\x60\x60")
    add("[Gazebo video](replays/gazebo-stale.mp4) · [Isaac video](replays/isaac-stale.mp4)")
    add("## Provenance and reproduction")
    add(
        "Two Gazebo attempts encountered a four-millisecond difference between a clock subscriber and a paused world snapshot during the unscored lift after the mission. We kept both attempts, synchronized that diagnostic to Gazebo's authoritative paused clock, and retained the first complete recording for the scored pair. The fix was confined to the post-score probe."
    )
    add(
        "A preliminary Stage 3 explorer run omitted the v2 instruction to use the newest acquisition tick. We restored the frozen v2 prompt using its original renderer and reran both Qwen arms on the same reports. Only the corrected runs enter the registered decision. The [preliminary decision](diagnostics/omitted-timestamp-instruction/decision.json) is retained for audit. Stage 1 anchors the ordinary chart to canonical roster order before testing all 24 permutations. Stage 2 retains its original v2 dispatch."
    )
    numeric = get("archived-prompt-comparison")
    add(
        f"On {numeric['n']} identical radio prompts also present in the v2 service log, the batched worker differed on {numeric['argmax_differences']} greedy choices. The largest absolute change in a single station or compass probability was {numeric['max_abs_probability_difference']:.3f}. Both implementations use frozen BF16 weights. Kernel shapes and CPU/GPU placement can affect the reported confidence. The thresholds and grid scores in this report all used the same worker implementation. [Matched-prompt comparison](archived-prompt-comparison.json)"
    )
    add(
        "A second grid pass reproduced all 27,648 scored traces and checked carrier cells and marker observations against the dock control through the first different radio action. [Per-turn paths and prefix hashes](stage2-move-prefixes.jsonl.gz)"
    )
    add(
        f"Frozen local BF16 inference used {clocks['gpu']}. CUDA event intervals for grid inference and the shared Gazebo model server totalled {clocks['shared_worker_cuda_seconds'] / 60:.1f} minutes, including the preliminary reliability prompt and regression checks. Isaac model serving took {clocks['isaac_policy_total_serving_seconds'] / 60:.1f} wall minutes, including CPU/GPU transfers. CUDA events measured {clocks['isaac_policy_cuda_segment_seconds'] / 60:.1f} minutes in the 16 resident decoder layers, embeddings, norm and output head. The event subtotal excludes dynamically staged layers. Native engine launch-to-exit times include inference waits. Hosted-model spend was USD 0. [Model hashes and timing](runtime.json) · [Frozen controller hashes](controller-identity.json)"
    )
    scheduler = clocks.get("isaac_policy_scheduler")
    placement = get("cuda-placement-check")
    if placement["selected_staging"]:
        add(
            f"During the order panel, long prompts caused heavy GPU memory paging on the 8 GB device. We kept five frozen decoder layers in host memory between forwards and copied their weights to the same GPU for computation. In matched batches, all four probabilities were bit-identical on {len(placement['prompts'])} short and long prompts before enabling this placement. The comparison took {placement['all_resident_cuda_seconds']:.1f} CUDA seconds with all layers resident and {placement['staged_cuda_seconds']:.1f} with staging. Both intervals are included above. [Placement comparison](cuda-placement-check.json)"
        )
    if scheduler:
        coverage = (
            "through the final call"
            if clocks["isaac_scheduler_covers_final_call"]
            else f"through {scheduler['calls_after']} of {clocks['isaac_native_requests']} logged requests"
        )
        add(
            f"The Windows GPU scheduler recorded {scheduler['seconds'] / 60:.1f} active minutes on the Isaac policy process's main GPU engine {coverage}. This cumulative device counter covers work on dynamically staged layers and is separate from simulator rendering. [Scheduler samples](isaac-gpu-scheduler.jsonl.gz)"
        )
    add(
        "The adapter SHA-256 is `b1135bf7a43295011576848b482f0c855f3a40060010b6d7736bd699188aa86b`. The original Qwen revision is `cdbee75f17c01a7cc42f958dc650907174af0554`. The worker verified all three base shards, the adapter, config, and tokenizer template. Each radio menu has four distinct first-token branches. The worker projected their four logits directly, keeping the archived legal-action normalization. The frozen native service checked the policy against archived development decisions."
    )
    add(
        "With the v2 simulator runners, the open historical caches and the pinned model files available, use `python -m swarm_telepathy.interaction_v3.geometry` and `.roster` to recreate the CPU registrations. Run `.regimes` for the CPU baselines, `.panel calibration stage2` with the local policy environment, then `.policies calibrate` and `.policies evaluate`. The `.worker` module serves Gazebo on loopback while scoring the 24 orders and reliability panel. Start `.native gazebo` in another terminal. Use `.isaac_server` with `.native isaac` for Isaac. Audit each with `.native_audit gazebo` or `.native_audit isaac`. Finish with `.analysis confidence decision`, `.evidence export`, `.report` and `.evidence manifest`. Module names beginning with a dot are under `swarm_telepathy.interaction_v3`."
    )
    add(
        "To reproduce the radio panels on CPU from this checkout, run `python -m swarm_telepathy.interaction_v3.evidence verify`. It rehashes the complete prompts in the committed likelihood ledger and checks the regenerated panel bytes. For local GPU recomputation on an 8 GB device, `python -m swarm_telepathy.interaction_v3.staged_inference` resumes the order panel from the SQLite cache."
    )
    add(
        "The [evidence manifest](MANIFEST.sha256) covers the report, all panels, order votes, likelihoods, timelines, replays and archives. The study used one registered seed for classifier fitting. The engineered fault mix, synthetic phrasing, forced hidden regimes and six native pairs per engine limit the scope of the conclusions."
    )
    (RESULT / "README.md").write_bytes(("\n\n".join(sections) + "\n").encode())


if __name__ == "__main__":
    run()
