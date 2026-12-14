"""Generate the immutable prospective trust study design without fitting or inference."""

import hashlib
import itertools
import json
from pathlib import Path

from swarm_telepathy.unaided_registration import write_once

RESULT = Path(__file__).resolve().parents[1] / "results/trust-v1"
FACTORS = [
    ["clear", "degraded", "recovered-after-outage"],
    ["0-20", "21-80", "81-120"],
    ["fresh", "aging", "stale"],
    ["direct", "relayed"],
]
CELLS = list(itertools.product(*FACTORS))
ORDER = sorted(range(54), key=lambda x: hashlib.sha256(f"trust-v1/cell/{x}".encode()).digest())
HELD = ORDER[:6]
RING = ORDER[6:]
ASSIGN = {c: sorted(RING[(12 * j + i) % 48] for i in range(30)) for j, c in enumerate("ABCD")}
# All styles express the same shuffled field clauses. These 30 fixed sentence structures share no layout inputs.
TRAIN_FORMS = [
    "{s} sent {d}. {f}.",
    "From {s} I heard {d}. {f}.",
    "{d} was measured by {s}. {f}.",
    "{f}. The {s} bearing is {d}.",
    "Report by {s}: {d}. {f}.",
    "At {s} the instrument read {d}; {f}.",
    "{f}; {s} logged {d}.",
    "A reading of {d} came from {s}. {f}.",
    "{s} to relay: {d}; {f}.",
    "Monitor entry for {s}: {d}. {f}.",
    "Bearing {d}, courtesy of {s}. {f}.",
    "{s} checked in with {d}. {f}.",
    "{f}. Source {s} says {d}.",
    "{s} measured the sector as {d}. {f}.",
    "{d} is the bearing in the {s} report. {f}.",
    "{f}. Reading at {s}: {d}.",
    "Packet from {s} carries {d}; {f}.",
    "{s} saw the marker at {d}. {f}.",
    "{s} returned {d}. {f}.",
    "Received from {s}: sector {d}. {f}.",
]
HELD_FORMS = [
    "The log opens with {f}. Its last entry attributes {d} to {s}.",
    "Asked which way, {s} answered {d}. The transmission details read {f}.",
    "Given {f}, the bearing attributed to {s} was {d}.",
    "Who supplied the {d} observation? {s} did. Transcription: {f}.",
    "The relay recorded two things: {f}, and a {d} return signed {s}.",
    "Transcriber's note ({f}): the sector in {s}'s observation was {d}.",
    "Taking the source and bearing together gives {s} / {d}; the attached metadata reads {f}.",
    "{f} accompanies the logbook entry in which {s} put the sector at {d}.",
    "The station log associates {d} with {s}, under the following conditions: {f}.",
    "Audit entry: {f}. The observed sector was {d}; credit the reading to {s}.",
]


def run():
    assert len(set.union(*(set(v) for v in ASSIGN.values()))) == 48
    spec = {
        "study": "trust-v1",
        "parent": "4e4103964b32504ab4e05ce6d1816ed55f7fccb0",
        "freeze": {
            "adapter": "b1135bf7a43295011576848b482f0c855f3a40060010b6d7736bd699188aa86b",
            "base": "cdbee75f17c01a7cc42f958dc650907174af0554",
            "frozen": ["scout", "carrier", "v3 route controller", "revisit guard", "native scoring"],
            "explorer": "Only Stage 3 if gated. role_to_adapter selects a separate explorer. Joint RL off. Blind rosters sealed.",
        },
        "seeds": {
            "layout": "trust-v1/layout",
            "world": "trust-v1/report",
            "representation": "trust-v1/style",
            "sampler": "trust-v1/batch",
            "classifiers": [7201, 7202, 7203, 7204, 7205],
            "llm": [7101, 7102, 7103],
            "sign_flip": 709261,
            "tree_bank": 3851,
        },
        "stage0": {
            "archive": "interaction-v3 Stage 2 combined-noise matched traces",
            "ordinary_error": 1 / 192,
            "stale_mass": [0, 0.01, 0.05, 0.10],
            "conflict_mass": [0, 0.01, 0.05, 0.10],
            "weights": "Cartesian product. Ordinary correct/wrong strata separately standardized. Remaining mass ordinary. Report sums per 1000 of deliveries, terminal tick and total wire bytes.",
        },
        "cells": {
            "factor_order": ["link", "delay", "calibration_age", "path"],
            "levels": FACTORS,
            "cell_id": "zero-based lexicographic Cartesian product in listed order",
            "training": ASSIGN,
            "held_from_all_training_and_validation": sorted(HELD),
            "union": "All 54 evaluated. All 48 eligible training cells covered. Six held-out cells never used for fits, tuning, or checkpoint selection.",
        },
        "world": {
            "reports": "Three distinct sources S0, S1 archived, S2 responds to the departure request. Within a mission all three share its registered cell. Each packet has its own exact timestamps and measured compass; this prevents an unassigned cell entering a cluster in a secondary report.",
            "clocks": "Arrivals of archived reports at 42 and 46. Exact latency sampled uniformly from inclusive band 0..20,21..80,81..120 independently. Acquisition=arrival-delay. S2 acquires at 49 and arrives at 49+latency. Signed earlier ticks allowed. Dispatch/check at 47/48. Reply one tick after the requested report arrives; carrier can start moving one tick later. The same wait is charged to all arms and the deadline continues to run.",
            "f": "Uniform four-compass prior; reports independent given true compass and observed fields. For source s=0,1,2 set q=clip(base[s]+link[link,s]+delay[band,s]+age[age,s]+path[path,s], .30,.94). Conditional on latent direction y, raw reading equals (y+drift[age,s]) mod4 with probability q; each other quadrant has probability (1-q)/3. Probability of pointing directly at y is q if drift=0, else (1-q)/3. No cluster ID or hidden regime.",
            "base": [0.64, 0.62, 0.75],
            "link": [[0.05, 0.02, 0.08], [0.02, -0.04, -0.18], [-0.11, 0.08, -0.08]],
            "delay": [[-0.04, 0, 0.06], [0.01, 0.03, -0.04], [0.12, 0.01, -0.11]],
            "age": [[0, 0, 0.05], [0, 0.03, 0], [-0.04, 0.04, -0.07]],
            "path": [[0.12, 0.01, 0], [-0.11, 0.07, -0.09]],
            "drift": [[0, 0, 0], [0, 0, 1], [0, 1, 1]],
            "oracle": "Product of exact likelihoods, normalized over four directions, then translate by public chart. Tie break public compass order N,E,S,W. Report both realized top-1 and expected max posterior ceiling.",
        },
        "rosters": {
            "clusters": "ABCD",
            "per_cluster": {"train": 512, "validation": 128, "test": 256, "delivery": 256},
            "train": "cycle hash-shuffled own cells with deterministic per-slot sampling; balance true dock and actual gate every 8 layouts; decorrelate labels, cell, gate, heading and style via independent seeded shuffles.",
            "validation": {"seen": 64, "other": 64},
            "test_and_delivery_each": {"seen": 88, "other": 88, "unseen": 80},
            "order_subset_per_cluster": {"seen": 64, "other": 64, "unseen": 64},
            "native_each_engine": ["other", "other", "unseen", "unseen", "ordinary", "ordinary"],
            "footprints": "Use existing v3 9x9 generator plus border alcove. Reject both open/closed and dihedral native hashes against v3, archived/protected indexes and all new panels. Reject unaugmented interiors against public historical layouts and all v3/new interiors. Count full-span >=8 against blind generator bound 7. Do not read blind records.",
            "deadline": "Reuse v3 observed open K6 development slack and deadline formula; assigned dock and gate balanced within each stratum.",
        },
        "language": {
            "train_forms": TRAIN_FORMS,
            "held_forms": HELD_FORMS,
            "fields": "All reports include source, measured compass, link, path, calibration, acquisition tick, arrival tick and exact delay. Train and validation render 70% structured/30% mixed training templates by hash rank per cluster/split. Primary held-out mixed panel 70% structured, 10% train-form, 10% held-form, 10% hosted reports (round within cluster/split). Also score matched all-structured, all-train-text, all-held-text, all-hosted presentations on all held-out test cases; order panel uses mixed primary.",
            "parser": "Fixed parser accepts canonical JSON or unique explicit source, compass, link, path, age and each labeled or synonymous clock. Reject missing/ambiguous facts, code report missing without substituting original fields; condition envelope is public. Count failures by actual surface. Accept fact-preserving hosted prose only when independent record-level validation matches each field including all numbers and no negation or extra direction/source.",
            "hosted": {
                "role": "test and delivery paraphrases only; independent held-out fact rows, no training or validation data, trajectories or user identifiers. No hosted explorer baseline.",
                "slug": "qwen/qwen3-32b",
                "provider": "deepinfra/fp8",
                "quantization": "fp8",
                "allow_fallbacks": False,
                "temperature": 0,
                "max_records_per_request": 12,
                "retry": "two retries for transient errors or missing/invalid items; cache by full prompt, slug, provider, quantization and request settings. Log IDs, timestamps, usage and billed cost. Stop on exhausted credit; user authorizes local-only continuation. Missing items never silently relabeled as hosted.",
                "unavailable": "Report hosted coverage and missing counts. Primary full-coverage local mixed sensitivity uses training/held-out forms for missing hosted slots, labeled explicitly. Report hosted-complete primary separately if coverage incomplete. Select and tune on validation only.",
            },
        },
        "clock": {
            "speeds": [1, 0.7, 0.4, 0.25],
            "period": 20,
            "offline_cluster": "D",
            "offline_windows": "[14+20j,20+20j); link offline for 30%. Pull and upload wait for connection; a started computation continues offline. One normalized classifier unit is five equal-sized minibatches; one LLM unit is 1/10 epoch (51 or 52 examples cycling exactly 512 per epoch). Client job duration 1/speed. One in-flight job/client. At equal time, process uploads in cluster order, publish all ready buffers, then pull. Partial final buffer explicitly flush and log size at cap. All methods use same cap on per-client/total local compute and same final clock budget; pad faster finishes with idle time.",
            "classifier_local_jobs_each": 32,
            "classifier_wall_budget": 320,
            "llm_local_jobs_each": 20,
            "llm_wall_budget": 200,
            "client_jobs_per_quarter": "4 evenly spaced synchronous round checkpoints, plus every published version for federated progress. For local/pooled use 1/4,1/2,3/4,full training. Endpoints carry forward after last publish. Report client steps actually completed including buffered work.",
            "traffic": "Serialize actual little-endian float32 payloads; count tensor bytes per upload and sum per round, record SHA256, origin, pull, publish, tau, clock. Distinguish application payload vs transport. Report SCAFFOLD control tensors, local-only heads excluded. Scalar validation summaries for selection separately from model bytes. Federated simulation uses cluster-private in-process clients with independent rows and RNG; server only takes parameter payloads. Pooled arms explicitly import raw examples and log serialized input bytes.",
        },
        "classifiers": {
            "target": "realized compass label; no oracle or posteriors given to any classifier",
            "logistic": "Four-class softmax, zero weights plus seeded small Gaussian 0.001, L2 .0001 on nonbias, rate .35. Per report source × bearing indicators crossed with each categorical condition, exact cell, intercept; missingness. No oracle drift feature or cluster ID. Standard local, pooled, or federated.",
            "boosted": "Multiclass gradient boosting with common public split dictionary; trees split on a source's measured compass (four incl missing as 5th leaf), optionally conditioned on one factor value or exact cell. At each step select one tree by maximum summed squared class residual per occupied leaf, fit mean multiclass negative-gradient residuals at leaves, shrink .35. Tree coefficients in fixed coordinates permit valid client parameter deltas and control variates. Use tie-stable public tree order. Report the constrained tree family explicitly.",
            "jobs": "32 jobs/client, 5 sequential minibatch updates/job, batch size 32 per client, shuffled with per-cluster/seed streams. Local and pooled compare each family; pooled gets same global examples processed. Personalized adds an additive cluster-local four-class bias (both families), initialized zero and updated locally. Compare local, pooled, FedBuff, personalized FedBuff, FedProx, SCAFFOLD, FedAdam and reference FedAvg. Additional sync personalized variants use same local bias and same selection rules.",
            "fed": "Send client delta from pulled parameters. FedBuff weights by 1/sqrt(1+tau), normalized, server interpolates by eta; grids K=[2,3], eta=[.5,1]. FedProx mu=[.01,.1,1]; FedAdam lr=[.01,.1], betas [.9,.99], epsilon 1e-8, bias correction. SCAFFOLD option II local delta control c_i'=c_i-c+(w0-w_end)/(nsteps*local_lr), server control adds mean change. Sync sample-count equal aggregate. FedAvg reference ineligible.",
            "selection": "Select shared configuration/checkpoint per arm/family across 5 seeds by mean validation other-cell accuracy then overall accuracy, earliest elapsed simulated time, lexicographic method/params. Score all local and pooled references. Pick single primary candidate from validated federated arms, excluding either reference FedAvg. Compare with same-family best validated local and pooled checkpoints. Gate uses locked test other-cell mixed scores averaged equally over 5 seeds and four clusters: candidate minus local >=.10 and pooled minus candidate <=.05. Stop after Stage 2 on failure.",
        },
        "llm": {
            "condition": "Stage 2 passes. Explorer v4 provenance and all observation fields, no newest preference, same archived legal dock strings. Zero-shot original and C-F0-s3. Shared scout/carrier untouched. Separate explorer via role_to_adapter on fixed base+C-F0-s3; add residual rank32 alpha64 with zero B, seeded A, so initial output equals C-F0-s3. FFA freezes A, shares B; personalized FedSA shares A, keeps B trained/local. Local and pooled-LoRA train both. Pooled-FFA freezes A; report both upper references.",
            "fits": "3 seeds. Local, pooled-FFA, pooled-LoRA, FedBuff, FedBuff-personalized, FedProx (.01,.1), SCAFFOLD, FedAdam (.001,.01), nonadoptable FedAvg. FedBuff K,eta grids from classifier. Teacher is normalized exact Bayes posterior; loss soft-target cross entropy over four legal initial-token logits. Four independently sampled different chart orders per training example, training-template rephrasings only. Balanced examples processed in 20 units/client (two passes per client), shared exposure per seed; local steps SGD .0003, effective minibatch eight layouts including 4 orders, clip global grad norm 1, no weight decay. Weighted by examples for decimal epoch tails. Checkpoint and method selection on per-cluster validation same rule as Stage 2, averaged over 3 seeds. Ordinary and unchanged-prompt regression thresholds reported as hard deployment checks. No joint RL.",
            "payload": "FP32 little-endian trainable LoRA tensors, SCAFFOLD controls in addition. Raw examples move only for centralized references. Meter H200 wall time by GPU allocation timestamps.",
        },
        "evaluation": {
            "classification": "Per arm, seed, cluster, cell split and phrasing. Local train-on x test-on for each local specialist; repeat common shared rows explicitly; personalized heads evaluated cross-cluster. Correct dock, Bayes gap, ECE ten equal-width bins, multiclass Brier, AUROC(correctness) with midranks, posterior Brier distance. Order test all 24 charts on prespecified 192/c; tie-break station menu order. Classifier outputs map canonical compass probabilities through each displayed chart.",
            "delivery": "Independent fresh 256/cluster panels with common disturbance draws, departure exchange and true deadline. Correct release/settlement at authorized dock, continuation via v3 route and marker-noise fallback. Record successes broken against frozen C-F0-s3 v4. Regression scout32/32 explorer>=124/128 on archived prompt and ordinary delivery drop<=.02 vs frozen. These learned-role comparisons/run-time gates apply when passing Stage 2 permits Stage 3. Report any prerequisite/omission before claiming results.",
            "dynamics": "Plot validation accuracy vs time, client steps, upload bytes including slow D other-cell score; report test metrics only after locking selections. Staleness by client. Evaluate selected candidate v minus 0,1,2,4, clipped at v0, on other's cells and delivery; report after adoption gate when relevant.",
            "primary": "Per-layout paired difference averaged across three seeds, four equal-size other-cell strata; sign-flip those per-case values 100000 times seed709261, two-sided add-one p. Adopt iff >=.05 and p<.05. Compare pooled LoRA/FFA, async vs sync at cap and time to 90% pooled FFA other accuracy, best classifier, FedAvg, Bayes, held-out language. Native only for adopted explorer: each engine two other, two unseen, two ordinary, compare frozen and adopted with physical joint/release/settlement, verify identical prefix to first policy divergence, record native sensors, paired replays and archives. No native run if no candidate adopted.",
        },
    }
    data = (json.dumps(spec, indent=2, ensure_ascii=True) + "\n").encode()
    write_once(RESULT / "protocol-trust-v1.json", data)
    write_once(RESULT / "protocol.sha256", (hashlib.sha256(data).hexdigest() + "\n").encode())


if __name__ == "__main__":
    run()
