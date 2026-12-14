"""Write the protocol once. No layout generation, inference or fitting here."""

import hashlib
import json
from pathlib import Path

from swarm_telepathy.unaided_registration import write_once

OUT = Path(__file__).resolve().parents[1] / "results/collapse-v1"
SITES = {
    "mine": {
        "jargon": ["drift", "stope", "ore pass", "headframe", "haulage way", "vent raise"],
        "style": "Chainage and short underground shift calls; identify the working by its entrance.",
        "hazard": "gas",
        "obscuration": "dust",
        "width": 6,
        "levels": 3,
        "loops": 0.15,
        "obscured": 0.34,
    },
    "metro": {
        "jargon": ["platform", "cross-passage", "sump", "turnback", "concourse", "service bore"],
        "style": "Line-control calls, station furniture and service-side directions.",
        "hazard": "flood",
        "obscuration": "smoke",
        "width": 12,
        "levels": 2,
        "loops": 0.20,
        "obscured": 0.20,
    },
    "office": {
        "jargon": ["floor lobby", "stairwell", "lift core", "copy room", "fire corridor", "atrium"],
        "style": "Floor-warden speech; refer to rooms and damaged fixtures.",
        "hazard": "unstable floor",
        "obscuration": "dust",
        "width": 5,
        "levels": 5,
        "loops": 0.28,
        "obscured": 0.42,
    },
    "cave": {
        "jargon": ["chamber", "squeeze", "mud bank", "crawl", "pitch", "sump"],
        "style": "Short caver descriptions, constrictions and formations.",
        "hazard": "flood",
        "obscuration": "mud",
        "width": 4,
        "levels": 3,
        "loops": 0.075,
        "obscured": 0.28,
    },
}
MODELS = {
    "gen_a": ["qwen/qwen3-32b", "deepinfra/fp8", "fp8", 0.08, 0.28],
    "gen_b": ["meta-llama/llama-3.3-70b-instruct", "deepinfra/turbo", "fp8", 0.10, 0.32],
    "gen_hold": ["google/gemini-2.5-flash-lite", "google-ai-studio", "unknown", 0.10, 0.40],
    "check": ["openai/gpt-4o-mini", "openai", "unknown", 0.15, 0.60],
    "large_a": ["openai/gpt-oss-120b", "deepinfra/bf16", "bf16", 0.037, 0.17],
    "large_b": ["deepseek/deepseek-v3.2", "deepinfra/fp4", "fp4", 0.26, 0.38],
}
PROTOCOL = {
    "study": "collapse-v1",
    "parent": "2cee43af99ec55ed8abf2e3e13074a34dbb4cfa4",
    "seeds": {
        "world": "collapse-v1/sites",
        "mission": "collapse-v1/mission",
        "sensor": "collapse-v1/perception",
        "phrasing": "collapse-v1/radio",
        "packet": "collapse-v1/link",
        "training": [1901, 1902, 1903],
        "ranker": 3901,
        "permutation": 691327,
        "human": "collapse-v1/human",
    },
    "freeze": {
        "base": "Qwen/Qwen3-4B-Instruct-2507",
        "revision": "cdbee75f17c01a7cc42f958dc650907174af0554",
        "adapter": "b1135bf7a43295011576848b482f0c855f3a40060010b6d7736bd699188aa86b",
        "pilot_step": 612,
        "pilot_sha256": "b301b467c7513c1939f78e5955538a759df29be56281c31f848d607c979da5ea",
        "joint_rl": False,
        "blind_access": False,
        "native": "later only. Export stable graph node and edge IDs, local transforms, hazards, sensor and packet events.",
    },
    "sites": SITES,
    "graph": {
        "instances_per_type": 6,
        "n": [40, 120],
        "geometry": "Uniform integer size, contiguous gallery spine with rooms and junctions in level strips; shaft at vertical joins, adjacent service crosslinks with probability loops by site, 16 named approach fixtures. Ground robot edge lengths 1 to 3 travel units, level transitions by shafts/stairs. Drone uses air hops. One unannounced closure, secondary casualty announcement, flooding front or unstable floor and time-dependent moving gas pocket. Fixed event seeds. No exchanged coordinates.",
        "fixtures": ["cart", "pump", "locker", "gate", "valve", "winch", "ladder", "cabinet"],
        "colors": ["blue", "red", "white", "yellow", "green", "black"],
        "damage": ["intact", "bent", "split", "scorched"],
        "labels": "site-specific letter-number identifiers drawn from 16 local fixture slots, distinguishing nearby lookalikes. Local opaque action IDs are shuffled separately each mission.",
    },
    "perception": {
        "obscuration": "draw independently per view at the registered site rate, representing dust/smoke or mud on optics",
        "detection_clear": 0.98,
        "detection_obscured": 0.74,
        "attribute_error_clear": 0.035,
        "attribute_error_obscured": 0.24,
        "thermal_false_hot_pipe": 0.09,
        "thermal_false_machinery": 0.15,
        "gas_lag_ticks": 4,
        "odometry": "Each agent has a different integer quarter-turn and translation in [-12,12] per axis. Cumulative x/y drift Normal(0,.06 m) per traversed edge. Sender and receiver perceive their own color and damage; a failed detection is unknown. A readable engraved label is stable on deliberate close inspection. Thermal false hits are contacts, never new truth casualties. Scout thermal/RGB, explorer LiDAR and delayed gas plus relay drops, carrier own map and kit inventory. Perception draws are fixed by split, site and observation card or per mission for carrier and interference.",
    },
    "mission": {
        "incidents": 2,
        "candidates": [5, 40],
        "composition": "Five equally represented discourse strata. Pair two distinct victims Amber and Birch with distinct local landmark paths. Active kits are unique by SOP mapping, inventory two per letter. Plain reports stand. Retraction withdraws or amends a superseded sighting. Negation excludes a competing referent. Conditional plans depend on a public current sensor flag. Priority change supersedes the default order. Attach a time-window hazard warning. Late casualty and changes precede carrier action, with packet delays and drops. Ask for the latest report or the clearance from the explorer. An answer repeats only the speaking teammate's evidence. Map entry matching must use labels, paths and attributes. Question choices include both casualties, hazard, clearance and current order. Free questions deterministically routed by words to these intents.",
        "symptoms": ["shivering", "limping", "dazed", "coughing", "thirsty"],
        "sop": "Eight executable clauses per site. Five symptom-to-kit bijections sampled without replacement across all 24 sites; a forbidden threshold, an ordering rule and a mandatory clearance rule. Threshold avoidance via explicit reroute or wait for time-dependent hazard where permitted. Supervisor interventions override routine priority. Distinct combination of area, order and clearance per site. Rule subgroup by principal SOP pressure, balanced round-robin among kit, exclusion, order, clearance within each frame subset. Also report per-rule violations. Text grammar shared, meanings and combinations of new sites disjoint.",
        "events": "Scout/explorer survey during early ticks. Closure at 12..22 removes a non-bridge edge, new voice at 5..10, hazard spread at 32..60. Gas moves one neighboring node every 9 ticks. Flood expands one hop, unstable tile persists. Drone battery 72, explorer 130, carrier 230 units. Carrier deadline 180..230 ticks inclusive of action costs; movement costs 2 ticks per unit, explorer 2, scout 1; each sensing action 1, each docking 6, wait 5, reroute 3. Reroute arms safer route for next trip only. A blocked or forbidden route can be bypassed. Maximum 8 decisions. Stop at deadline, two served, depletion, safety failure or exhausted decisions. A wrong service, forbidden entry, missed clearance or order violation fails safety. Hazard entries tracked and fail safety. Mission success requires both correct services in valid order, safe and within budget.",
        "radio": "Graph-hop range 6 per hop; relays laid by explorer at surveyed junctions, connected via range-limited graph. Independent hop loss p=.005+.035*(d/6)^2 and propagation 1+floor(d/4)+Bernoulli(.15) ticks. UTF-8 bytes for every transmission attempt per hop, serialization ceil(length/128) ticks per hop, max 2 retries/hop, relay energy charged to explorer on deployment. Background radio operates concurrently; requested answers block carrier. Log outages, drops, relays, delivery times, bytes and waiting.",
    },
    "language": {
        "frame_types": [
            "REPORT",
            "AMEND",
            "RETRACT",
            "CONDITIONAL",
            "HAZARD",
            "PRIORITY",
            "QUESTION",
            "ANSWER",
            "NEGATION",
        ],
        "strata": ["plain", "retraction", "conditional", "negation", "priority"],
        "rule_strata": ["kit", "exclusion", "order", "clearance"],
        "generation": "Immutable per-site banks of complete utterances from actual sensor/incident frames. Compositional reuse inside a split; no slot substitution in hosted text. Distinct banks per site and split and disjoint mission IDs. Each victim has a pool of eight local address cards per site/split. A card holds the perceived landmark path, description, confidence and one symptom. Additional frames update discourse and provide hazard, clearance and question exchanges. Seeded pairing and distractors. Training 50% grammar by mission parity and 50% hosted; training and validation/IID/new-site use A and B balanced across sites/splits or frames. New-generator exclusively gen_hold. Templates training only. Human replaces requested frames only; other context is held-out hosted. Prevent verbatim train/test hosted reuse within site and log collisions. No site or privileged frame IDs in observations.",
        "checker": "For each unique complete surface including grammar, require independent checker to recover canonical frame from shuffled hard alternatives differing in a single semantic role or fact. Compare checker selection with known semantic frame, plus mandatory referent tokens, numbers, polarity cues, sender and site-specific rule checks. Batch size up to 12, retry rejected subsets up to 4 times with feedback. Any unresolved frame blocks sealing. Cache complete requests, responses, costs, acceptance and rejection reasons. Human answers also checked before scoring; form shows 300 individual frames. Mark unevaluated below 100 approved responses at Stage 4. Seal collected human split or an empty receipt before fitting. Later responses require a separate study.",
        "models_slug_provider_quantization_usd_per_million_input_output": MODELS,
        "router": {
            "max_usd": 60,
            "effective_key_cap_usd": 49.90,
            "evaluation_temperature": 0,
            "generation_temperature": 0.7,
            "allow_fallbacks": False,
            "provider_order": "only exact configured tag, fail closed. Use cached content-addressed requests, atomic reservations at price ceilings before calls. Stop on exhausted credits or budget. No model substitution.",
            "reply_token_caps": {"generation": 1800, "checker": 512, "evaluation": 512},
            "max_transient_retries": 2,
            "concurrency": 12,
        },
    },
    "rosters": {
        "train": [16, 1500],
        "validation": [16, 200],
        "test-iid": [16, 300],
        "test-new-site": [8, 300],
        "test-new-generator": [16, 150],
        "test-human": [300, 100],
        "isolation": "Train sites 0..3 per type. Fresh sites 4..5 per type. Generator-only shifts on existing sites. Per-site files partitioned by site type, gzip mtime 0. No repeated mission seeds. Site and split commitments plus manifest committed before fits. Test only for scoring. Separate future clients by type. No existing blind access.",
    },
    "actions": {
        "schema": 'One JSON object per decision, exact forms {"action":"go","candidate":17,"kit":"A"}, {"action":"ask","question":"Amber"}, {"action":"wait"}, {"action":"reroute"}. Integer local ID, A-E, questions Amber/Birch/order/clearance/hazard or free text. Malformed commands terminate with format error. Identical observation and action contract for every deployable baseline. No oracle fields.',
        "input": "Carrier view contains timestamp, remaining battery, own observations, received transcript so far, written SOP, shuffled local candidates, inventory and question choices. Redact graph coordinates and private frames.",
    },
    "baselines": {
        "B0": "True map, semantic frames, exact site rules and hazard timeline. Choose order, kit, clearance and shortest safe path, wait or reroute if required. Report achieved oracle score with physical failures.",
        "B1": "Ignore radio, follow local detections by travel cost with fixed kit A, generic obstacle avoidance.",
        "B2": "Slot/rule parser using training lexicon, overlap and fuzzy landmark features, live corrections, scope, SOP kit dictionary and priority, confidence and clearance state; groupwise gradient-boosted candidate ranker LightGBM LambdaRank seed3901, 120 trees, 15 leaves, lr .07; train on accessible oracle states. Evaluate only after lock.",
        "B3": "microsoft/deberta-v3-base @ 8ccc9b6f36199bec6961081d44eb72fb3f7353f3. Cross-encode each query-candidate with message history, carrier observations and SOP. Rank head + kit and ask/act (including wait/reroute) heads; supervised oracle states, positive and up to 3 hard negatives per state for fitting, all candidates at inference. 3 seeds. AdamW 2e-5, linear decay, 6% warmup, clip 1, effective batch 32 states, BF16 autocast, 512 tokens, 2 epochs. Validate every half epoch on validation only by macro action/kit/target accuracy, retain best per seed, earliest tie. Mean across seeds for gate; per-case averaged success for paired comparisons.",
        "B4": "Frozen original Qwen3-4B-Instruct-2507 and C-F0-s3, zero-shot same decision schema, greedy legal JSON decoding. No inference before registration.",
        "B5": "Both pinned hosted evaluation arms at zero temperature, zero-shot, no hidden state supplied, one JSON decision per turn, no feedback on correctness; provider reasoning disabled where supported. No tuning on tests.",
    },
    "gate": {
        "endpoint": "mission success on 2400 new-site missions; best of B2 or seed-mean B3 and best B5 by aggregate success. Same pair across subsets, lexical ties. Paired sign-flip mean difference, two-sided add-one p, 100000 permutations, PCG64 seed 691327. Report selection and raw paired p.",
        "headroom_min": 0.20,
        "advantage_min": 0.10,
        "p_strict": 0.05,
        "positive_frames_min": 3,
        "positive_rule_subsets": "all four",
        "stopping": "All three required. On failure report which ingredient is solved and propose separate preregistered redesign. On missing evidence mark indeterminate. No pilot unless passed.",
    },
    "pilot": {
        "if_pass": "LoRA r32 alpha64 from hash-verified step 612, all train sites pooled. Three seeds. Four deterministic candidate permutations per state. One supervised epoch then one DAgger rollout pass over training only with oracle action labels, one more epoch on equal SFT and visited-state mixture. AdamW 2e-5 effective batch32, 6% warmup, linear decay, clip1, BF16, validation-only checkpoint selection at half epochs. Frozen sender policies. All test splits and subgroups. No federation in this study."
    },
}


def run():
    data = (json.dumps(PROTOCOL, ensure_ascii=True, indent=2) + "\n").encode()
    write_once(OUT / "protocol-collapse-v1.json", data)
    write_once(OUT / "protocol.sha256", (hashlib.sha256(data).hexdigest() + "\n").encode())


if __name__ == "__main__":
    run()
