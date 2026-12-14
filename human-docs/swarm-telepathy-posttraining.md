# Swarm Telepathy delivery post-training plan

**Training protocol, 9 December 2026.** Train Qwen to coordinate delivery of one rescue crate to the receiver that requested it, before the deadline. The fixed review package supplies demonstrations and evaluation rosters. Online training draws fresh layouts. The balanced SFT study and carrier comparisons use a fixed development roster. [Measured results](swarm-telepathy-balanced-sft.md) The last completed paired physical test scored scripted **24/24**, frozen Qwen **0/24**, and the two-round RL team **0/24**. Those scores belong to the previous experiment.

## What the model controls

The scout translates a beacon measurement in its own frame into a compass report. The explorer reads the report it actually received, distinguishes fresh from stale packets, and maps the bearing to a named receiver. The carrier gets that dispatch, the prior grid, its current position, gate observations, a deadline and feedback from its last move. It chooses one cardinal move at a time. A blocked move leaves it in place and gives it another decision if time remains. A controller performs pickup, motion and release. This experiment trains the decisions that coordinate a delivery. Qwen consumes role-local text. Isaac's mounted 3D raycasts and native physics logs remain evidence for checking what happened.

## Why the last rounds failed

| Observation from earlier runs | Consequence for this experiment |
| --- | --- |
| The two-round update used 18 contrasting groups and 72 executed branches. A blocked initial move could earn credit when the script recovered. The carrier changed only 6 of 355 compared moves. | Collect new branches after every update and let the sampled team finish its own mission, including retries. |
| A later checkpoint changed its preferred action on 16/32 scout, 24/32 explorer and 18/31 carrier development decisions. Mean action-distribution divergence, KL(trained ∥ frozen), was 2.23, 10.47 and 6.90 nats respectively. Its team delivered 0/12 in Isaac development. | A policy can move substantially and still choose the wrong station or fail to recover. Track correctness, distribution movement and delivery separately. |
| Earlier positive examples omitted two move directions and two station names. Seven of 95 development prompts overlapped training in recipe A and 20 of 95 in the third recipe. | Require all four action classes for every role and check the actual visible prompts across splits. Reserve fresh native geometries for the final paired comparison. |

A delivery can fail at any link. As an illustration, independent decisions at 66% scout accuracy, 69% explorer accuracy and 69% accuracy on each of seven compulsory carrier moves would yield about 3.4% flawless sequences. Actual moves are correlated, multiple paths work, and recovery is possible. Only completed missions establish a delivery rate. The 95% role threshold below is a checkpoint selection rule.

## What is in this release

| Data | Contents and intended use |
| --- | --- |
| Original procedural grid cases | 256 fixed demonstration layouts, 32 development and 24 blind grid layouts. Each split has its own seeds. Geometry signatures cover rotations, reflections and gate variants. The prompt registry covers alternate scout reports and the fixed prior grid rendered in carrier observations. |
| Expert and recovery records | 2,503 expert and 1,551 recovery trace rows on training layouts. After selecting and deduplicating examples there are 3,670 train and 460 development SFT conversations. A forced error creates a recovery observation. Only its corrective response becomes a demonstration. |
| Positive training actions | The scout has 64 expert examples for each compass report. The explorer has 64 for each station. The carrier has 486 north, 523 east, 506 south and 476 west expert moves. These are expert-trace counts before the SFT export. |
| Development decision panel | 1,260 decisions, comprising 32 initial surveys, 128 scout-report contexts, 128 relayed destinations, 240 post-block observations and 732 in-motion decisions. Scoring accepts alternative equally short legal moves. |
| Grid controls | On the 32 development layouts the expert delivered 32/32, the gate-blind carrier with expert radio delivered 16/32, and the action-frequency controller delivered 0/32. The 24 blind grid layouts ship without teacher trajectories. |
| Native evidence | The parity report replays 52 archived Isaac and 108 archived Gazebo traces. These are existing simulator runs on reused layouts. This release adds synthetic training data and no new native sensor captures. |

The archive includes the dataset manifest, source and file hashes, split seeds, prompt registry, transcripts, action counts and baseline scores. Open one row of each of `expert_trace.jsonl`, `recovery_trace.jsonl`, `sft_train.jsonl` and `dev_decisions.jsonl` to follow how an observation becomes a demonstration or a scored decision. Training, development and blind cases are separate files. The online recipe reads a precomputed exclusion inventory. The blind roster itself stays outside the optimizer. The grid data was authored for this private project. No external field recordings or publisher assets enter these examples. No public redistribution license is assigned here. The previous mission report retains the third-party source versions, licenses, sensor inventory and historical dataset counts.

## How training proceeds

1. Establish the baseline. Pin Qwen/Qwen3-4B-Instruct-2507 at cdbee75f17c01a7cc42f958dc650907174af0554. Score frozen Qwen on the development panel with the same role messages, command menus and inference rule used for trained policies. Save all legal-action probabilities and the policy identity. Record native counts separately by engine.
2. Train a shared Halo SFT adapter for full epochs on role- and class-balanced expert actions. Preserve every unique demonstration and record both distinct examples and repeated exposures. Score scouts and explorers on the full development radio panel after each epoch. Report their confusion matrices and decision-token loss; aggregate chat loss can fall while a four-way choice stays at chance. Compare the rendered prompt and supervised command tokens for each matched SFT and policy request. The radio gate requires complete coverage and at least 95% macro recall separately for both roles.
3. Before any carrier update, verify unchanged-weight log probabilities on the actual device using the sampled token IDs, legal token choices, temperature, padding and attention mask. The trainer checks the full legal distribution before stepping. For carrier GRPO, use scripted radio to provide a correct dispatch, then let the carrier choose every move and retry. Each production update draws 128 fresh procedural layouts with eight current-policy branches per layout. Score both the fraction reaching the dispatched dock and blocked moves per attempt. A separate development rollout with scripted radios isolates navigation performance. Keep the team's ordinary end-to-end rollout as a separate measure.
4. Evaluate complete development missions throughout training. Run the fixed 32 cases greedily. Rank candidates by authorized deliveries, then mean capped completion ticks, keeping the earliest tie. For role readiness, require one attributable prediction for every development decision and at least 95% macro recall separately for each role, with support in all four action classes. Prediction coverage counts answered requests, including wrong answers. Log the full 1,260-decision panel and the adapter hashes. A failed gate holds the joint stage.
5. Fine-tune the team jointly from the selected specialists. Every report, dispatch and move comes from the current team. Each role receives the normalized authorized-delivery advantage plus 0.1 times its normalized local advantage. Each joint adapter has a frozen KL reference copied from its own selected specialist. Record all-failed, mixed-outcome and all-delivered group counts separately. When fewer than 20% of groups contain both outcomes, adjust training difficulty by one level, easing it below 50% success and raising it at or above 50%. The fixed evaluation rosters keep their original difficulty.
6. Lock the checkpoint and blind grid roster before running the blind comparison. Freeze native rosters, controls, policy identities, deadlines and acceptance criteria before inspecting native outcomes. Evaluate scripted, frozen, SFT and selected RL teams on 24 distinct geometries per engine. The final score requires physical pickup, release at the authorized receiver, detachment and measured settlement before deadline. Report per-engine counts with 95% Wilson intervals and paired wins/losses. Even 24/24 gives an interval of approximately 86.2%–100%. Report missing evidence separately.

### Rewards and diagnostics

| Role | Training signal |
| --- | --- |
| Scout | +1 for the true bearing, −1 for a wrong bearing. |
| Explorer | +1 for correctly interpreting its actual received report, −1 for a wrong interpretation. Log whether that station also matches the true requester. An upstream error can make these two checks disagree. |
| Carrier | Change in shortest-path distance to the dispatched dock on the graph with the current gate state, divided by the starting distance to that dock. Subtract 0.02 per move and 0.20 for a block. Add +1 for reaching the dispatch with time to dock, even if the radio team chose the wrong station, or −1 for failure. A detour followed by returning to the same cell earns no net distance reward. |
| Joint team | 1 for true authorized delivery, 0 otherwise, plus the small role-local auxiliary advantage described above. The carrier auxiliary uses progress and costs. Its specialist terminal bonus is excluded to avoid counting delivery twice. |

Each carrier move receives local credit from that move onward. Earlier rewards drop out, and siblings are compared at the same role-turn index. The training clock reserves 18 ticks from the advertised deadline, the largest discrepancy seen in archived Isaac replay. Development and native deadlines retain their declared values.

For the correct-dispatch carrier experiment, the optional dock-rate schedule starts on open layouts, revisits closed gates at level one and eases a higher level when fewer than 25% of sampled branches deliver. At 50% or above it advances by one level. Both schedules use fresh layouts.

After each online optimizer step, archive the role adapters, optimizer and generator state, sampled observations and token IDs, feedback, behavior distributions and update metrics together. Commit the checkpoint to persistent storage before starting evaluation. Keep the evaluation receipt separate so an interruption can resume at the pending evaluation. Inspect the probability change with the same batch layout before and after the step. The previous pilot's unchanged-weight discrepancy makes its reported token shifts unreliable as a stand-alone measure of learning.

## Reproducing the stages

Run the following inside the Halo image from the competition checkout. Set DATA to the unpacked review-data directory and RUN to a verified scratch volume. The preparation command writes the train/validation DatasetDict, source hashes and Halo YAML. Omitting the final option starts the default warm-start run.

```bash
python -m swarm_telepathy.delivery_warmstart --data "$DATA" --output "$RUN/sft" --prepare-only
```

After SFT, select the checkpoint on the development radio panel. The carrier receipt records the exact SFT weights and panel. Use a persistent volume for RUN. The Python run entry point accepts the provider's volume commit callback for providers requiring an explicit flush.

```bash
SFT=$(cat "$RUN/sft/adapter-path.txt")
python -m swarm_telepathy.delivery_stages gate --phase carrier --cases "$DATA/development_cases.jsonl" --sft-adapter "$SFT" --output "$RUN/radio-gate.json"
python -m swarm_telepathy.delivery_stages recipe --role carrier --cases "$DATA/train_cases.jsonl" --sft-adapter "$SFT" --readiness "$RUN/radio-gate.json" --run-dir "$RUN/carrier" > "$RUN/carrier.json"
python -m swarm_telepathy.delivery_online --config "$RUN/carrier.json"
python -m swarm_telepathy.delivery_stages assemble --sft-adapter "$SFT" --carrier "$CARRIER_CKPT" --output "$RUN/team"
python -m swarm_telepathy.delivery_policy_eval predict --profile trained --checkpoint "$RUN/team" --requests "$DATA/dev_decisions.jsonl" --output "$RUN/specialists.jsonl"
```

Generate the all-role readiness receipt using the evaluation guide. Then run the joint gate with the assembled team on the development layouts. It measures the carrier on correct dispatches and requires at least 80% dock delivery as well as the existing 95% role checks. Supply the resulting joint receipt to the joint recipe. [Delivery evaluation guide](swarm-telepathy-delivery-evaluation.md)

## What has been verified

A procedural audit generated 1,024 fresh layouts. Neither gate geometry, seed nor radio prompt overlapped the fixed sets. Scripted delivery succeeded on all 1,024 with the 18-tick reserve. Across these new training layouts the scripted carrier saw 9,355 distinct prompts on 9,355 turns. The scout saw 264 distinct prompts and the explorer 753 in 1,024 turns each. New maps increase navigation diversity faster than radio diversity.

The grid replay matched all 160 archived terminal outcomes (48 deliveries), every one of 2,521 comparable legal menus and reference actions, and all 2,144 observed blocked-or-moved effects. Timing differed by up to 18 ticks in Isaac and two in Gazebo. Grid sensing is analytic and its clock approximates the simulator. The replay supports using the grid for policy sampling on these layouts. Fresh native runs still determine whether the trained policy transfers.

A tiny Qwen3 CPU integration run exercised fresh sampling, an optimizer update, checkpoint resume, joint adapter updates and readiness rejection. Resume reproduced the saved adapter weights byte for byte. Those checks establish that the training path runs. Native evidence for the revised policy requires a fresh paired evaluation. [4B pilot results](swarm-telepathy-pilot.md)

## Carrier prompt versions in the DAgger comparison

Arm A uses the original `v1` observation. Arm B is an observation-protocol deviation (`v2`). The simulator appends one line to each carrier request. It lists previously refused directions at the current cell, then all departure cells with observed refusals and the corresponding directions. An empty history prints `none`. For example, after a carrier returns to (4, 4), its line might read:

```text
Moves already refused from your current cell: E, S. Prior refusals by departure cell: (4, 4): E, S; (4, 5): N.
```

The simulator resets the history at the start of each mission and records an entry only after a move returns blocked. The carrier still sees the original map and four permissible commands. Radio prompts, transition costs and deadlines use the original protocol. Training rows for Arm B replay the original expert and blocked-recovery actions, check the v1 prompt and command against the recorded demonstration, then render that same state with v2. Evaluate Arm B separately and retain its prompt version with the checkpoint and trajectories.
