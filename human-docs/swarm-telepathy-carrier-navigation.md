# Carrier navigation on the Swarm Telepathy development missions

**B-1 delivered on 25/32 missions with correct dispatch and 25/32 with the full model-controlled team.** The epoch-two warm start delivered on 16/32 under each condition. With correct dispatch, B-1 recovered 10 of the original failures and lost 1 of the original successes. Its known-blocked rate was 17.9%, compared with 34.4% at epoch two.

**Stopping decision.** Arm A completed all 3 rounds. Arm B completed all 3 rounds. Arm C ran 3 of four registered updates from B-1. C-3 completed the second consecutive round with no improvement in either delivery count or known-blocked rate. Evaluation used the fixed development roster. Joint training remained off.

## Development outcomes

| Checkpoint | Scout /32 | Explorer /128 | Correct dispatch /32 | Full team /32 | Blocked moves | Known-blocked / all moves | Stuck panel /147 |
|---|---:|---:|---:|---:|---:|---:|---:|
| Frozen Qwen | 8 | 32 | 0 | 0 | 506 | 506/581 (87.1%) | 41 (27.9%) |
| Epoch-two SFT | 32 | 126 | 16 | 16 | 147 | 147/427 (34.4%) | 1 (0.7%) |
| A-1 | 32 | 126 | 19 | 19 | 195 | 195/385 (50.6%) | 34 (23.1%) |
| A-2 | 32 | 125 | 18 | 18 | 99 | 99/389 (25.4%) | 47 (32.0%) |
| A-3 | 32 | 125 | 20 | 20 | 66 | 66/369 (17.9%) | 90 (61.2%) |
| B0, memory only | 32 | 126 | 15 | 15 | 118 | 118/425 (27.8%) | 38 (25.9%) |
| B-1 | 32 | 125 | 25 | 25 | 60 | 60/335 (17.9%) | 59 (40.1%) |
| B-2 | 32 | 125 | 19 | 19 | 51 | 51/384 (13.3%) | 93 (63.3%) |
| B-3 | 32 | 125 | 22 | 22 | 34 | 34/362 (9.4%) | 103 (70.1%) |
| C-1 | 32 | 125 | 22 | 22 | 58 | 58/375 (15.5%) | 60 (40.8%) |
| C-2 | 32 | 125 | 20 | 20 | 62 | 62/391 (15.9%) | 62 (42.2%) |
| C-3 | 32 | 125 | 19 | 19 | 63 | 63/390 (16.2%) | 62 (42.2%) |

Radio columns count correct responses on balanced role panels. Blocked moves and the known-blocked denominator count carrier attempts under correct dispatch. The stuck panel scores any tied shortest action as correct.

## Paired results against epoch-two SFT

| Checkpoint | Correct dispatch, 95% Wilson | Missions gained / lost | Full team, 95% Wilson | Missions gained / lost |
|---|---:|---:|---:|---:|
| Frozen Qwen | 0.0%–10.7% | 0 / 16 | 0.0%–10.7% | 0 / 16 |
| Epoch-two SFT | 33.6%–66.4% | 0 / 0 | 33.6%–66.4% | 0 / 0 |
| A-1 | 42.3%–74.5% | 5 / 2 | 42.3%–74.5% | 5 / 2 |
| A-2 | 39.3%–71.8% | 8 / 6 | 39.3%–71.8% | 8 / 6 |
| A-3 | 45.3%–77.1% | 8 / 4 | 45.3%–77.1% | 8 / 4 |
| B0, memory only | 30.9%–63.6% | 2 / 3 | 30.9%–63.6% | 2 / 3 |
| B-1 | 61.2%–89.0% | 10 / 1 | 61.2%–89.0% | 10 / 1 |
| B-2 | 42.3%–74.5% | 8 / 5 | 42.3%–74.5% | 8 / 5 |
| B-3 | 51.4%–82.0% | 8 / 2 | 51.4%–82.0% | 8 / 2 |
| C-1 | 51.4%–82.0% | 9 / 3 | 51.4%–82.0% | 9 / 3 |
| C-2 | 45.3%–77.1% | 9 / 5 | 45.3%–77.1% | 9 / 5 |
| C-3 | 42.3%–74.5% | 8 / 5 | 42.3%–74.5% | 8 / 5 |

The two intervals on each row are Wilson 95% intervals for the delivery rates. Gained and lost are paired counts over the same case IDs. These intervals do not estimate the uncertainty in the paired difference.

## Where navigation improved and where it still failed

The selected controller chose an accepted shortest move on 59/147 fixed stuck states, up from 1/147 at epoch two. During its 32 correct-dispatch rollouts, it hit 46 visible walls and 14 reported closed gates. Among 60 refused moves, 0 repeated a direction already refused at the same position earlier in that mission. Failures by terminal condition were 7 deadline.

Refusal memory alone (B0) changed the warm-start result from 16 to 15 deliveries. With DAgger training, the best memory checkpoint (B-1) delivered on 25/32, and the best original-prompt checkpoint (A-3) delivered on 20/32. These are selected checkpoints on a single matched roster and training-seed schedule.

### One mission, delivery-145408

Read carrier actions left to right. × marks a refused move. The epoch-two sequence entered a dead end and spent the remaining 20 attempts alternating between two known walls.

| Checkpoint | Carrier moves in order on delivery-145408 | Result |
|---|---|---|
| Frozen Qwen | E E E× E× E× E× E× E× E× E× E× E× E× E× E× E× E× E× E× E× E× | deadline at tick 668 |
| Epoch-two SFT | S S× E× S× E× S× E× S× E× S× E× S× E× S× E× S× E× S× E× S× E× | deadline at tick 668 |
| A-1 | W W× N× W× N× W× N× W× N× W× N× W× N× W× N× W× N× W× N× W× N× | deadline at tick 668 |
| A-2 | N N W W S W | delivered at tick 331 |
| A-3 | N N W W W S | delivered at tick 331 |
| B0, memory only | W W× S× E N W× S S S× E× N N W× N W W S W | deadline at tick 668 |
| B-1 | N N W W S W | delivered at tick 331 |
| B-2 | N N W W W S | delivered at tick 331 |
| B-3 | N N W W W S | delivered at tick 331 |
| C-1 | W W× S× E N N W W S W | delivered at tick 451 |
| C-2 | W W× S× E N N W W S W | delivered at tick 451 |
| C-3 | W W× N× E N N W W S W | delivered at tick 451 |

## What was measured

Every delivery count uses the same 32 development cases and deadlines in the deterministic grid. Correct dispatch gives the carrier the scripted scout and explorer messages and then lets it choose every move. Full team gives each role to the checkpoint. The radio panels have 32 scout and 128 explorer requests, balanced by class. The selection rule ranks correct-dispatch deliveries first, lower known-blocked rate second, and earlier checkpoint third.

A known-blocked move targets a displayed wall or the inspected gate when its reported height exceeds 0.30 m. The denominator is all carrier moves, including successful ones. In the archived epoch-two full-team trajectory, a fresh replay matched every action prompt, clock and observed transition. All 147 blocked attempts were predictable from the prompt: 123 walls and 24 closed gates in 427 carrier decisions. They occurred at 64 case-and-cell positions and produced 147 distinct observations when time and previous feedback were included.

The stuck panel holds those 147 observations fixed. Labels include every move that reduces the post-gate graph distance to the dispatched dock by one. One observation has two equally short moves. For B, replaying the source action prefix supplies the refusal history at exactly the same state. The online greedy mission batch width was 16 and independent panel scoring used batches of eight. Step 612 chose an accepted move once in the separate panel pass. The panel was selected from that checkpoint's mistakes, so the frozen model's higher panel score does not imply stronger navigation.

Each DAgger round generated 256 new training geometries, half with a closed gate. A and B used matched seeds. The allocator excluded both gate footprints of the registered layouts using the stored hash-only split inventory. Only training and development cases were opened. The expert supplied half of executed carrier moves in expectation in round one, and none thereafter. The evidence includes the model proposal, executed move, exact visible prompt, accepted shortest moves and environment transition for each visit. Every DAgger training visit and its label were independently replayed against the saved cases. The development panel supplied no training targets.

Each round trained one aggregate epoch starting from the previous checkpoint in its own arm. A and B both started from the SHA-verified epoch-two adapter at step 612. Training included every one of the original 3,670 distinct demonstrations, balanced to 815 exposures per original role/action bucket (9,780 exposures). DAgger added one command-branch cross-entropy example per accepted label for each distinct visited prompt. A tied state can contribute more than one example. The additional observations were all carrier observations. The adapter used the pinned Qwen3-4B-Instruct-2507 with LoRA rank 32, a batch size of 32 and a starting learning rate of 0.00003.

Arm A retains the original prompt bytes. Arm B adds one line listing refusals at the current cell and prior refused directions by departure cell. The environment records only a refusal the carrier has already observed. The original demonstrations were replayed with that memory, preserving the 512 radio prompts byte for byte. B0 measures this prompt change on the original step-612 adapter with no new training.

## Training data, checkpoint identity and compute

| Round | New layouts | New visited states | Visits after refusal | Expert takeovers | Distinct aggregated DAgger prompts | Total SFT exposures | Optimizer steps |
|---|---:|---:|---:|---:|---:|---:|---:|
| A-1 | 256 | 2,570 | 259 | 1327 | 2,570 | 12,677 | 397 |
| A-2 | 256 | 2,984 | 1074 | 0 | 5,554 | 15,987 | 500 |
| A-3 | 256 | 2,980 | 585 | 0 | 8,534 | 19,419 | 607 |
| B-1 | 256 | 2,605 | 272 | 1340 | 2,605 | 12,716 | 398 |
| B-2 | 256 | 2,975 | 599 | 0 | 5,580 | 16,075 | 503 |
| B-3 | 256 | 2,890 | 357 | 0 | 8,470 | 19,413 | 607 |

| Round | Adapter SHA-256 |
|---|---|
| A-1 | `073987d4dbb861e6fab51572cad39b045dc4607aa9d0c3f421ac00ac247be465` |
| A-2 | `3e5e5a68352bf70199cfaf92c46aa5a84ec3dc25e8d954169f3d77fa06a8996c` |
| A-3 | `c50cb2e072320d127fad3ff22c1797318c6bacc58bf47dd1984a435115f88826` |
| B-1 | `890b8b0f11bf85acc9dcf0c388866eadd94cc87ceed1c117fdcb27bdd96af9b9` |
| B-2 | `71c337885f8676dbf2a700a40d42db161e6c460b66a4fa4ebed9ac66e994c3df` |
| B-3 | `13ed1d57ee066f86f2e1d14709ac644753adb7c4c33b1c098565d7414e6c5603` |

Runtime receipts cover 14 H200 stage executions totalling 1.46 GPU-hours. Of that total, 2.3 minutes were spent in stages that exited early. These are elapsed times on the allocated H200 and exclude provisioning, CPU exports and local analysis.

- a1, attempt 1: 98.3 seconds, exit 1.
- a1, attempt 2: 487.1 seconds, exit 0.
- a2, attempt 1: 653.2 seconds, exit 0.
- a3, attempt 1: 762.4 seconds, exit 0.
- b1, attempt 1: 586.6 seconds, exit 0.
- b2, attempt 1: 731.7 seconds, exit 0.
- b3, attempt 1: 840.1 seconds, exit 0.
- baseline, attempt 1: 40.9 seconds, exit 1.
- baseline, attempt 2: 76.9 seconds, exit 0.
- basepanels, attempt 1: 72.6 seconds, exit 0.
- c-B-1-1, attempt 1: 278.4 seconds, exit 0.
- c-B-1-2, attempt 1: 315.2 seconds, exit 0.
- c-B-1-3, attempt 1: 248.7 seconds, exit 0.
- memorybase, attempt 1: 60.0 seconds, exit 0.

The selected weights and resumable training state are on the private volume `swarm-telepathy-runs` under `/private-carrier-nav-v1/B/round-1/checkpoint`. Its SHA-256 is `890b8b0f11bf85acc9dcf0c388866eadd94cc87ceed1c117fdcb27bdd96af9b9`. The initial adapter was verified against `b301b467c7513c1939f78e5955538a759df29be56281c31f848d607c979da5ea` before use. Training and evaluation used Qwen revision `cdbee75f17c01a7cc42f958dc650907174af0554`.

Arm C optimized the carrier with the existing terminal delivery reward, a −0.2 penalty per refusal and another −0.5 for a visibly blocked action. Each update sampled eight branches on each of eight fresh training layouts and required exact pre-update log-probability parity. The checkpoint manifest, update metrics and configurations are in `C/`.

| Update | Branches | Training deliveries | Signal-free groups | Maximum pre-update gap (nats) | Optimizer stepped | Carrier adapter SHA-256 |
|---|---:|---:|---:|---:|---|---|
| C-1 | 64 | 35 | 0/8 | 0.0 | True | `b5483df443c9cc6799b995e73d7d8162ae2bd4810e784167a8f379aec8815f29` |
| C-2 | 64 | 15 | 0/8 | 0.0 | True | `d215462da9a2655f11bfcdf57e72dd6b7f2795dd63c2a2b99b523e5f70808c88` |
| C-3 | 64 | 27 | 0/8 | 0.0 | True | `1e005bc1fc431b95ee4927d45937cf071492743df81161301d8d1deaf26193b6` |

Across 192 sampled branches, all 24 groups supplied a policy signal. Development delivery fell from 25 to 22, 20 and 19 as the three updates were applied. Signal starvation and log-probability mismatch do not explain these results. This run does not isolate the effect of the dense penalties from the sampled layouts or the optimizer updates.

## Verification and deviations

The focused CPU suite passed 64 tests and Ruff passed. The repository documentation checker reported six pre-existing broken anchors in other files. The suite ran in a local CPU container. Training and inference used the Halo H200 image. Each DAgger receipt hashes the adapter, optimizer, scheduler, random state and trainer state before the score was generated. Each successive DAgger epoch started with its parent's weights and a fresh optimizer. The package includes lightweight receipts and raw training and evaluation data. The large tensors and optimizer files remain on the private volume.

The first baseline launch failed on a code snapshot mismatch before it produced a score. The replacement used a pinned snapshot. Arm A round one initially failed because the offline model loader requested missing repository metadata. The retry reused its persisted collection after resolving the model snapshot locally. A provider log disconnect during A-3 was recovered through its volume receipt. An initial CPU export failed on a missing capture-stage setting and was repeated. These retries are included in the runtime table where a GPU was allocated.

## Auditing the evidence

After extracting the accompanying archive, run `sha256sum --quiet -c SHA256SUMS` from its root. The `scores/` directory contains both controller modes and fixed-panel predictions. The `comparisons/` directory gives every paired case and both traces for delivery-145408. Each DAgger round includes layouts, visits, expert labels, data exposures and its checkpoint receipt. The `inputs/` directory includes the original demonstrations, development cases, and the hash-only geometry exclusions. The source revision and analysis scripts are under `reproduction/`.

The grid supplied online training and development rollouts. The native Gazebo and Isaac blind rosters were kept sealed. These measurements establish performance on the development grid only.
