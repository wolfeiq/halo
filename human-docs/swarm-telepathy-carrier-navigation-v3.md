# Carrier navigation v3

**D-3 delivered on 97/128 (75.8%) fresh C-dev missions.** Its observed rate was below the registered 81.25% reference (104/128). Its Wilson 95% interval was 67.7%–82.4%. The interval includes 81.25%.

**E-1 missed the registered closed-gate criterion.** On C-tight it gained 5 closed-gate missions and lost 7 versus D-3 (two-sided exact McNemar p = 0.7744). On open gates it gained 3 and lost 4 (net -1). The criterion required a positive closed-gate gain at p < 0.05 and at most three paired open-gate losses.

## What the corrected v2 evidence shows

The v3 prompt and one DAgger round produced the main measured training gain on v2 selection. D0 delivered 29/128 and D-1 delivered 87/128 (61 gained, three lost). D-2 through D-4 delivered 88, 90 and 89; every paired comparison among the four D rounds had exact p above 0.6. Under the original refusal-memory prompt, the revised-loop B′-3 delivered 61 while B-3 delivered 62 (13 gained, 14 lost). These data establish no separate gain for the revised loop.

D-3 delivered 50/64 on open selection gates and 40/64 on closed ones. Its 90 deliveries all followed shortest paths under 54 ticks of slack. On the more forgiving 32 development layouts (median 138 ticks of slack), 27 of its 29 deliveries followed shortest paths. Across these rosters it made one known-blocked attempt in 1,520 moves. The corrected v2 report includes the split, slack and shortest-path results for every prior scored controller. [Corrected v2 report](swarm-telepathy-carrier-navigation-v2.md)

## Roster design

The fixed-width evaluator used one mission at a time and subtracted 18 ticks from every deadline. Expert slack is the buffered deadline minus the tick at which a reference controller completes docking. Mission travel costs 30 ticks per move. The four rosters below differ in deadline difficulty.

| Roster | Cases | Closed | Minimum slack | Median slack | Maximum slack | Expert deliveries |
| --- | --- | --- | --- | --- | --- | --- |
| C-tight | 128 | 64 | 54 | 54 | 54 | 128/128 |
| C-dev | 128 | 64 | 65 | 138 | 445 | 128/128 |
| selection | 128 | 64 | 54 | 54 | 54 | 128/128 |
| dev | 32 | 16 | 65 | 138 | 445 | 32/32 |

Each C-dev deadline used one of the 32 empirical development slack observations. Each observation was used four times, with the assignments shuffled independently of the source geometry. C-tight used the constant 54-tick selection slack. Only the original v2 selection roster informed checkpoint choice. The two confirmation rosters also contain different geometries. Paired inference compares policies within each roster. A difference between C-tight and C-dev does not isolate a deadline effect.

The v2 selection file retains its historical split label, `development`, and its `split_slot` value, `selection`. The two confirmation files are separately registered. All per-case expert actions, finish ticks, route lengths and slack values are in `analysis/expert-rows.json`.

## Confirmation results

The scout and explorer used the correct scripted dispatch for these comparisons. The checkpoint chose each carrier action. The masked controller removed directions blocked by visible walls or the reported gate. A shortest-path delivery completed docking using exactly the expert's move count. Progress counts any attempt that reduced the remaining graph distance by one.

### C-tight

Expert slack was minimum 54, median 54, maximum 54 ticks. This table covers 9 checkpoint and controller conditions.

| Controller | Delivered | Wilson 95% | Shortest-path deliveries | Open | Closed |
| --- | --- | --- | --- | --- | --- |
| epoch2 | 27/128 (21.1%) | 14.9%–29.0% | 17 | 16/64 | 11/64 |
| B-1 | 43/128 (33.6%) | 26.0%–42.1% | 27 | 28/64 | 15/64 |
| B-1 + mask | 73/128 (57.0%) | 48.4%–65.3% | 73 | 38/64 | 35/64 |
| D-1 | 94/128 (73.4%) | 65.2%–80.3% | 94 | 55/64 | 39/64 |
| D-3 | 92/128 (71.9%) | 63.5%–78.9% | 92 | 51/64 | 41/64 |
| D-3 + mask | 92/128 (71.9%) | 63.5%–78.9% | 92 | 51/64 | 41/64 |
| D-1s2 | 97/128 (75.8%) | 67.7%–82.4% | 97 | 54/64 | 43/64 |
| E-1 | 89/128 (69.5%) | 61.1%–76.8% | 89 | 50/64 | 39/64 |
| E-1 + mask | 89/128 (69.5%) | 61.1%–76.8% | 89 | 50/64 | 39/64 |

| Controller | Progress moves | Revisits | Repeat refusals | Known-blocked | Mask fallbacks | Deadline + known block | Deadline + revisits, no blocks | Other failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| epoch2 | 706/1615 (43.7%) | 146 | 285 | 615 | 0 | 100 | 0 | 1 |
| B-1 | 916/1491 (61.4%) | 229 | 3 | 291 | 0 | 83 | 0 | 2 |
| B-1 + mask | 1035/1296 (79.9%) | 211 | 0 | 0 | 0 | 0 | 40 | 15 |
| D-1 | 1018/1214 (83.9%) | 153 | 2 | 3 | 0 | 1 | 27 | 6 |
| D-3 | 1046/1200 (87.2%) | 128 | 0 | 1 | 0 | 1 | 27 | 8 |
| D-3 + mask | 1047/1200 (87.2%) | 129 | 0 | 0 | 0 | 0 | 28 | 8 |
| D-1s2 | 1018/1198 (85.0%) | 182 | 0 | 0 | 0 | 0 | 28 | 3 |
| E-1 | 1006/1232 (81.7%) | 187 | 5 | 13 | 0 | 6 | 25 | 8 |
| E-1 + mask | 1012/1232 (82.1%) | 196 | 0 | 0 | 0 | 0 | 31 | 8 |

| Controller | Gained/lost vs B-1 + mask | Exact p | Gained/lost vs D-3 | Exact p |
| --- | --- | --- | --- | --- |
| epoch2 | 5/51 | 1.17e-10 | 3/68 | 5.058e-17 |
| B-1 | 0/30 | 1.863e-09 | 3/52 | 1.542e-12 |
| B-1 + mask | 0/0 | 1 | 10/29 | 0.003378 |
| D-1 | 28/7 | 0.0005083 | 9/7 | 0.8036 |
| D-3 | 29/10 | 0.003378 | 0/0 | 1 |
| D-3 + mask | 29/10 | 0.003378 | 0/0 | 1 |
| D-1s2 | 32/8 | 0.0001822 | 9/4 | 0.2668 |
| E-1 | 27/11 | 0.01385 | 8/11 | 0.6476 |
| E-1 + mask | 27/11 | 0.01385 | 8/11 | 0.6476 |

### C-dev

Expert slack was minimum 65, median 138, maximum 445 ticks. This table covers 8 checkpoint and controller conditions.

| Controller | Delivered | Wilson 95% | Shortest-path deliveries | Open | Closed |
| --- | --- | --- | --- | --- | --- |
| epoch2 | 52/128 (40.6%) | 32.5%–49.3% | 18 | 27/64 | 25/64 |
| B-1 | 75/128 (58.6%) | 49.9%–66.8% | 26 | 37/64 | 38/64 |
| B-1 + mask | 96/128 (75.0%) | 66.8%–81.7% | 75 | 46/64 | 50/64 |
| D-1 | 104/128 (81.2%) | 73.6%–87.1% | 91 | 53/64 | 51/64 |
| D-3 | 97/128 (75.8%) | 67.7%–82.4% | 81 | 51/64 | 46/64 |
| D-3 + mask | 97/128 (75.8%) | 67.7%–82.4% | 81 | 51/64 | 46/64 |
| E-1 | 100/128 (78.1%) | 70.2%–84.4% | 83 | 53/64 | 47/64 |
| E-1 + mask | 100/128 (78.1%) | 70.2%–84.4% | 83 | 53/64 | 47/64 |

| Controller | Progress moves | Revisits | Repeat refusals | Known-blocked | Mask fallbacks | Deadline + known block | Deadline + revisits, no blocks | Other failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| epoch2 | 799/1866 (42.8%) | 205 | 384 | 751 | 0 | 76 | 0 | 0 |
| B-1 | 983/1652 (59.5%) | 337 | 4 | 340 | 0 | 53 | 0 | 0 |
| B-1 + mask | 1087/1388 (78.3%) | 329 | 0 | 0 | 0 | 0 | 29 | 3 |
| D-1 | 1055/1294 (81.5%) | 242 | 8 | 11 | 0 | 3 | 21 | 0 |
| D-3 | 1079/1368 (78.9%) | 304 | 0 | 0 | 0 | 0 | 30 | 1 |
| D-3 + mask | 1079/1368 (78.9%) | 304 | 0 | 0 | 0 | 0 | 30 | 1 |
| E-1 | 1086/1360 (79.9%) | 283 | 0 | 2 | 0 | 2 | 25 | 1 |
| E-1 + mask | 1086/1360 (79.9%) | 284 | 0 | 0 | 0 | 0 | 27 | 1 |

| Controller | Gained/lost vs B-1 + mask | Exact p | Gained/lost vs D-3 | Exact p |
| --- | --- | --- | --- | --- |
| epoch2 | 4/48 | 1.307e-10 | 10/55 | 1.175e-08 |
| B-1 | 2/23 | 1.943e-05 | 9/31 | 0.0006795 |
| B-1 + mask | 0/0 | 1 | 13/14 | 1 |
| D-1 | 17/9 | 0.1686 | 14/7 | 0.1892 |
| D-3 | 14/13 | 1 | 0/0 | 1 |
| D-3 + mask | 14/13 | 1 | 0/0 | 1 |
| E-1 | 19/15 | 0.6076 | 14/11 | 0.69 |
| E-1 + mask | 19/15 | 0.6076 | 14/11 | 0.69 |

The paired tables use the same case IDs and geometry in both columns of each test. Gained and lost count discordant delivery outcomes. The primary comparison was the unmasked selected E checkpoint versus D-3 on closed C-tight cases. All other p-values are descriptive and unadjusted.

## Seed replicate

D-1s2 reran D-1's one-round recipe with a different layout, collection and training random seed. Its training cases were disjoint from D-1. The observed gap measures the change for this single replicate. More independent seeds would be needed to estimate a population variance.

| Roster | D-1 | D-1s2 | Gap | Gained/lost | Exact p |
| --- | --- | --- | --- | --- | --- |
| selection | 87/128 | 78/128 | -9 (-7.0 pp) | 5/14 | 0.06357 |
| C-tight | 94/128 | 97/128 | +3 (+2.3 pp) | 12/9 | 0.6636 |

## Closed-gate training and selection

D-1 used the v3 observations (adjacent terrain and the last 20 visited cells) with half its training gates closed. D-1g kept v3 and trained on 192 closed gates in 256 new layouts. E-1 trained on exactly those D-1g layouts, with the same seeds and recipe. Its v4 prompt added a post-pickup occupancy map rendering the inspected gate from its displayed height. The policy saw no expert distances or routes. E0 applied this prompt to step 612 without additional training.

The selection table includes the matched first rounds. D-1g versus historical D-1 also changes training geometry because the experiment required fresh layouts. E-1 versus D-1g isolates the new map rendering at the same gate mixture and geometry.

Selection used its original 128 missions, all with 54 ticks of expert slack.

| Controller | Delivered | Wilson 95% | Shortest-path deliveries | Open | Closed |
| --- | --- | --- | --- | --- | --- |
| D0 | 29/128 (22.7%) | 16.3%–30.6% | 26 | 16/64 | 13/64 |
| D-1 | 87/128 (68.0%) | 59.5%–75.4% | 87 | 48/64 | 39/64 |
| D-3 | 90/128 (70.3%) | 61.9%–77.5% | 90 | 50/64 | 40/64 |
| B-1 | 45/128 (35.2%) | 27.4%–43.8% | 33 | 31/64 | 14/64 |
| B-1 + mask | 78/128 (60.9%) | 52.3%–69.0% | 78 | 41/64 | 37/64 |
| D-1s2 | 78/128 (60.9%) | 52.3%–69.0% | 78 | 43/64 | 35/64 |
| D-1g | 84/128 (65.6%) | 57.0%–73.3% | 84 | 44/64 | 40/64 |
| E0 | 29/128 (22.7%) | 16.3%–30.6% | 27 | 15/64 | 14/64 |
| E-1 | 81/128 (63.3%) | 54.7%–71.1% | 81 | 42/64 | 39/64 |

| Controller | Progress moves | Revisits | Repeat refusals | Known-blocked | Mask fallbacks | Deadline + known block | Deadline + revisits, no blocks | Other failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D0 | 960/1631 (58.9%) | 809 | 18 | 83 | 0 | 47 | 46 | 6 |
| D-1 | 1045/1282 (81.5%) | 220 | 3 | 7 | 0 | 4 | 30 | 7 |
| D-3 | 1082/1254 (86.3%) | 175 | 0 | 1 | 0 | 1 | 32 | 5 |
| B-1 | 966/1500 (64.4%) | 207 | 3 | 298 | 0 | 82 | 0 | 1 |
| B-1 + mask | 1093/1302 (83.9%) | 210 | 0 | 0 | 0 | 0 | 37 | 13 |
| D-1s2 | 1080/1302 (82.9%) | 232 | 0 | 0 | 0 | 0 | 41 | 9 |
| D-1g | 1057/1304 (81.1%) | 256 | 0 | 3 | 0 | 3 | 34 | 7 |
| E0 | 971/1646 (59.0%) | 807 | 25 | 105 | 0 | 53 | 44 | 2 |
| E-1 | 1074/1296 (82.9%) | 223 | 0 | 3 | 0 | 2 | 37 | 8 |

| First-round comparison | All +/− | Exact p | Open +/− | Exact p | Closed +/− | Exact p |
| --- | --- | --- | --- | --- | --- | --- |
| D-1g vs D-1 | 9/12 | 0.6636 | 1/5 | 0.2188 | 8/7 | 1 |
| E-1 vs D-1g | 3/6 | 0.5078 | 2/4 | 0.6875 | 1/2 | 1 |
| E-1 vs D-1 | 7/13 | 0.2632 | 0/6 | 0.03125 | 7/7 | 1 |
| E-1 vs E0 | 56/4 | 9.085e-13 | 29/2 | 4.629e-07 | 27/2 | 1.624e-06 |

E-1 delivered on 81/128. E-2 remained ineligible because E-1 did not exceed D-1's 87/128. E-1 won the registered ranking by deliveries, then progressing-move fraction, then earlier round. The winner was locked before its confirmation or development scores.

## Development check

The 32 development missions had expert slack of minimum 65, median 138, maximum 445 ticks. The corresponding C-tight and selection slack was 54 ticks. Development rates describe the more forgiving timing distribution.

| Controller | Delivered | Wilson 95% | Shortest-path deliveries | Open | Closed |
| --- | --- | --- | --- | --- | --- |
| epoch2 | 16/32 (50.0%) | 33.6%–66.4% | 6 | 11/16 | 5/16 |
| B-1 | 25/32 (78.1%) | 61.2%–89.0% | 14 | 16/16 | 9/16 |
| B-1 + mask | 30/32 (93.8%) | 79.9%–98.3% | 25 | 15/16 | 15/16 |
| D-3 | 29/32 (90.6%) | 75.8%–96.8% | 27 | 16/16 | 13/16 |
| D-3 + mask | 29/32 (90.6%) | 75.8%–96.8% | 27 | 16/16 | 13/16 |
| E-1 | 28/32 (87.5%) | 71.9%–95.0% | 24 | 16/16 | 12/16 |
| E-1 + mask | 28/32 (87.5%) | 71.9%–95.0% | 24 | 16/16 | 12/16 |

| Controller | Progress moves | Revisits | Repeat refusals | Known-blocked | Mask fallbacks | Deadline + known block | Deadline + revisits, no blocks | Other failures |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| epoch2 | 214/423 (50.6%) | 68 | 49 | 136 | 0 | 16 | 0 | 0 |
| B-1 | 241/327 (73.7%) | 23 | 0 | 58 | 0 | 7 | 0 | 0 |
| B-1 + mask | 262/278 (94.2%) | 12 | 0 | 0 | 0 | 0 | 2 | 0 |
| D-3 | 253/266 (95.1%) | 11 | 0 | 0 | 0 | 0 | 2 | 1 |
| D-3 + mask | 253/266 (95.1%) | 11 | 0 | 0 | 0 | 0 | 2 | 1 |
| E-1 | 259/278 (93.2%) | 18 | 0 | 0 | 0 | 0 | 3 | 1 |
| E-1 + mask | 259/278 (93.2%) | 18 | 0 | 0 | 0 | 0 | 3 | 1 |

| Controller | Gained/lost vs B-1 + mask | Exact p | Gained/lost vs D-3 | Exact p |
| --- | --- | --- | --- | --- |
| epoch2 | 1/15 | 0.0005188 | 1/14 | 0.0009766 |
| B-1 | 1/6 | 0.125 | 0/4 | 0.125 |
| B-1 + mask | 0/0 | 1 | 2/1 | 1 |
| D-3 | 1/2 | 1 | 0/0 | 1 |
| D-3 + mask | 1/2 | 1 | 0/0 | 1 |
| E-1 | 1/3 | 0.625 | 1/2 | 1 |
| E-1 + mask | 1/3 | 0.625 | 1/2 | 1 |

| Selected controller | Dev baseline | Gained/lost | Exact p |
| --- | --- | --- | --- |
| E-1 | epoch2 | 14/2 | 0.004181 |
| E-1 | B-1 | 4/1 | 0.375 |
| E-1 + mask | epoch2 | 14/2 | 0.004181 |
| E-1 + mask | B-1 | 4/1 | 0.375 |

| Full team | Delivered /32 | Shortest | Open | Closed | Progress | Gained/lost vs scripted | Identical carrier traces | Scout /32 | Explorer /128 | Stuck panel |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| E-1 | 28 | 24 | 16/16 | 12/16 | 93.2% | 0/0 | 32/32 | 32 | 126 | 121/147 |
| E-1 + mask | 28 | 24 | 16/16 | 12/16 | 93.2% | 0/0 | 32/32 | 32 | 126 | 121/147 |

Full-team runs used learned radios and the same carrier. Matching prompts, actions and outcomes share evidence with the scripted runs.

### Development mission delivery-145408

| Controller | Moves | Outcome | Final tick |
| --- | --- | --- | --- |
| E-1 | N N W W W S | delivered | 331 |
| E-1 + mask | N N W W W S | delivered | 331 |

## Five closed-gate C-tight failures

These D-3 failures are ordered by the number of attempts that did not reduce graph distance, then by case ID. The trace lists carrier moves in order. An × marks a refusal, ↩ a return to a previously occupied cell and ⏱ a legal move interrupted by the deadline. Reachable distance is measured from the carrier's final cell to its dispatched dock.

| Case | Expert moves | Attempts | Wasted | Attempts minus expert | Distance still to go | Moves if completed minus expert | Final tick | Trace |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| delivery-4885141811660110493 | 11 | 13 | 1 | 2 | 0 | 2 | 535 | E N S↩ E S E E N N N N N E |
| delivery-5150119684691474937 | 9 | 11 | 1 | 2 | 0 | 2 | 475 | S N↩ N N N E E E E E S |
| delivery-5186395281910154596 | 13 | 15 | 1 | 2 | 0 | 2 | 595 | N S↩ W S S E E E N N N N W N W |
| delivery-5333671438478853314 | 11 | 13 | 1 | 2 | 0 | 2 | 535 | W S N↩ W N N E E E S E S S |
| delivery-6501079976007726945 | 10 | 12 | 1 | 2 | 0 | 2 | 505 | N E E S S N↩ E E S S S S |

The archive includes the exact cells, clocks, decisions, prompt hashes, progress and remaining distance at each turn, alongside the reference path, for each of these five failures.

All five carriers reached the dispatched dock but arrived two moves later than the expert. Those extra moves cost 60 ticks against 54 ticks of slack. Each trace records only one nonprogressing move because the return leg reduced distance by one and counts as progress. The deadline left too little time to complete docking.

## Checkpoints and compute

Every trained round ran one epoch from the SHA-verified step-612 adapter. The dataset retained 3,670 original demonstrations at 9,780 balanced exposures per epoch. Disagreement states received double weight. Tied shortest moves each contributed a label. The 512 original radio prompts retained their original bytes.

| Round | β | Closed training layouts | New visits | Expert takeovers | Aggregate visits | Exposures | Optimizer steps | Adapter SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| D-1g | 0.5 | 192/256 | 2934 | 1488 | 2934 | 14081 | 441 | `60331676dd768129b277dd109b8334a258c5706f363e3c2644ff9eeebc9eeda6` |
| D-1s2 | 0.5 | 128/256 | 2695 | 1338 | 2695 | 13738 | 430 | `614eb8f59d217bdbf12664e4f2c779aa4d055f19053d46058a5be4e298acf663` |
| E-1 | 0.5 | 192/256 | 2890 | 1467 | 2890 | 13950 | 436 | `4795ef06626a5d971a40d1ca03d159ecb9ae3444985a663b0380267dc8a867c6` |

The selected adapter and resumable training state are on `swarm-telepathy-runs` at `/private-carrier-nav-v3/E/round-1/checkpoint`. The D-3 baseline used SHA-256 `e8bc5e53348378cf4de2d298f121468be78d87b92ffc13dbd8cfbc205c031ee8`. All conditions used Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554`.

The 13 stage receipts record **1.217 H200 GPU-hours**. Times cover allocated study execution. Provisioning, CPU exports and local analysis are outside those receipts.

| Stage | Attempt | Duration (s) | Exit | Receipt |
| --- | --- | --- | --- | --- |
| confirm-B-1 | 1 | 214.8 | 0 | `receipts/confirm-B-1-attempt-1.json` |
| confirm-B-1-mask | 1 | 182.5 | 0 | `receipts/confirm-B-1-mask-attempt-1.json` |
| confirm-D-1 | 1 | 173.6 | 0 | `receipts/confirm-D-1-attempt-1.json` |
| confirm-D-3 | 1 | 200.2 | 0 | `receipts/confirm-D-3-attempt-1.json` |
| confirm-D-3-mask | 1 | 167.1 | 0 | `receipts/confirm-D-3-mask-attempt-1.json` |
| confirm-epoch2 | 2 | 218.7 | 0 | `receipts/confirm-epoch2-attempt-2.json` |
| measure-E0 | 1 | 109.3 | 0 | `receipts/measure-E0-attempt-1.json` |
| train-D-1g | 1 | 795.7 | 0 | `receipts/train-D-1g-attempt-1.json` |
| train-D-1s2 | 1 | 862.4 | 0 | `receipts/train-D-1s2-attempt-1.json` |
| train-E-1 | 2 | 892.1 | 0 | `receipts/train-E-1-attempt-2.json` |
| winner-C-dev | 1 | 201.1 | 0 | `receipts/winner-C-dev-attempt-1.json` |
| winner-C-tight | 1 | 193.7 | 0 | `receipts/winner-C-tight-attempt-1.json` |
| winner-dev | 1 | 169.0 | 0 | `receipts/winner-dev-attempt-1.json` |

## Verification and provenance

The immutable protocol was committed before GPU use at `35242637`, SHA-256 `6cf04f1b2a98d28e7a9c610c0486651cabfb05db120fa125314860a6756fdcfb`. The historical v2 selection case file retained SHA-256 `fa7d353078986bfd1f0db0be4639c4f2d7be6aa7f665b346d5bf0548af576e85`.

All 91 delivery tests passed in the pinned Halo image on CPU (18 warnings). Two additional focused tests checked exact McNemar tails and discordant-pair counting by gate state.

The layout audit found zero overlap in seeds or gate-variant footprints across the 1,024 new layouts and the historical inventory. All 2,048 new footprints were distinct from the 6,864 prior footprints. The paired E-1 and D-1g policies shared one registered training roster.

The independent audit replayed all 25 new score reports and checked 8,519 training decisions, all 13 successful GPU receipts, and all five selected failure traces.

The initial epoch-two confirmation and E-1 launch requests encountered provider rate limits before GPU allocation. Retries completed. Time spent before a successful runtime receipt is unmeasured.

The local log stream disconnected after the D-1s2 checkpoint was saved. The private volume retained its completed scoring stage and exit-zero runtime receipt. Checkpoint hashes and score coverage were verified from that receipt. The training run was not repeated.

All missions in this experiment used the procedural grid. Gazebo and Isaac blind rosters stayed sealed. Joint training remained off.

Extract the evidence archive and run `sha256sum --quiet -c SHA256SUMS` from its root. To regenerate the report inside the Halo image, run `bash reproduction/analysis/reproduce.sh` from the extracted archive root. The archive contains roster and model identities, stage receipts, raw score traces, immutable protocol, compact checkpoint receipts, and case-level paired results.
