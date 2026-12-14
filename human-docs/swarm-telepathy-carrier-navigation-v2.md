# Carrier navigation v2 on the Swarm Telepathy grid

Bprime-3 delivered 24/32 unmasked and 28/32 masked on development. D-3 delivered 29/32 unmasked and 29/32 masked on development. B-1 had delivered 25/32 unmasked and 30/32 masked under the same controls.

On the selection roster, the v3 carrier prompt plus one DAgger round delivered most of the measured gain. D0 delivered 29/128 before training and D-1 delivered 87/128 after one round, recovering 61 missions and losing three (exact McNemar p = 4.74 × 10⁻¹⁵). D-2, D-3 and D-4 delivered 88, 90 and 89. Across all six pairwise comparisons of trained D checkpoints, exact p-values ranged from 0.629 to 1.00. The revised loop alone showed no measurable benefit in its refusal-memory control. This comparison does not establish equivalence. Bprime-3 delivered 61/128 against 62/128 for the earlier B-3, gaining 13 and losing 14 (p = 1.00).

D-3 met the 26/32 unmasked gate. The global stopping rule ended training before conditional RL. A masked result cannot open this gate.

## Batch width and deadlines

The registered scoring rule chose batch width 1. Both modes used an 18-tick deadline buffer. Historical v1 scores below retain their original clocks.

Slack is the buffered deadline minus the tick at which the reference expert finishes docking. Each ideal carrier move costs 30 ticks. Selection permits just one wasted 30-tick attempt on every layout. Development deadlines vary, so compare policies within each roster. A shortest-path delivery succeeds with exactly the expert's carrier move count. Every gate-split denominator below counts distinct layouts in that gate state.

| Roster | Buffer (ticks) | Layouts | Minimum slack | Median slack | Maximum slack |
| --- | ---: | ---: | ---: | ---: | ---: |
| Selection | 18 | 128 | 54 | 54 | 54 |
| Development | 18 | 32 | 65 | 138 | 445 |
| Archived v1 development | 0 | 32 | 83 | 156 | 463 |

Development slack in ticks (number of layouts) was 65 (2), 69 (1), 71 (1), 73 (2), 101 (3), 103 (1), 125 (2), 127 (2), 129 (1), 133 (1), 143 (1), 161 (1), 163 (1), 189 (2), 191 (1), 235 (1), 255 (1), 259 (2), 285 (1), 293 (1), 319 (2), 383 (1), 445 (1). The two middle values were 133 and 143 ticks. Archived v1 adds 18 ticks to each value.

| Checkpoint | Mode | Width | Delivered /32 | Shortest-path deliveries | Open deliveries | Closed deliveries | Stuck panel /147 | Different / matched turns | Different / same-prompt turns | Unmatched turns, 1 / candidate | Gained / lost vs 1 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| epoch2 | correct | 1 | 16 | 6 | 11/16 | 5/16 | 1 | 0/423 | 0/423 | 0/0 | 0/0 |
| epoch2 | correct | 8 | 16 | 7 | 11/16 | 5/16 | 1 | 32/417 | 3/382 | 6/0 | 0/0 |
| epoch2 | correct | 16 | 16 | 6 | 11/16 | 5/16 | 0 | 42/418 | 4/368 | 5/0 | 0/0 |
| epoch2 | full | 1 | 16 | 6 | 11/16 | 5/16 | 1 | 0/423 | 0/423 | 0/0 | 0/0 |
| epoch2 | full | 8 | 16 | 7 | 11/16 | 5/16 | 1 | 32/417 | 3/382 | 6/0 | 0/0 |
| epoch2 | full | 16 | 16 | 6 | 11/16 | 5/16 | 0 | 42/418 | 4/368 | 5/0 | 0/0 |
| B-1 | correct | 1 | 25 | 14 | 16/16 | 9/16 | 61 | 0/327 | 0/327 | 0/0 | 0/0 |
| B-1 | correct | 8 | 25 | 14 | 16/16 | 9/16 | 59 | 16/326 | 2/306 | 1/0 | 0/0 |
| B-1 | correct | 16 | 24 | 14 | 16/16 | 8/16 | 60 | 22/327 | 4/294 | 0/3 | 0/1 |
| B-1 | full | 1 | 25 | 14 | 16/16 | 9/16 | 61 | 0/327 | 0/327 | 0/0 | 0/0 |
| B-1 | full | 8 | 25 | 14 | 16/16 | 9/16 | 59 | 16/326 | 2/306 | 1/0 | 0/0 |
| B-1 | full | 16 | 24 | 14 | 16/16 | 8/16 | 60 | 22/327 | 4/294 | 0/3 | 0/1 |

The action comparison aligns the carrier turns within each case. The same-prompt column counts different commands only where both runs saw exactly the same prompt. The unmatched columns count carrier turns after the shorter trajectory ended.

## Selection on 128 held-out layouts

| Checkpoint or controller | Delivered | Shortest-path deliveries | Open deliveries | Closed deliveries | Toward dock / moves | Revisits | Repeat refusals | Known blocked | Mask fallbacks | Failure classes¹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| epoch2 | 24 | 14 | 14/64 | 10/64 | 719/1677 (42.9%) | 224 | 291 | 648 | 0 | 102 / 0 / 2 |
| A-3 | 57 | 41 | 37/64 | 20/64 | 916/1470 (62.3%) | 307 | 134 | 283 | 0 | 67 / 2 / 2 |
| B-1 | 45 | 33 | 31/64 | 14/64 | 966/1500 (64.4%) | 207 | 3 | 298 | 0 | 82 / 0 / 1 |
| B-1-mask | 78 | 78 | 41/64 | 37/64 | 1093/1302 (83.9%) | 210 | 0 | 0 | 0 | 0 / 37 / 13 |
| B-3 | 62 | 47 | 37/64 | 25/64 | 1019/1446 (70.5%) | 341 | 0 | 140 | 0 | 57 / 4 / 5 |
| Bprime-1 | 53 | 38 | 35/64 | 18/64 | 949/1488 (63.8%) | 252 | 0 | 274 | 0 | 74 / 0 / 1 |
| Bprime-2 | 55 | 37 | 41/64 | 14/64 | 984/1469 (67.0%) | 260 | 0 | 223 | 0 | 70 / 0 / 3 |
| Bprime-3 | 61 | 49 | 40/64 | 21/64 | 951/1451 (65.5%) | 328 | 0 | 199 | 0 | 64 / 1 / 2 |
| Bprime-3-mask | 76 | 76 | 45/64 | 31/64 | 1031/1344 (76.7%) | 390 | 0 | 0 | 0 | 0 / 45 / 7 |
| Bprime-4 | 47 | 40 | 30/64 | 17/64 | 983/1512 (65.0%) | 371 | 0 | 186 | 0 | 77 / 3 / 1 |
| Bprime0 | 20 | 13 | 12/64 | 8/64 | 847/1659 (51.1%) | 242 | 61 | 470 | 0 | 107 / 0 / 1 |
| D-1 | 87 | 87 | 48/64 | 39/64 | 1045/1282 (81.5%) | 220 | 3 | 7 | 0 | 4 / 30 / 7 |
| D-2 | 88 | 88 | 47/64 | 41/64 | 1065/1264 (84.3%) | 177 | 0 | 1 | 0 | 1 / 34 / 5 |
| D-3 | 90 | 90 | 50/64 | 40/64 | 1082/1254 (86.3%) | 175 | 0 | 1 | 0 | 1 / 32 / 5 |
| D-3-mask | 90 | 90 | 50/64 | 40/64 | 1083/1254 (86.4%) | 176 | 0 | 0 | 0 | 0 / 33 / 5 |
| D-4 | 89 | 89 | 49/64 | 40/64 | 1078/1250 (86.2%) | 188 | 0 | 0 | 0 | 0 / 34 / 5 |
| D0 | 29 | 26 | 16/64 | 13/64 | 960/1631 (58.9%) | 809 | 18 | 83 | 0 | 47 / 46 / 6 |

¹ Failure classes throughout the tables are deadline with a known-blocked move, deadline with a revisit and zero blocked moves, and other. A revisit is an accepted move into a previously occupied cell. A repeat refusal counts an already-refused direction from the same departure cell. The progress denominator includes all carrier moves.

The selection roster contained 128 fresh layouts, 64 with a closed gate. The allocator excluded 4,304 prior footprints. The recorded overlap count was zero. Its case-file SHA-256 is `fa7d353078986bfd1f0db0be4639c4f2d7be6aa7f665b346d5bf0548af576e85`. Its rows carry the legacy label `split: development` and the role marker `split_slot: selection`. The latter identifies the held-out selection cases. The case file retains its registered hash.

Selection has 54 slack ticks on every layout, while development slack ranges from 65 to 445. Bprime-3 won its arm on the fresh roster with 61/128. On development it delivered 24/32 unmasked and 28/32 masked. Its checkpoint is `/private-carrier-nav-v2/Bprime/round-3/checkpoint` on `swarm-telepathy-runs`. Its adapter SHA-256 is `8f21b5c23867888bd45acb4265677dc26f9c0d2ce56736fdf8d980550ea519bc`. D-3 won its arm on the fresh roster with 90/128. On development it delivered 29/32 unmasked and 29/32 masked. Its checkpoint is `/private-carrier-nav-v2/D/round-3/checkpoint` on `swarm-telepathy-runs`. Its adapter SHA-256 is `e8bc5e53348378cf4de2d298f121468be78d87b92ffc13dbd8cfbc205c031ee8`.

| Selection condition | Gained/lost vs 612 | Exact p | Gained/lost vs B-1 | Exact p |
| --- | --- | --- | --- | --- |
| A-3 | 41/8 | 1.965e-06 | 23/11 | 0.05761 |
| B-1 | 31/10 | 0.00145 | 0/0 | 1 |
| B-1-mask | 56/2 | 1.188e-14 | 35/2 | 1.024e-08 |
| B-3 | 45/7 | 6.974e-08 | 30/13 | 0.01372 |
| Bprime-1 | 35/6 | 4.874e-06 | 16/8 | 0.1516 |
| Bprime-2 | 39/8 | 5.54e-06 | 22/12 | 0.1214 |
| Bprime-3 | 43/6 | 5.728e-08 | 24/8 | 0.007 |
| Bprime-3-mask | 58/6 | 9.029e-12 | 38/7 | 3.121e-06 |
| Bprime-4 | 32/9 | 0.0004309 | 20/18 | 0.8714 |
| Bprime0 | 4/8 | 0.3877 | 8/33 | 0.0001122 |
| D-1 | 67/4 | 8.736e-16 | 49/7 | 7.455e-09 |
| D-2 | 68/4 | 4.621e-16 | 49/6 | 1.823e-09 |
| D-3 | 70/4 | 1.29e-16 | 53/8 | 2.986e-09 |
| D-3-mask | 70/4 | 1.29e-16 | 53/8 | 2.986e-09 |
| D-4 | 70/5 | 9.818e-16 | 51/7 | 2.402e-09 |
| D0 | 17/12 | 0.4583 | 13/29 | 0.01952 |
| epoch2 | 0/0 | 1 | 10/31 | 0.00145 |

All 90 unmasked D-3 deliveries followed shortest paths. D-3 delivered 50/64 open-gate missions and 40/64 closed-gate missions. Of its 38 failures, 32 timed out after a revisit with no blocked move. Twelve failures had just one non-progressing attempt (carrier attempts minus moves toward the dispatch). Each of the twelve used two more attempts than the expert. Relative to B-1 with the legal mask, D-3 gained 24 cases and lost 12, for 90 versus 78 deliveries (exact paired p = 0.06525).

Selection-set contrasts reuse the roster that ranked the checkpoints. Their unadjusted p-values describe those cases only.

## Development results on 32 missions

| Checkpoint | Mode | Delivered | Shortest-path deliveries | Open deliveries | Closed deliveries | Toward dock / moves | Revisits | Repeat refusals | Known blocked | Mask fallbacks | Failure classes¹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| epoch2 | correct | 16 | 6 | 11/16 | 5/16 | 214/423 (50.6%) | 68 | 49 | 136 | 0 | 16 / 0 / 0 |
| epoch2 | full | 16 | 6 | 11/16 | 5/16 | 214/423 (50.6%) | 68 | 49 | 136 | 0 | 16 / 0 / 0 |
| B-1 | correct | 25 | 14 | 16/16 | 9/16 | 241/327 (73.7%) | 23 | 0 | 58 | 0 | 7 / 0 / 0 |
| B-1 | full | 25 | 14 | 16/16 | 9/16 | 241/327 (73.7%) | 23 | 0 | 58 | 0 | 7 / 0 / 0 |
| B-1-mask | correct | 30 | 25 | 15/16 | 15/16 | 262/278 (94.2%) | 12 | 0 | 0 | 0 | 0 / 2 / 0 |
| B-1-mask | full | 30 | 25 | 15/16 | 15/16 | 262/278 (94.2%) | 12 | 0 | 0 | 0 | 0 / 2 / 0 |
| Bprime-3 | correct | 24 | 13 | 14/16 | 10/16 | 249/337 (73.9%) | 64 | 0 | 38 | 0 | 8 / 0 / 0 |
| Bprime-3 | full | 24 | 13 | 14/16 | 10/16 | 249/337 (73.9%) | 64 | 0 | 38 | 0 | 8 / 0 / 0 |
| Bprime-3-mask | correct | 28 | 25 | 13/16 | 15/16 | 260/297 (87.5%) | 58 | 0 | 0 | 0 | 0 / 4 / 0 |
| Bprime-3-mask | full | 28 | 25 | 13/16 | 15/16 | 260/297 (87.5%) | 58 | 0 | 0 | 0 | 0 / 4 / 0 |
| D-3 | correct | 29 | 27 | 16/16 | 13/16 | 253/266 (95.1%) | 11 | 0 | 0 | 0 | 0 / 2 / 1 |
| D-3 | full | 29 | 27 | 16/16 | 13/16 | 253/266 (95.1%) | 11 | 0 | 0 | 0 | 0 / 2 / 1 |
| D-3-mask | correct | 29 | 27 | 16/16 | 13/16 | 253/266 (95.1%) | 11 | 0 | 0 | 0 | 0 / 2 / 1 |
| D-3-mask | full | 29 | 27 | 16/16 | 13/16 | 253/266 (95.1%) | 11 | 0 | 0 | 0 | 0 / 2 / 1 |
| D0 | correct | 13 | 7 | 9/16 | 4/16 | 251/439 (57.2%) | 228 | 8 | 28 | 0 | 10 / 9 / 0 |
| D0 | full | 13 | 7 | 9/16 | 4/16 | 251/439 (57.2%) | 228 | 8 | 28 | 0 | 10 / 9 / 0 |

On the development clock, 27 of D-3's 29 deliveries followed shortest paths. Against B-1 with the legal mask, D-3 gained one case and lost two (29 versus 30, exact paired p = 1.00). Across selection and development combined under correct dispatch, D-3 chose one visibly blocked move in 1,520 attempts. The selection denominator contributes 1,254 attempts and the development denominator contributes 266.

### Radio accuracy, stuck states and full-team agreement

| Checkpoint | Scout /32 | Explorer /128 | Stuck /147 | Scout agreement /32 | Explorer agreement /32 | Same carrier prompts /32 |
| --- | --- | --- | --- | --- | --- | --- |
| epoch2 | 32 | 126 | 1 | 32 | 32 | 32 |
| B-1 | 32 | 125 | 61 | 32 | 32 | 32 |
| B-1-mask | 32 | 125 | 127 | 32 | 32 | 32 |
| Bprime-3 | 32 | 123 | 82 | 32 | 32 | 32 |
| Bprime-3-mask | 32 | 123 | 133 | 32 | 32 | 32 |
| D-3 | 32 | 125 | 128 | 32 | 32 | 32 |
| D-3-mask | 32 | 125 | 128 | 32 | 32 | 32 |
| D0 | 32 | 126 | 102 | 32 | 32 | 32 |

Agreement compares the full team's actions and carrier prompt hashes with the scripted-dispatch trajectory on the same case. Identical trajectories measure one mission outcome under two controller modes.

### Paired results

| Checkpoint | Mode | Deliveries | Wilson 95% | Gain/loss vs 612 | Exact p | Δ pp 95% | Gain/loss vs B-1 | Exact p | Δ pp 95% |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| epoch2 | correct | 16/32 | 33.6%–66.4% | 0/0 | 1 | +0.0 to +0.0 | 1/10 | 0.01172 | -46.9 to -9.4 |
| epoch2 | full | 16/32 | 33.6%–66.4% | 0/0 | 1 | +0.0 to +0.0 | 1/10 | 0.01172 | -46.9 to -9.4 |
| B-1 | correct | 25/32 | 61.2%–89.0% | 10/1 | 0.01172 | +9.4 to +46.9 | 0/0 | 1 | +0.0 to +0.0 |
| B-1 | full | 25/32 | 61.2%–89.0% | 10/1 | 0.01172 | +9.4 to +46.9 | 0/0 | 1 | +0.0 to +0.0 |
| B-1-mask | correct | 30/32 | 79.9%–98.3% | 15/1 | 0.0005188 | +25.0 to +62.5 | 6/1 | 0.125 | +0.0 to +31.2 |
| B-1-mask | full | 30/32 | 79.9%–98.3% | 15/1 | 0.0005188 | +25.0 to +62.5 | 6/1 | 0.125 | +0.0 to +31.2 |
| Bprime-3 | correct | 24/32 | 57.9%–86.7% | 11/3 | 0.05737 | +3.1 to +46.9 | 2/3 | 1 | -15.6 to +9.4 |
| Bprime-3 | full | 24/32 | 57.9%–86.7% | 11/3 | 0.05737 | +3.1 to +46.9 | 2/3 | 1 | -15.6 to +9.4 |
| Bprime-3-mask | correct | 28/32 | 71.9%–95.0% | 13/1 | 0.001831 | +18.8 to +56.2 | 6/3 | 0.5078 | -9.4 to +28.1 |
| Bprime-3-mask | full | 28/32 | 71.9%–95.0% | 13/1 | 0.001831 | +18.8 to +56.2 | 6/3 | 0.5078 | -9.4 to +28.1 |
| D-3 | correct | 29/32 | 75.8%–96.8% | 14/1 | 0.0009766 | +21.9 to +59.4 | 4/0 | 0.125 | +3.1 to +25.0 |
| D-3 | full | 29/32 | 75.8%–96.8% | 14/1 | 0.0009766 | +21.9 to +59.4 | 4/0 | 0.125 | +3.1 to +25.0 |
| D-3-mask | correct | 29/32 | 75.8%–96.8% | 14/1 | 0.0009766 | +21.9 to +59.4 | 4/0 | 0.125 | +3.1 to +25.0 |
| D-3-mask | full | 29/32 | 75.8%–96.8% | 14/1 | 0.0009766 | +21.9 to +59.4 | 4/0 | 0.125 | +3.1 to +25.0 |
| D0 | correct | 13/32 | 25.5%–57.7% | 4/7 | 0.5488 | -28.1 to +9.4 | 1/13 | 0.001831 | -56.2 to -18.8 |
| D0 | full | 13/32 | 25.5%–57.7% | 4/7 | 0.5488 | -28.1 to +9.4 | 1/13 | 0.001831 | -56.2 to -18.8 |

The development table contains 8 checkpoint/controller conditions at the fixed width. Width probes are reported separately. Each exact two-sided McNemar p-value tests the discordant mission pairs. Values are unadjusted for the comparisons. Wilson intervals apply to individual delivery rates. Paired percentage-point intervals are percentile intervals from the exact empirical paired bootstrap across 32 case IDs.

### One mission, delivery-145408

| Checkpoint | Scripted-dispatch carrier moves | Outcome | Terminal tick |
| --- | --- | --- | --- |
| epoch2 | S S× E× S× E× S× E× S× E× S× E× S× E× S× E× S× E× S× E× S× E× | deadline | 650 |
| B-1 | N N W W S W | delivered | 331 |
| B-1-mask | N N W W S W | delivered | 331 |
| Bprime-3 | N N W W S W | delivered | 331 |
| Bprime-3-mask | N N W W S W | delivered | 331 |
| D-3 | N N W W W S | delivered | 331 |
| D-3-mask | N N W W W S | delivered | 331 |
| D0 | N S N S N S N S N S N S N S S N S N S N N | deadline | 650 |

× marks a refused move. Full-team and correct-dispatch traces include every decision, tick and position in the evidence.

## What changed

The registered B′ arm keeps the refusal-memory prompt and changes the training loop. Each round collects with the previous policy, then starts optimization from the same step-612 adapter on all demonstrations and accumulated visits. The expert mixing probabilities are 0.5, 0.3, 0.15 and 0.05. A non-shortest model proposal earns twice the usual imitation exposure.

Arm D changes the task observation. It adds four displayed-neighbor labels and up to 20 occupied cells in order. Replay of the original 3,670 demonstrations preserved all 512 scout and explorer prompts byte for byte with either prompt. D0 uses this prompt with the original step-612 weights. Legal-move decoding changes the controller. It masks directions leading to displayed walls or a reported closed gate and uses the original menu if all four directions are masked.

| Round | β | New visits | Expert takeovers | Aggregate visits | Distinct prompts | Disagreements | Exposures | Optimizer steps | Saved adapter SHA-256 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Bprime-1 | 0.5 | 2620 | 1346 | 2620 | 2620 | 878 | 13659 | 427 | `16332910002f0a8e76a87be85574bc7c0a30ca1c78697f007df4ad198cb20064` |
| Bprime-2 | 0.3 | 2675 | 789 | 5295 | 5295 | 1601 | 17416 | 545 | `ba51caa5b4bd6b62fe27d46df56e0043ccb7e826a2b5f053be67800f92fc4fca` |
| Bprime-3 | 0.15 | 2740 | 413 | 8035 | 8035 | 2321 | 21292 | 666 | `8f21b5c23867888bd45acb4265677dc26f9c0d2ce56736fdf8d980550ea519bc` |
| Bprime-4 | 0.05 | 2829 | 169 | 10864 | 10864 | 3140 | 25441 | 796 | `4d3960d83c5d62cb5a60ad2c48d12f720b64dc8586365019d898e3e11196aea5` |
| D-1 | 0.5 | 2737 | 1397 | 2737 | 2737 | 888 | 13829 | 433 | `2140410a7139b1db27b5edb293672b359127bb54de540edc160d03bb24067a39` |
| D-2 | 0.3 | 2410 | 710 | 5147 | 5147 | 1199 | 16908 | 529 | `40dfa2ca475f47763b301a341c553642d5557cada16a76e6ea352b18ca10c5e5` |
| D-3 | 0.15 | 2390 | 353 | 7537 | 7537 | 1453 | 19962 | 624 | `e8bc5e53348378cf4de2d298f121468be78d87b92ffc13dbd8cfbc205c031ee8` |
| D-4 | 0.05 | 2428 | 140 | 9965 | 9965 | 1768 | 23113 | 723 | `284863c65d077d5e58036ee0b92d0a0cd87032da6af386f6d034dd62406f497e` |

Bprime-4 retained one full epoch over 25,441 exposures and took 796 optimizer steps.

## Archived v1 trajectories

| V1 checkpoint or controller | Delivered | Shortest-path deliveries | Open deliveries | Closed deliveries | Toward dock / moves | Revisits | Repeat refusals | Known blocked | Mask fallbacks | Failure classes¹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| frozen | 0 | 0 | 0/16 | 0/16 | 34/581 (5.9%) | 33 | 473 | 506 | 0 | 32 / 0 / 0 |
| epoch2 | 16 | 6 | 11/16 | 5/16 | 208/427 (48.7%) | 66 | 60 | 147 | 0 | 16 / 0 / 0 |
| A-1 | 19 | 11 | 14/16 | 5/16 | 163/385 (42.3%) | 35 | 154 | 195 | 0 | 13 / 0 / 0 |
| A-2 | 18 | 13 | 10/16 | 8/16 | 221/389 (56.8%) | 92 | 57 | 99 | 0 | 14 / 0 / 0 |
| A-3 | 20 | 13 | 12/16 | 8/16 | 237/369 (64.2%) | 99 | 39 | 66 | 0 | 12 / 0 / 0 |
| B-0 | 15 | 5 | 10/16 | 5/16 | 235/425 (55.3%) | 75 | 18 | 118 | 0 | 17 / 0 / 0 |
| B-1 | 25 | 12 | 16/16 | 9/16 | 243/335 (72.5%) | 29 | 0 | 60 | 0 | 7 / 0 / 0 |
| B-2 | 19 | 12 | 11/16 | 8/16 | 246/384 (64.1%) | 113 | 0 | 51 | 0 | 13 / 0 / 0 |
| B-3 | 22 | 11 | 12/16 | 10/16 | 266/362 (73.5%) | 90 | 0 | 34 | 0 | 9 / 1 / 0 |
| C-1 | 22 | 11 | 13/16 | 9/16 | 260/375 (69.3%) | 72 | 0 | 58 | 0 | 10 / 0 / 0 |
| C-2 | 20 | 8 | 12/16 | 8/16 | 268/391 (68.5%) | 80 | 0 | 62 | 0 | 12 / 0 / 0 |
| C-3 | 19 | 9 | 12/16 | 7/16 | 267/390 (68.5%) | 75 | 0 | 63 | 0 | 13 / 0 / 0 |

Archived training-checkpoint navigation counts were identical in both controller modes. The frozen full-team exception is shown below. Both complete per-mode score files are included for every checkpoint.

| V1 checkpoint or controller | Delivered | Shortest-path deliveries | Open deliveries | Closed deliveries | Toward dock / moves | Revisits | Repeat refusals | Known blocked | Mask fallbacks | Failure classes¹ |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| Frozen full team | 0 | 0 | 0/16 | 0/16 | 31/581 (5.3%) | 22 | 485 | 520 | 0 | 32 / 0 / 0 |

Accepted revisits in the replay were 29 for B-1, 113 for B-2, 90 for B-3 and 99 for A-3. The review supplied 31, 119, 92 and 102 respectively. The review counts are reproduced by starting with an empty set and counting unblocked stationary deadline attempts. The registered metric includes the initial cell in the visit history and counts a transition only when the carrier changes cell. All seven B-1 failures reached their deadlines after 10–18 attempted moves and included a visibly blocked move. Of B-1's 60 known-blocked moves, 46 targeted walls and 14 targeted reported closed gates.

The full policy matched the scripted scout and explorer actions and every carrier prompt on all 32 missions in each archived trained condition. The frozen policy matched every carrier prompt on eight. The earlier study compared ten non-baseline candidate conditions on the same 32 cases, including the memory-only control. Selection on those cases makes its winning score optimistic.

The memory arm peaked in round one, at 25 deliveries. The original-prompt arm reached 19 in round one, 18 in round two and 20 in round three. Those observations motivate testing the aggregate training loop, but cannot isolate expert mixing from optimizer history.

| Reference for v1 B-1 | Gained / lost | Exact p |
| --- | --- | --- |
| epoch2 | 10 / 1 | 0.01172 |
| A-1 | 7 / 1 | 0.07031 |
| A-3 | 7 / 2 | 0.1797 |

C-1 gained zero missions and lost three against B-1. C-3 gained zero and lost six. On GRPO update two, five of eight groups had no variation in delivery and all eight had policy signal. This establishes that nonterminal rewards distinguished branches in those five groups. The contribution to the total gradient was not measured.

## Compute, verification and evidence

Runtime receipts account for 2.541 GPU-hours. The table covers hardware allocation time inside the measured stage functions and excludes image provisioning and local CPU analysis.

| Stage receipt | Seconds | Status |
| --- | --- | --- |
| calibrate-B-1-attempt-3.json | 173.8 | 0 |
| calibrate-epoch2-attempt-3.json | 180.1 | 0 |
| measure-A-3-attempt-1.json | 92.7 | 0 |
| measure-B-1-attempt-1.json | 110.9 | 0 |
| measure-B-1-mask-attempt-1.json | 155.4 | 0 |
| measure-B-3-attempt-1.json | 105.2 | 0 |
| measure-Bprime0-attempt-1.json | 116.3 | 0 |
| measure-D0-attempt-1.json | 199.6 | 0 |
| measure-epoch2-attempt-1.json | 110.3 | 0 |
| train-Bprime-1-attempt-1.json | 655.9 | 0 |
| train-Bprime-2-attempt-1.json | 804.9 | 0 |
| train-Bprime-3-attempt-1.json | 942.6 | 0 |
| train-Bprime-4-attempt-1.json | 1083.6 | 0 |
| train-D-1-attempt-1.json | 792.8 | 0 |
| train-D-2-attempt-1.json | 919.4 | 0 |
| train-D-3-attempt-1.json | 1028.2 | 0 |
| train-D-4-attempt-1.json | 1160.5 | 0 |
| winner-Bprime-attempt-1.json | 256.7 | 0 |
| winner-D-attempt-1.json | 258.2 | 0 |

All 81 integrated tests passed in 29.23 seconds in the pinned Halo image on CPU. The lightweight local test container lacked s3fs. The first remote CPU execution path returned HTTP 403, then the image-function path ran the suite successfully. These CPU checks consumed no GPU-hours.

The first calibration launcher attempts stopped locally before allocation. The next attempts failed during image hydration on a missing NAV_STAGE setting before the measured function started, and produced no GPU runtime receipt. After correcting that import, both calibration stages completed. Provider time before those runtime receipts is unverified.

The study measured the grid controller. The native Gazebo and Isaac rosters stayed sealed. Joint training stayed off.

A workspace reconnect interrupted the B′-3 log stream, and the provider connection closed during D-3 scoring and D-4 training. All three stages completed on the private volume and had successful runtime receipts. Their evidence was recovered without repeating a round.

Ruff passed on the changed modules. Every archived and new mission score was independently checked from map geometry, station dispatch and cell transitions. All DAgger visits, expert-mixing decisions, tie labels, data exposures and optimizer step counts were replayed. The repository documentation checker reported six pre-existing broken anchors in other files.

Every GPU runtime receipt names the same protocol SHA-256, `2c2ad2c193f6e3b3e3c7c65802504f04938586a8d62eaf58b46710ff7100ae48`. The private checkpoint volume is `swarm-telepathy-runs`. Large optimizer and weight files are stored there alongside their pre-evaluation hash receipts.

Extract the evidence archive and run `sha256sum --quiet -c SHA256SUMS` from its root. The package includes paired case IDs, progress metrics, trajectories, masks, split hashes, the frozen protocol and stage receipts.

## Changelog

December 10, 2026. Replayed the reference expert at each roster's actual buffer and added the slack distribution, shortest-path counts and gate splits for the measured checkpoints. Added paired comparisons of the training loops, D rounds and masked B-1. Corrected the attribution to the v3 observation and one DAgger round and documented the selection case label. The original v2 archive preserves the report as published at `cfb03642`. The correction supplement contains the per-case expert clocks, paired counts and a reproduction script. [Correction supplement](../swarm_telepathy/results/carrier-navigation-v3/v2-corrections.tar.gz)
