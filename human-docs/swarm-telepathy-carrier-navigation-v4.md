# Carrier navigation v4

**P missed its adoption criterion and the registered rule kept C.** On 384 fresh K-dev geometries, the three P checkpoints completed 858/1,152 missions. Their matched single-move controls completed 951/1,152. Planning changed the delivery rate by -8.1 percentage points (paired case sign-flip p = 2e-05, descriptive 95% case-bootstrap interval -11.4 to -4.9 points).

**C-1-s3 won the S4 selection within arm C.** It delivered 187/256 on S4. On the final 32 development missions it delivered 26/32 with a correct dispatch and 26/32 with the learned radio roles. With the legal-move mask these counts were 26/32 and 26/32.

The deployable controller change is the revisit guard, which improved delivery against the same legally masked checkpoint on K-dev for D-1 (26/8 paired gains/losses, p = 0.002935), C-1-s3 (30/9 paired gains/losses, p = 0.001065).

## What changed

Each training starts from Qwen/Qwen3-4B-Instruct-2507 revision `cdbee75f17c01a7cc42f958dc650907174af0554` and the same step-612 adapter, SHA-256 `b301b467c7513c1939f78e5955538a759df29be56281c31f848d607c979da5ea`. The scout reports the bearing and the explorer dispatches the carrier to a dock. The carrier navigates a procedural post-pickup grid with visible adjacent terrain, refusal memory and its last 20 visited cells. Each move costs 30 ticks and docking costs 105. An authorized delivery requires reaching the correct dock with enough time left. This study measures decisions in the grid simulator. Native Gazebo and Isaac outcomes remain sealed.

C reproduces the one-round D-1 recipe. P learns to produce a complete route from its current cell to the communicated dock and then a single MOVE. Each turn executes only MOVE. Both arms use three paired sets of 256 fresh training geometries and the same collection and trainer seeds within each pair. The warm policy and expert each have 0.5 probability of controlling a collection turn. All tied shortest first moves receive training targets, with double weight for disagreements. Each adapter trains one aggregate epoch at rank 32, batch 32 and learning rate 3e-5. The 3,670 original demonstrations stay in replay. P uses complete carrier-route token supervision and preserves the radio examples. This is DAgger supervised imitation.

The raw P controller decodes freely up to 192 tokens. Truncation or a malformed two-line reply terminates the mission as an invalid action. Valid MOVE replies execute even when they disagree with the proposed route. The legal controller masks locally blocked directions, and the guard further excludes previously visited destinations whenever an unvisited legal move exists. These controller changes apply only to MOVE. The guard keeps the entire mission's visited set. Its fallback restores the legal menu when every legal destination was visited.

The route intervention retains the original carrier system instruction to give a single move and appends the two-line request to the user message. The experiment measures this specific prompt and output design together. It does not isolate the effect of this instruction conflict or of route supervision alone.

### What the six warm policies visited

The table describes data collection before each optimizer run. Mixed delivery counts include expert takeovers. Invalid raw counts include a bad warm-policy reply even when the expert overrode it. Disagreements compare the raw move with all shortest first moves available at the visited state. Unequal visit counts can arise from different policy actions and early termination on the same registered layout.

| Arm/seed | Visits | Tied targets | Expert takeovers | Invalid raw | Disagreements | Mixed deliveries /256 | Invalid endings /256 | Training exposures | Optimizer steps |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-1-s1 | 2548 | 319 | 1258 | 0 | 725 | 142 | 0 | 13397 | 419 |
| C-1-s2 | 2704 | 353 | 1332 | 0 | 842 | 135 | 0 | 13715 | 429 |
| C-1-s3 | 2728 | 316 | 1379 | 0 | 844 | 121 | 0 | 13703 | 429 |
| P-1-s1 | 554 | 39 | 267 | 477 | 507 | 3 | 252 | 10909 | 341 |
| P-1-s2 | 564 | 57 | 271 | 492 | 518 | 3 | 253 | 10963 | 343 |
| P-1-s3 | 621 | 45 | 312 | 507 | 546 | 5 | 251 | 11022 | 345 |

A malformed executed reply ends a collection episode immediately. Across three seeds 756 of 768 P collections terminated on an invalid reply. P visited 1,739 carrier states versus 7,980 for C. Only 263 of 1,739 warm P proposals parsed. Of the rest, 590 hit the length limit and 886 finished with malformed text. Median decisions per mission were two in all three P collections and nine, nine and ten in C. The P epochs consequently took 341, 343 and 345 optimizer steps, versus 419, 429 and 429 for C. The comparison measures the complete route-format recipe, including its effect on data coverage and optimizer steps.

## Geometry and scoring

All 1,792 fresh geometries passed expert delivery using an 18-tick deadline buffer. Open and closed footprints shared zero hashes with the 8,912 historical footprints or any other new layout. Each P/C seed pair shares its registered 256 training cases. Single-policy intervals below are Wilson 95%. Every scored mission used batch width one.

| Roster | Cases | Open/closed | Slack min/median/max (ticks) | Expert delivered | SHA-256 prefix |
| --- | --- | --- | --- | --- | --- |
| K-dev | 384 | 192/192 | 65/138/445 | 384 | f3f640945874 |
| K-tight | 384 | 192/192 | 54/54/54 | 384 | c15bdc8886ea |
| S4 | 256 | 128/128 | 54/59/445 | 256 | c05dc9c49f4e |
| train-s1 | 256 | 128/128 | 54/54/54 | 256 | deeb3892d010 |
| train-s2 | 256 | 128/128 | 54/54/54 | 256 | c242166dd7b5 |
| train-s3 | 256 | 128/128 | 54/54/54 | 256 | 513e637409ac |

S4 contains 128 tight and 128 development-slack layouts, each split evenly by gate. K-dev repeats the 32 development slack observations twelve times. K-tight holds slack at 54 ticks. Each K roster has 192 open and 192 closed gates. The rosters have different geometries. Within-roster paired contrasts compare controllers on identical cases.

## Three-seed results

The single-move control averaged 317 K-dev deliveries per seed. The existing B-1 legal controller delivered 316 on the same 384 cases. The difference was +0.3 percentage points, descriptive paired p = 0.9205.

All primary and secondary comparisons retain all three training seeds. Correct scripted scout and explorer outputs isolate carrier performance on S4 and both K rosters. Raw, mask and guard share a checkpoint. B-1 and D-1 are historical trained adapters. The study has no frozen-model condition.

| Raw checkpoint | S4 /256 | K-dev /384 | K-tight /384 | S4 progress |
| --- | --- | --- | --- | --- |
| C-1-s1 | 183 | 328 | 262 | 82.3% |
| C-1-s2 | 184 | 311 | 262 | 81.8% |
| C-1-s3 | 187 | 312 | 270 | 81.2% |
| P-1-s1 | 142 | 281 | 214 | 69.7% |
| P-1-s2 | 161 | 291 | 216 | 77.4% |
| P-1-s3 | 146 | 286 | 221 | 72.3% |

The primary test signs each geometry's summed three-seed delivery difference independently (100,000 draws, NumPy PCG64 seed 81122026, inclusive two-sided tails, plus-one correction). The selection criterion requires a positive rate difference and p < 0.05. Descriptive 95% intervals resample complete case triples together 20,000 times and condition on these three trained seeds. The fixed baseline is repeated for each matched seed only when computing the effect size.

| Roster | Candidate vs reference | Candidate /1,152 | Reference /1,152 | Difference (pp) | 95% interval (pp) | Paired sign-flip p |
| --- | --- | --- | --- | --- | --- | --- |
| K-dev | C vs B-1-mask | 951 | 948 | +0.3 | -3.1 to +3.6 | 0.9205 |
| K-dev | C-guard vs B-1-mask | 995 | 948 | +4.1 | +0.3 to +7.8 | 0.03783 |
| K-dev | C-mask vs B-1-mask | 952 | 948 | +0.3 | -3.0 to +3.7 | 0.8816 |
| K-dev | P vs B-1-mask | 858 | 948 | -7.8 | -11.8 to -3.8 | 0.0002 |
| K-dev | P-guard vs B-1-mask | 963 | 948 | +1.3 | -2.6 to +5.2 | 0.5418 |
| K-dev | P-mask vs B-1-mask | 903 | 948 | -3.9 | -7.9 to +0.1 | 0.06376 |
| K-dev | P-guard vs C-guard | 963 | 995 | -2.8 | -5.5 to -0.2 | 0.05035 |
| K-dev | C-guard vs C-mask | 995 | 952 | +3.7 | +1.6 to +6.0 | 0.00102 |
| K-dev | P-mask vs C-mask | 903 | 952 | -4.3 | -7.6 to -1.0 | 0.01437 |
| K-dev | P vs C | 858 | 951 | -8.1 | -11.4 to -4.9 | 2e-05 |
| K-dev | P-guard vs P-mask | 963 | 903 | +5.2 | +2.6 to +7.9 | 0.00023 |
| K-tight | C vs B-1-mask | 794 | 735 | +5.1 | +0.4 to +9.8 | 0.03711 |
| K-tight | C-guard vs B-1-mask | 832 | 735 | +8.4 | +3.8 to +13.0 | 0.00033 |
| K-tight | C-mask vs B-1-mask | 794 | 735 | +5.1 | +0.4 to +9.8 | 0.03711 |
| K-tight | P vs B-1-mask | 651 | 735 | -7.3 | -12.4 to -2.3 | 0.00622 |
| K-tight | P-guard vs B-1-mask | 725 | 735 | -0.9 | -5.9 to +4.1 | 0.7617 |
| K-tight | P-mask vs B-1-mask | 680 | 735 | -4.8 | -9.9 to +0.3 | 0.07157 |
| K-tight | P-guard vs C-guard | 725 | 832 | -9.3 | -13.4 to -5.3 | 1e-05 |
| K-tight | C-guard vs C-mask | 832 | 794 | +3.3 | +2.0 to +4.8 | 1e-05 |
| K-tight | P-mask vs C-mask | 680 | 794 | -9.9 | -13.9 to -5.9 | 1e-05 |
| K-tight | P vs C | 651 | 794 | -12.4 | -16.4 to -8.5 | 1e-05 |
| K-tight | P-guard vs P-mask | 725 | 680 | +3.9 | +2.3 to +5.6 | 1e-05 |

## Deliveries and failure types

A downloadable scorecard gives progress, known blocks, repeated refusals, revisits, successful and capped elapsed ticks, controller fallbacks and outcome counts for all 73 scored panels. [Per-condition scorecard](../swarm_telepathy/results/carrier-navigation-v4/scorecard.csv)

First deviation is the one-based index of the first carrier decision outside the accepted shortest-move set. Oscillation counts consecutive attempted positions that move to a different cell and immediately return. A failed mission with at least three oscillations is a loop. A failed mission with zero oscillations and at most two decisions beyond the expert route is a single detour. The remaining failures are other. This numerical definition also counts some early invalid terminations as single detours. The invalid column reports those terminations separately. The archive contains first-deviation histograms for every condition. Open and closed columns count deliveries.

### S4

| Checkpoint/controller | Delivered | Wilson 95% | Shortest deliveries | Open | Closed | Loop | Single | Other | Invalid | Guard fallbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-1-mask | 183 | 65.7%–76.7% | 157 | 101 | 82 | 24 | 14 | 35 | 0 | 0 |
| B-1-guard | 188 | 67.7%–78.5% | 162 | 99 | 89 | 5 | 14 | 49 | 0 | 169 |
| D-1 | 186 | 66.9%–77.8% | 168 | 96 | 90 | 37 | 4 | 29 | 0 | 0 |
| D-1-mask | 186 | 66.9%–77.8% | 168 | 96 | 90 | 37 | 4 | 29 | 0 | 0 |
| D-1-guard | 200 | 72.7%–82.8% | 174 | 106 | 94 | 15 | 5 | 36 | 0 | 276 |
| C-1-s1 | 183 | 65.7%–76.7% | 163 | 95 | 88 | 32 | 8 | 33 | 0 | 0 |
| C-1-s1-mask | 183 | 65.7%–76.7% | 163 | 95 | 88 | 32 | 8 | 33 | 0 | 0 |
| C-1-s1-guard | 192 | 69.4%–79.9% | 169 | 100 | 92 | 14 | 9 | 41 | 0 | 266 |
| C-1-s2 | 184 | 66.1%–77.0% | 162 | 99 | 85 | 39 | 5 | 28 | 0 | 0 |
| C-1-s2-mask | 183 | 65.7%–76.7% | 162 | 99 | 84 | 40 | 5 | 28 | 0 | 0 |
| C-1-s2-guard | 199 | 72.2%–82.4% | 169 | 103 | 96 | 15 | 7 | 35 | 0 | 254 |
| C-1-s3 | 187 | 67.3%–78.1% | 170 | 101 | 86 | 30 | 6 | 33 | 0 | 0 |
| C-1-s3-mask | 187 | 67.3%–78.1% | 170 | 101 | 86 | 30 | 6 | 33 | 0 | 0 |
| C-1-s3-guard | 198 | 71.8%–82.0% | 176 | 107 | 91 | 11 | 7 | 40 | 0 | 240 |
| P-1-s1 | 142 | 49.3%–61.4% | 117 | 78 | 64 | 21 | 9 | 84 | 0 | 0 |
| P-1-s1-mask | 156 | 54.8%–66.7% | 132 | 87 | 69 | 52 | 14 | 34 | 0 | 0 |
| P-1-s1-guard | 180 | 64.4%–75.6% | 148 | 99 | 81 | 9 | 14 | 53 | 0 | 267 |
| P-1-s2 | 161 | 56.8%–68.6% | 132 | 85 | 76 | 16 | 11 | 68 | 0 | 0 |
| P-1-s2-mask | 167 | 59.2%–70.8% | 139 | 87 | 80 | 34 | 16 | 39 | 0 | 0 |
| P-1-s2-guard | 179 | 64.0%–75.2% | 146 | 94 | 85 | 7 | 18 | 52 | 0 | 240 |
| P-1-s3 | 146 | 50.9%–62.9% | 125 | 74 | 72 | 23 | 12 | 75 | 0 | 0 |
| P-1-s3-mask | 155 | 54.4%–66.3% | 134 | 78 | 77 | 46 | 16 | 39 | 0 | 0 |
| P-1-s3-guard | 179 | 64.0%–75.2% | 150 | 94 | 85 | 9 | 16 | 52 | 0 | 255 |

### K-dev

| Checkpoint/controller | Delivered | Wilson 95% | Shortest deliveries | Open | Closed | Loop | Single | Other | Invalid | Guard fallbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-1-mask | 316 | 78.2%–85.8% | 254 | 169 | 147 | 35 | 0 | 33 | 0 | 0 |
| B-1-guard | 323 | 80.1%–87.4% | 258 | 168 | 155 | 9 | 0 | 52 | 0 | 361 |
| D-1 | 310 | 76.5%–84.4% | 272 | 171 | 139 | 46 | 0 | 28 | 0 | 0 |
| D-1-mask | 310 | 76.5%–84.4% | 272 | 171 | 139 | 47 | 0 | 27 | 0 | 0 |
| D-1-guard | 328 | 81.5%–88.6% | 279 | 178 | 150 | 26 | 0 | 30 | 0 | 407 |
| C-1-s1 | 328 | 81.5%–88.6% | 281 | 176 | 152 | 37 | 0 | 19 | 0 | 0 |
| C-1-s1-mask | 328 | 81.5%–88.6% | 281 | 176 | 152 | 37 | 0 | 19 | 0 | 0 |
| C-1-s1-guard | 332 | 82.7%–89.5% | 286 | 174 | 158 | 20 | 0 | 32 | 0 | 348 |
| C-1-s2 | 311 | 76.8%–84.6% | 261 | 175 | 136 | 47 | 0 | 26 | 0 | 0 |
| C-1-s2-mask | 311 | 76.8%–84.6% | 261 | 175 | 136 | 47 | 0 | 26 | 0 | 0 |
| C-1-s2-guard | 329 | 81.8%–88.8% | 273 | 176 | 153 | 19 | 0 | 36 | 0 | 361 |
| C-1-s3 | 312 | 77.0%–84.8% | 267 | 172 | 140 | 46 | 0 | 26 | 0 | 0 |
| C-1-s3-mask | 313 | 77.3%–85.1% | 267 | 172 | 141 | 47 | 0 | 24 | 0 | 0 |
| C-1-s3-guard | 334 | 83.2%–90.0% | 283 | 178 | 156 | 14 | 0 | 36 | 0 | 313 |
| P-1-s1 | 281 | 68.5%–77.4% | 218 | 154 | 127 | 28 | 0 | 75 | 0 | 0 |
| P-1-s1-mask | 296 | 72.6%–81.0% | 234 | 164 | 132 | 60 | 0 | 28 | 0 | 0 |
| P-1-s1-guard | 319 | 79.0%–86.5% | 246 | 176 | 143 | 28 | 0 | 37 | 0 | 451 |
| P-1-s2 | 291 | 71.3%–79.8% | 224 | 161 | 130 | 27 | 0 | 66 | 0 | 0 |
| P-1-s2-mask | 301 | 74.0%–82.2% | 230 | 168 | 133 | 38 | 0 | 45 | 0 | 0 |
| P-1-s2-guard | 316 | 78.2%–85.8% | 237 | 174 | 142 | 13 | 0 | 55 | 0 | 381 |
| P-1-s3 | 286 | 69.9%–78.6% | 227 | 158 | 128 | 33 | 0 | 65 | 0 | 0 |
| P-1-s3-mask | 306 | 75.4%–83.4% | 243 | 167 | 139 | 48 | 0 | 30 | 0 | 0 |
| P-1-s3-guard | 328 | 81.5%–88.6% | 254 | 177 | 151 | 19 | 0 | 37 | 0 | 371 |

### K-tight

| Checkpoint/controller | Delivered | Wilson 95% | Shortest deliveries | Open | Closed | Loop | Single | Other | Invalid | Guard fallbacks |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| B-1-mask | 245 | 58.9%–68.5% | 245 | 138 | 107 | 27 | 33 | 79 | 0 | 0 |
| B-1-guard | 247 | 59.4%–69.0% | 247 | 139 | 108 | 9 | 39 | 89 | 0 | 263 |
| D-1 | 267 | 64.8%–73.9% | 267 | 152 | 115 | 45 | 19 | 53 | 0 | 0 |
| D-1-mask | 267 | 64.8%–73.9% | 267 | 152 | 115 | 45 | 19 | 53 | 0 | 0 |
| D-1-guard | 278 | 67.7%–76.6% | 278 | 159 | 119 | 19 | 22 | 65 | 0 | 282 |
| C-1-s1 | 262 | 63.4%–72.7% | 262 | 148 | 114 | 46 | 16 | 60 | 0 | 0 |
| C-1-s1-mask | 262 | 63.4%–72.7% | 262 | 148 | 114 | 46 | 16 | 60 | 0 | 0 |
| C-1-s1-guard | 272 | 66.1%–75.2% | 272 | 151 | 121 | 14 | 21 | 77 | 0 | 265 |
| C-1-s2 | 262 | 63.4%–72.7% | 262 | 152 | 110 | 36 | 21 | 65 | 0 | 0 |
| C-1-s2-mask | 262 | 63.4%–72.7% | 262 | 152 | 110 | 36 | 21 | 65 | 0 | 0 |
| C-1-s2-guard | 275 | 66.9%–75.9% | 275 | 155 | 120 | 17 | 31 | 61 | 0 | 241 |
| C-1-s3 | 270 | 65.6%–74.7% | 270 | 150 | 120 | 40 | 16 | 58 | 0 | 0 |
| C-1-s3-mask | 270 | 65.6%–74.7% | 270 | 150 | 120 | 41 | 16 | 57 | 0 | 0 |
| C-1-s3-guard | 285 | 69.6%–78.3% | 285 | 158 | 127 | 14 | 19 | 66 | 0 | 263 |
| P-1-s1 | 214 | 50.7%–60.6% | 208 | 128 | 86 | 19 | 18 | 133 | 0 | 0 |
| P-1-s1-mask | 226 | 53.9%–63.7% | 226 | 135 | 91 | 58 | 22 | 78 | 0 | 0 |
| P-1-s1-guard | 245 | 58.9%–68.5% | 245 | 148 | 97 | 20 | 27 | 92 | 0 | 337 |
| P-1-s2 | 216 | 51.3%–61.1% | 214 | 136 | 80 | 10 | 26 | 132 | 0 | 0 |
| P-1-s2-mask | 227 | 54.1%–63.9% | 227 | 141 | 86 | 30 | 28 | 99 | 0 | 0 |
| P-1-s2-guard | 238 | 57.0%–66.7% | 238 | 149 | 89 | 11 | 32 | 103 | 0 | 286 |
| P-1-s3 | 221 | 52.6%–62.4% | 219 | 135 | 86 | 14 | 26 | 123 | 0 | 0 |
| P-1-s3-mask | 227 | 54.1%–63.9% | 227 | 138 | 89 | 50 | 30 | 77 | 0 | 0 |
| P-1-s3-guard | 242 | 58.1%–67.7% | 242 | 147 | 95 | 12 | 34 | 96 | 0 | 295 |

### When the first deviation occurred

For K-dev failures, the following counts locate the first decision outside the set of shortest moves. A failure can still have no off-shortest decision if timing or radio prevents completion. The full histogram for every condition is in the archive.

| Raw checkpoint | Gate | Step 1 | Steps 2–3 | Step 4 onward | None |
| --- | --- | --- | --- | --- | --- |
| D-1 | closed | 27 | 13 | 13 | 0 |
| D-1 | open | 0 | 13 | 8 | 0 |
| C-1-s1 | closed | 17 | 15 | 8 | 0 |
| C-1-s1 | open | 0 | 10 | 6 | 0 |
| C-1-s2 | closed | 21 | 17 | 18 | 0 |
| C-1-s2 | open | 0 | 7 | 10 | 0 |
| C-1-s3 | closed | 23 | 18 | 11 | 0 |
| C-1-s3 | open | 0 | 13 | 7 | 0 |
| P-1-s1 | closed | 31 | 21 | 13 | 0 |
| P-1-s1 | open | 1 | 27 | 10 | 0 |
| P-1-s2 | closed | 30 | 19 | 13 | 0 |
| P-1-s2 | open | 0 | 23 | 8 | 0 |
| P-1-s3 | closed | 28 | 22 | 14 | 0 |
| P-1-s3 | open | 1 | 25 | 8 | 0 |

## Paired effects by gate

G/L means gained and lost deliveries on the same case after the specified change. Both counts matter when a guard sends a previously successful mission into a dead end. Each type column gives how many old failures left that type and how many cases newly entered it. A switch between two failure types therefore counts even when both controllers missed delivery. The evidence includes every discordant case ID and complete transition matrices.

### S4 revisit guard vs legal mask

| Checkpoint | G/L | Closed G/L | Open G/L | Losses with a guard fallback | Exact p | Loops removed/added | Singles removed/added |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B-1 | 10/5 | 8/1 | 2/4 | 5 | 0.3018 | 21/2 | 0/0 |
| D-1 | 15/1 | 5/1 | 10/0 | 1 | 0.0005188 | 23/1 | 0/1 |
| C-1-s1 | 11/2 | 5/1 | 6/1 | 2 | 0.02246 | 19/1 | 0/1 |
| C-1-s2 | 18/2 | 13/1 | 5/1 | 2 | 0.0004025 | 28/3 | 0/2 |
| C-1-s3 | 11/0 | 5/0 | 6/0 | 0 | 0.0009766 | 19/0 | 0/1 |
| P-1-s1 | 25/1 | 13/1 | 12/0 | 1 | 8.047e-07 | 44/1 | 0/0 |
| P-1-s2 | 13/1 | 6/1 | 7/0 | 1 | 0.001831 | 27/0 | 0/2 |
| P-1-s3 | 25/1 | 9/1 | 16/0 | 1 | 8.047e-07 | 38/1 | 0/0 |

### K-dev revisit guard vs legal mask

| Checkpoint | G/L | Closed G/L | Open G/L | Losses with a guard fallback | Exact p | Loops removed/added | Singles removed/added |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B-1 | 19/12 | 13/5 | 6/7 | 10 | 0.281 | 26/0 | 0/0 |
| D-1 | 26/8 | 16/5 | 10/3 | 7 | 0.002935 | 27/6 | 0/0 |
| C-1-s1 | 14/10 | 11/5 | 3/5 | 9 | 0.5413 | 22/5 | 0/0 |
| C-1-s2 | 28/10 | 21/4 | 7/6 | 8 | 0.005098 | 31/3 | 0/0 |
| C-1-s3 | 30/9 | 19/4 | 11/5 | 8 | 0.001065 | 36/3 | 0/0 |
| P-1-s1 | 31/8 | 14/3 | 17/5 | 7 | 0.0002941 | 40/8 | 0/0 |
| P-1-s2 | 23/8 | 11/2 | 12/6 | 5 | 0.01067 | 28/3 | 0/0 |
| P-1-s3 | 29/7 | 15/3 | 14/4 | 5 | 0.0003126 | 35/6 | 0/0 |

### K-tight revisit guard vs legal mask

| Checkpoint | G/L | Closed G/L | Open G/L | Losses with a guard fallback | Exact p | Loops removed/added | Singles removed/added |
| --- | --- | --- | --- | --- | --- | --- | --- |
| B-1 | 2/0 | 1/0 | 1/0 | 0 | 0.5 | 22/4 | 0/6 |
| D-1 | 11/0 | 4/0 | 7/0 | 0 | 0.0009766 | 27/1 | 0/3 |
| C-1-s1 | 10/0 | 7/0 | 3/0 | 0 | 0.001953 | 35/3 | 0/5 |
| C-1-s2 | 13/0 | 10/0 | 3/0 | 0 | 0.0002441 | 24/5 | 0/10 |
| C-1-s3 | 15/0 | 7/0 | 8/0 | 0 | 6.104e-05 | 27/0 | 0/3 |
| P-1-s1 | 19/0 | 6/0 | 13/0 | 0 | 3.815e-06 | 41/3 | 0/5 |
| P-1-s2 | 11/0 | 3/0 | 8/0 | 0 | 0.0009766 | 24/5 | 0/4 |
| P-1-s3 | 15/0 | 6/0 | 9/0 | 0 | 6.104e-05 | 40/2 | 0/4 |

Eight checkpoint-specific two-sided exact McNemar tests were evaluated on K-dev without multiplicity adjustment. 6 had p < 0.05 in either direction. They were D-1 (net +18, p = 0.002935), C-1-s2 (net +18, p = 0.005098), C-1-s3 (net +21, p = 0.001065), P-1-s1 (net +23, p = 0.0002941), P-1-s2 (net +15, p = 0.01067), P-1-s3 (net +22, p = 0.0003126). The deployment rule admits only a positive effect for fixed B-1, fixed D-1 or the S4-selected seed of the retained control arm, conditional on P missing adoption.

### Output format and legal masking

The following paired changes show how many loop and single-detour failures left or entered each category. P is compared with C at the same seed. The mask is compared with raw decoding on the same checkpoint.

#### S4

| Change | G/L | Closed G/L | Open G/L | Loops removed/added | Singles removed/added |
| --- | --- | --- | --- | --- | --- |
| C-1-s1 → P-1-s1 | 16/57 | 6/30 | 10/27 | 25/14 | 6/7 |
| C-1-s2 → P-1-s2 | 25/48 | 16/25 | 9/23 | 29/6 | 3/9 |
| C-1-s3 → P-1-s3 | 17/58 | 13/27 | 4/31 | 25/18 | 3/9 |
| D-1 → D-1-mask | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| C-1-s1 → C-1-s1-mask | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| C-1-s2 → C-1-s2-mask | 0/1 | 0/1 | 0/0 | 0/1 | 0/0 |
| C-1-s3 → C-1-s3-mask | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| P-1-s1 → P-1-s1-mask | 16/2 | 6/1 | 10/1 | 3/34 | 0/5 |
| P-1-s2 → P-1-s2-mask | 8/2 | 5/1 | 3/1 | 3/21 | 0/5 |
| P-1-s3 → P-1-s3-mask | 12/3 | 6/1 | 6/2 | 5/28 | 0/4 |

#### K-dev

| Change | G/L | Closed G/L | Open G/L | Loops removed/added | Singles removed/added |
| --- | --- | --- | --- | --- | --- |
| C-1-s1 → P-1-s1 | 14/61 | 7/32 | 7/29 | 26/17 | 0/0 |
| C-1-s2 → P-1-s2 | 28/48 | 23/29 | 5/19 | 35/15 | 0/0 |
| C-1-s3 → P-1-s3 | 18/44 | 14/26 | 4/18 | 30/17 | 0/0 |
| D-1 → D-1-mask | 0/0 | 0/0 | 0/0 | 0/1 | 0/0 |
| C-1-s1 → C-1-s1-mask | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| C-1-s2 → C-1-s2-mask | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| C-1-s3 → C-1-s3-mask | 1/0 | 1/0 | 0/0 | 0/1 | 0/0 |
| P-1-s1 → P-1-s1-mask | 18/3 | 8/3 | 10/0 | 0/32 | 0/0 |
| P-1-s2 → P-1-s2-mask | 14/4 | 6/3 | 8/1 | 5/16 | 0/0 |
| P-1-s3 → P-1-s3-mask | 22/2 | 12/1 | 10/1 | 4/19 | 0/0 |

#### K-tight

| Change | G/L | Closed G/L | Open G/L | Loops removed/added | Singles removed/added |
| --- | --- | --- | --- | --- | --- |
| C-1-s1 → P-1-s1 | 26/74 | 14/42 | 12/32 | 40/13 | 11/13 |
| C-1-s2 → P-1-s2 | 31/77 | 20/50 | 11/27 | 31/5 | 18/23 |
| C-1-s3 → P-1-s3 | 24/73 | 14/48 | 10/25 | 34/8 | 11/21 |
| D-1 → D-1-mask | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| C-1-s1 → C-1-s1-mask | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| C-1-s2 → C-1-s2-mask | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |
| C-1-s3 → C-1-s3-mask | 0/0 | 0/0 | 0/0 | 0/1 | 0/0 |
| P-1-s1 → P-1-s1-mask | 13/1 | 5/0 | 8/1 | 5/44 | 0/4 |
| P-1-s2 → P-1-s2-mask | 12/1 | 6/0 | 6/1 | 4/24 | 0/2 |
| P-1-s3 → P-1-s3-mask | 7/1 | 3/0 | 4/1 | 4/40 | 0/4 |

### K-dev raw checkpoints vs B-1 + legal mask

| Candidate | G/L | Closed G/L | Open G/L | Exact p | Loops removed/added | Singles removed/added |
| --- | --- | --- | --- | --- | --- | --- |
| C-1-s1 | 33/21 | 20/15 | 13/6 | 0.1337 | 18/20 | 0/0 |
| C-1-s2 | 30/35 | 16/27 | 14/8 | 0.6201 | 17/29 | 0/0 |
| C-1-s3 | 31/35 | 17/24 | 14/11 | 0.7122 | 19/30 | 0/0 |
| P-1-s1 | 24/59 | 14/34 | 10/25 | 0.0001546 | 24/17 | 0/0 |
| P-1-s2 | 23/48 | 11/28 | 12/20 | 0.004065 | 22/14 | 0/0 |
| P-1-s3 | 25/55 | 13/32 | 12/23 | 0.001053 | 23/21 | 0/0 |

### K-tight raw checkpoints vs B-1 + legal mask

| Candidate | G/L | Closed G/L | Open G/L | Exact p | Loops removed/added | Singles removed/added |
| --- | --- | --- | --- | --- | --- | --- |
| C-1-s1 | 60/43 | 29/22 | 31/21 | 0.1145 | 13/32 | 28/11 |
| C-1-s2 | 60/43 | 25/22 | 35/21 | 0.1145 | 16/25 | 24/12 |
| C-1-s3 | 66/41 | 34/21 | 32/20 | 0.0199 | 17/30 | 27/10 |
| P-1-s1 | 48/79 | 24/45 | 24/34 | 0.00752 | 23/15 | 29/14 |
| P-1-s2 | 45/74 | 19/46 | 26/28 | 0.009966 | 26/9 | 27/20 |
| P-1-s3 | 45/69 | 19/40 | 26/29 | 0.03078 | 24/11 | 25/18 |

## What the generated routes contain

On raw K-dev rollouts the three P checkpoints produced 12,653 carrier replies. Of these, 12,653 parsed. MOVE agreed with the proposed first direction 12,651 times. Replaying all parsed routes found 4,347 that reached the dispatched dock, 8,039 that entered a blocked cell, and 267 that followed legal cells but ended elsewhere. Of the valid routes 4,318 had shortest length. These are counts of decisions along correlated trajectories.

The independent replay parsed the original text again, walked every direction on the post-gate map and checked the endpoint against the dispatched dock. Validity uses all generated replies as the denominator. The signed length excess compares a parsed route's length with the BFS shortest path from that turn's cell. Invalid routes can be shorter than the true path. The valid-only mean and count with exactly optimal length exclude those routes. MOVE agreement uses parsed replies. Raw and executed agreement can differ after a controller overrides MOVE.

### S4 route quality

| P controller | Replies | Invalid | Truncated | Valid | Valid + shortest | Mean excess parsed | Mean excess valid | Raw agreement | Executed agreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P-1-s1 | 2990 | 0 (0.0%) | 0 | 898 (30.0%) | 889 | -2.17 | 0.02 | 100.0% | 100.0% |
| P-1-s1-mask | 2885 | 0 (0.0%) | 0 | 897 (31.1%) | 891 | -2.49 | 0.01 | 100.0% | 82.3% |
| P-1-s1-guard | 2702 | 0 (0.0%) | 0 | 1023 (37.9%) | 1017 | -1.64 | 0.01 | 100.0% | 88.0% |
| P-1-s2 | 2844 | 0 (0.0%) | 0 | 965 (33.9%) | 958 | -1.62 | 0.01 | 100.0% | 100.0% |
| P-1-s2-mask | 2783 | 0 (0.0%) | 0 | 968 (34.8%) | 963 | -1.80 | 0.01 | 100.0% | 90.5% |
| P-1-s2-guard | 2698 | 0 (0.0%) | 0 | 1023 (37.9%) | 1018 | -1.33 | 0.01 | 100.0% | 91.2% |
| P-1-s3 | 2936 | 0 (0.0%) | 0 | 899 (30.6%) | 889 | -1.83 | 0.02 | 100.0% | 100.0% |
| P-1-s3-mask | 2865 | 0 (0.0%) | 0 | 921 (32.1%) | 915 | -2.00 | 0.01 | 100.0% | 86.9% |
| P-1-s3-guard | 2699 | 0 (0.0%) | 0 | 1008 (37.3%) | 1002 | -1.52 | 0.01 | 100.0% | 89.7% |

### K-dev route quality

| P controller | Replies | Invalid | Truncated | Valid | Valid + shortest | Mean excess parsed | Mean excess valid | Raw agreement | Executed agreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P-1-s1 | 4241 | 0 (0.0%) | 0 | 1437 (33.9%) | 1430 | -2.05 | 0.01 | 100.0% | 100.0% |
| P-1-s1-mask | 4115 | 0 (0.0%) | 0 | 1446 (35.1%) | 1441 | -2.12 | 0.01 | 100.0% | 86.0% |
| P-1-s1-guard | 3904 | 0 (0.0%) | 0 | 1572 (40.3%) | 1567 | -1.61 | 0.01 | 100.0% | 88.7% |
| P-1-s2 | 4191 | 0 (0.0%) | 0 | 1472 (35.1%) | 1460 | -1.61 | 0.02 | 100.0% | 100.0% |
| P-1-s2-mask | 4089 | 0 (0.0%) | 0 | 1509 (36.9%) | 1498 | -1.64 | 0.01 | 100.0% | 93.2% |
| P-1-s2-guard | 3938 | 0 (0.0%) | 0 | 1580 (40.1%) | 1569 | -1.24 | 0.01 | 100.0% | 93.3% |
| P-1-s3 | 4221 | 0 (0.0%) | 0 | 1438 (34.1%) | 1428 | -1.66 | 0.01 | 100.0% | 100.0% |
| P-1-s3-mask | 4053 | 0 (0.0%) | 0 | 1489 (36.7%) | 1482 | -1.75 | 0.01 | 100.0% | 90.8% |
| P-1-s3-guard | 3852 | 0 (0.0%) | 0 | 1589 (41.3%) | 1583 | -1.35 | 0.01 | 100.0% | 92.1% |

### K-tight route quality

| P controller | Replies | Invalid | Truncated | Valid | Valid + shortest | Mean excess parsed | Mean excess valid | Raw agreement | Executed agreement |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| P-1-s1 | 4021 | 0 (0.0%) | 0 | 1372 (34.1%) | 1368 | -1.89 | 0.01 | 100.0% | 100.0% |
| P-1-s1-mask | 3907 | 0 (0.0%) | 0 | 1381 (35.3%) | 1378 | -2.03 | 0.00 | 100.0% | 88.0% |
| P-1-s1-guard | 3777 | 0 (0.0%) | 0 | 1534 (40.6%) | 1530 | -1.61 | 0.01 | 100.0% | 90.7% |
| P-1-s2 | 3963 | 0 (0.0%) | 0 | 1465 (37.0%) | 1456 | -1.47 | 0.01 | 100.0% | 100.0% |
| P-1-s2-mask | 3885 | 0 (0.0%) | 0 | 1480 (38.1%) | 1471 | -1.47 | 0.01 | 100.0% | 94.3% |
| P-1-s2-guard | 3791 | 0 (0.0%) | 0 | 1566 (41.3%) | 1557 | -1.25 | 0.01 | 100.0% | 93.6% |
| P-1-s3 | 3947 | 0 (0.0%) | 0 | 1424 (36.1%) | 1413 | -1.67 | 0.02 | 99.9% | 99.9% |
| P-1-s3-mask | 3895 | 0 (0.0%) | 0 | 1436 (36.9%) | 1426 | -1.77 | 0.02 | 100.0% | 91.4% |
| P-1-s3-guard | 3779 | 0 (0.0%) | 0 | 1559 (41.3%) | 1551 | -1.41 | 0.01 | 100.0% | 92.6% |

## Five matched K-dev loop traces

The examples use the first five distinct lexicographic K-dev case IDs for which a raw C seed looped. Each case takes the lowest eligible seed and its matching raw P checkpoint. The full replies, coordinates, dispatches and timestamps are in the evidence. Directions below are executed in order. An asterisk marks the first off-shortest decision.

| Case ID suffix | Gate | Arm/seed | Terminal / type | A→B→A | Executed carrier decisions |
| --- | --- | --- | --- | --- | --- |
| 4804181981395342121 | closed | C-s3 | deadline / loop | 3 | `*W S N S N W W N N E E E E E E S S` |
| 4804181981395342121 | closed | P-s3 | delivered / success | 1 | `*W S N N N E E E E S S S S` |
| 4892653624467883308 | closed | C-s1 | deadline / loop | 12 | `S *W N S W W E W E W E W E W E W E W` |
| 4892653624467883308 | closed | P-s1 | deadline / other | 0 | `S *W W W N E E N E S W W W N E E N E` |
| 5001370585758775228 | closed | C-s3 | deadline / loop | 12 | `S S *N S W W E W E W E W E W E W E` |
| 5001370585758775228 | closed | P-s3 | delivered / success | 0 | `S S E E N N N N W` |
| 5008676285247203249 | closed | C-s1 | deadline / loop | 17 | `W W *S S E S N S N S N S N S N S N S N S N S N S` |
| 5008676285247203249 | closed | P-s1 | deadline / loop | 5 | `W N *S E S W N S E E W N S E S W N S E S W N S E` |
| 5311692177739506698 | closed | C-s2 | deadline / loop | 3 | `W *W S N W N N E E S S W S N W N N E E S S W S N W N N` |
| 5311692177739506698 | closed | P-s2 | delivered / success | 1 | `W *W W N N E E S S E W N N N E E S S E E S S` |

| Case ID suffix | Start to dock (row, column) | Most frequent C reversal edge (count) | First different MOVE at turn | P reply at that turn, or prefix start |
| --- | --- | --- | --- | --- |
| 4804181981395342121 | (3, 4) to (5, 7) | (3, 3) ↔ (4, 3) (3) | 4 | turn 4, `ROUTE: N E E E S S S / MOVE: N` |
| 4892653624467883308 | (4, 4) to (1, 2) | (5, 1) ↔ (5, 2) (11) | 3 | turn 3, `ROUTE: W N N N N E / MOVE: W` |
| 5001370585758775228 | (4, 3) to (2, 4) | (6, 1) ↔ (6, 2) (10) | 3 | turn 3, `ROUTE: E E N N N N W / MOVE: E` |
| 5008676285247203249 | (4, 4) to (6, 7) | (6, 3) ↔ (7, 3) (17) | 2 | turn 2, `ROUTE: N E E E S S S E / MOVE: N` |
| 5311692177739506698 | (4, 4) to (5, 7) | (4, 2) ↔ (5, 2) (3) | 3 | turn 3, `ROUTE: W S S E E E E E N N E / MOVE: W` |

## Final development evaluation

The decision used K-dev to adopt the arm and S4 to choose C-1-s3 by raw deliveries, progress rate and seed number. The four final rows use that one adapter. Full team puts the scout and explorer under the learned policy as well.

| Controller | Radio | Delivered /32 | Wilson 95% | Loop | Single | Other | Progress | Known blocks | Revisits | Repeat refusals |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| C-1-s3 | correct | 26 | 64.7%–91.1% | 3 | 0 | 3 | 83.9% | 0 | 44 | 0 |
| C-1-s3 | full | 26 | 64.7%–91.1% | 3 | 0 | 3 | 83.9% | 0 | 44 | 0 |
| C-1-s3-mask | correct | 26 | 64.7%–91.1% | 3 | 0 | 3 | 83.9% | 0 | 44 | 0 |
| C-1-s3-mask | full | 26 | 64.7%–91.1% | 3 | 0 | 3 | 83.9% | 0 | 44 | 0 |

## Corrected v3 evidence

On C-dev, D-3 delivered 97/128 and B-1 + mask delivered 96/128. In the D-3 orientation the paired counts were 14 gained and 13 lost (p = 1). On C-tight D-3 gained 29 and lost 10 against B-1 + mask (92 vs 73, p = 0.00338). D-1 delivered 104 vs D-3's 97 on C-dev (14 gained, 7 lost, p = 0.189) and 94 vs 92 on C-tight. D-1s2 gained five and lost 14 against D-1 on selection, then gained 12 and lost nine on C-tight. These observed changes give the scale of seed variation across those rosters.

| Historical roster | Reference to candidate | Reference | Candidate | Gained | Lost | Paired exact p |
| --- | --- | --- | --- | --- | --- | --- |
| C-dev | B-1-mask to D-3 | 96 | 97 | 14 | 13 | 1 |
| C-dev | D-1 to E-1 | 104 | 100 | 11 | 15 | 0.5572 |
| C-dev | D-3 to D-1 | 97 | 104 | 14 | 7 | 0.1892 |
| C-tight | B-1-mask to D-3 | 73 | 92 | 29 | 10 | 0.003378 |
| C-tight | D-1 to D-1s2 | 94 | 97 | 12 | 9 | 0.6636 |
| C-tight | D-1s2 to E-1 | 97 | 89 | 7 | 15 | 0.1338 |
| C-tight | D-3 to D-1 | 92 | 94 | 9 | 7 | 0.8036 |
| selection | D-1 to D-1s2 | 87 | 78 | 5 | 14 | 0.06357 |

D-3's 31 C-dev failures spanned 13 open and 18 closed gates. Seventeen were loops and 14 were other. Among those failures the first off-shortest decision ranged from step 1 to 8. None of the seven C-dev or ten C-tight failures that began with a wrong closed-gate move chose a shortest first move on the open map. The registered two-sided tests did not establish a delivery gain for the earlier explicit-map arm.

Every v3 score file was replayed against its registered case geometry. The First off column gives the number of episodes with a first deviation at any decision and the observed one-based range. The full histograms and per-case labels are in the archived replay.

| Historical roster / controller / radio | Delivered / cases | First off (step range) | Total oscillations | Loops | Single | Other |
| --- | --- | --- | --- | --- | --- | --- |
| C-dev / B-1-mask / correct | 96/128 | 53 (1–10) | 115 | 16 | 0 | 16 |
| C-dev / B-1 / correct | 75/128 | 102 (1–7) | 55 | 5 | 0 | 48 |
| C-dev / D-1 / correct | 104/128 | 37 (1–6) | 199 | 18 | 0 | 6 |
| C-dev / D-3-mask / correct | 97/128 | 47 (1–8) | 130 | 17 | 0 | 14 |
| C-dev / D-3 / correct | 97/128 | 47 (1–8) | 130 | 17 | 0 | 14 |
| C-dev / E-1-mask / correct | 100/128 | 45 (1–6) | 188 | 19 | 0 | 9 |
| C-dev / E-1 / correct | 100/128 | 45 (1–6) | 186 | 19 | 0 | 9 |
| C-dev / epoch2 / correct | 52/128 | 110 (1–6) | 0 | 0 | 0 | 76 |
| C-tight / B-1-mask / correct | 73/128 | 55 (1–7) | 106 | 12 | 9 | 34 |
| C-tight / B-1 / correct | 43/128 | 101 (1–8) | 52 | 7 | 7 | 71 |
| C-tight / D-1 / correct | 94/128 | 34 (1–6) | 107 | 13 | 2 | 19 |
| C-tight / D-1s2 / correct | 97/128 | 31 (1–5) | 121 | 15 | 3 | 13 |
| C-tight / D-3-mask / correct | 92/128 | 36 (1–6) | 75 | 9 | 5 | 22 |
| C-tight / D-3 / correct | 92/128 | 36 (1–6) | 73 | 9 | 5 | 22 |
| C-tight / E-1-mask / correct | 89/128 | 39 (1–9) | 130 | 15 | 5 | 19 |
| C-tight / E-1 / correct | 89/128 | 39 (1–9) | 122 | 15 | 5 | 19 |
| C-tight / epoch2 / correct | 27/128 | 111 (1–6) | 0 | 0 | 3 | 98 |
| dev / E-1-mask / correct | 28/32 | 8 (1–8) | 14 | 2 | 0 | 2 |
| dev / E-1-mask / full | 28/32 | 8 (1–8) | 14 | 2 | 0 | 2 |
| dev / E-1 / correct | 28/32 | 8 (1–8) | 14 | 2 | 0 | 2 |
| dev / E-1 / full | 28/32 | 8 (1–8) | 14 | 2 | 0 | 2 |
| selection / D-1g / correct | 84/128 | 44 (1–6) | 196 | 23 | 7 | 14 |
| selection / D-1s2 / correct | 78/128 | 50 (1–7) | 173 | 21 | 9 | 20 |
| selection / E-1 / correct | 81/128 | 47 (1–9) | 156 | 18 | 8 | 21 |
| selection / E0 / correct | 29/128 | 101 (1–8) | 657 | 72 | 2 | 25 |

## Compute, provenance and receipts

The H200 stage receipts sum to **9.8301 H200-hours** across 31 recorded attempts. These are elapsed times on allocated single GPUs. Dataset generation, historical replay, evidence transport and analysis ran separately. Every successful stage checks the previously committed protocol (2ac39da9de481f93ff7a8c98060cbc47140248bcb237960e6dddb03eeda0a1a9) and hashes its exported files. The archive includes raw scores, all six collection and training traces, optimizer step counts and checkpoint hashes, input hashes, test results and independent audits. The six weights and optimizer states remain in the private persistent volume. [Registered protocol](../swarm_telepathy/results/carrier-navigation-v4/protocol-v4.json) · [Stage receipts](../swarm_telepathy/results/carrier-navigation-v4/receipts.json)

| Checkpoint | Persistent volume path | Adapter SHA-256 |
| --- | --- | --- |
| C-1-s1 | `swarm-telepathy-runs:/private-carrier-nav-v4/C-s1/round-1/checkpoint` | `108066daa5ee9f7c5d143e8809ef8906d884a50d1ea5baa3798cb7d02cd2645a` |
| C-1-s2 | `swarm-telepathy-runs:/private-carrier-nav-v4/C-s2/round-1/checkpoint` | `1fceaaeb8eb142b5ecab8ac29fa3378a60180e1584b0c53f0ddf4980cb82721b` |
| C-1-s3 | `swarm-telepathy-runs:/private-carrier-nav-v4/C-s3/round-1/checkpoint` | `b1135bf7a43295011576848b482f0c855f3a40060010b6d7736bd699188aa86b` |
| P-1-s1 | `swarm-telepathy-runs:/private-carrier-nav-v4/P-s1/round-1/checkpoint` | `17b2945d7a393b412ab912380470a63da5df6c54528b117d99da0d4aa81feea2` |
| P-1-s2 | `swarm-telepathy-runs:/private-carrier-nav-v4/P-s2/round-1/checkpoint` | `8b367c06ae82a50b1a7b98d7ea963a7354c28e27b46e37ef5aaeb663530319c2` |
| P-1-s3 | `swarm-telepathy-runs:/private-carrier-nav-v4/P-s3/round-1/checkpoint` | `16e6e25b45419a34562ad383ee8e01764e377810205813c2c3a639be64f526cb` |

| Stage | Attempt | Exit | H200 seconds | Receipt SHA-256 prefix |
| --- | --- | --- | --- | --- |
| base-K-dev-B-1 | 1 | 0 | 430.1 | b6381c125ae67798 |
| base-K-dev-D-1 | 1 | 0 | 627.2 | d661a76c171bb669 |
| base-K-tight-B-1 | 1 | 0 | 413.6 | 8471b3feda5cb7b2 |
| base-K-tight-D-1 | 1 | 0 | 646.5 | 8a4250c92661f556 |
| base-S4-B-1 | 1 | 0 | 324.2 | d3dd6fcc0862e4fd |
| base-S4-D-1 | 1 | 0 | 483.1 | 440d3178c654bd52 |
| final-dev | 1 | 0 | 297.3 | bc901de2b3eb034e |
| score-K-dev-C-1-s1 | 1 | 0 | 628.4 | 7932aa230bb22ddd |
| score-K-dev-C-1-s2 | 1 | 0 | 643.5 | 2038ccfd79998122 |
| score-K-dev-C-1-s3 | 1 | 0 | 567.8 | ce56d94e683f34b5 |
| score-K-dev-P-1-s1 | 2 | 0 | 2669.1 | 56f09900192ed047 |
| score-K-dev-P-1-s2 | 1 | 0 | 2859.5 | ae2271b2ab426391 |
| score-K-dev-P-1-s3 | 1 | 0 | 2787.3 | 5f1717c65e10d2ea |
| score-K-tight-C-1-s1 | 1 | 0 | 584.3 | 16f5768b8415985f |
| score-K-tight-C-1-s2 | 1 | 0 | 606.2 | c006a0f6c476e034 |
| score-K-tight-C-1-s3 | 1 | 0 | 602.1 | 33accb927032afa4 |
| score-K-tight-P-1-s1 | 2 | 0 | 2881.6 | 5e75e93a6b107de7 |
| score-K-tight-P-1-s2 | 1 | 0 | 2529.5 | 81a76d9ae7be6aeb |
| score-K-tight-P-1-s3 | 3 | 0 | 2795.6 | 33f945fc9824d926 |
| score-S4-C-1-s1 | 1 | 0 | 420.9 | 704cdfe294e53e38 |
| score-S4-C-1-s2 | 1 | 0 | 478.0 | e3f535f563f662f3 |
| score-S4-C-1-s3 | 1 | 0 | 390.0 | f73c4664472c3f14 |
| score-S4-P-1-s1 | 1 | 0 | 2385.2 | 86963faad86b882f |
| score-S4-P-1-s2 | 2 | 0 | 1702.8 | aa39e072a4a39672 |
| score-S4-P-1-s3 | 1 | 0 | 1918.9 | 501432133b33c9fb |
| train-C-1-s1 | 1 | 0 | 668.7 | 86f1179ba36db93c |
| train-C-1-s2 | 1 | 0 | 688.4 | b572c1f266c75cfa |
| train-C-1-s3 | 1 | 0 | 687.8 | 1a2f80c8e090565b |
| train-P-1-s1 | 1 | 0 | 863.8 | 0f4922850f56ccba |
| train-P-1-s2 | 1 | 0 | 868.5 | 398204782623e7e4 |
| train-P-1-s3 | 1 | 0 | 938.6 | 7864cbf6224049f6 |

### Scope and deviations

The first two S4 baseline jobs recorded the protocol and member list in their stage indexes. Their scoring summaries record width and deadline buffer, and their separately exported remote capture indexes supply per-file hashes. Subsequent stage indexes directly include the attempt, stage configuration hash, source revision and exported file hashes. The archive retains both wrapper versions by content hash.

The provider rate-limited some job creations and some detached log streams lost read access. The runner checked remote stage and checkpoint receipts before retrying or exporting. Receipt times cover allocated H200 stages. A rejected creation without GPU allocation contributes no H200 time.

The task evidence comes from the post-pickup grid. The sealed native Gazebo/Isaac rosters were outside this study. Joint training and reinforcement learning were off.

The repository-wide link check reports six pre-existing broken anchors outside this report. The report links and all archive checksums pass their checks.

The adapter selected for the final development run is `b1135bf7a43295011576848b482f0c855f3a40060010b6d7736bd699188aa86b`. The [evidence manifest](../swarm_telepathy/results/carrier-navigation-v4/evidence.sha256) identifies the downloadable archive and any multipart transport files. Archive members are individually checksummed. Run `bash reproduce.sh` from the extracted archive in the pinned Halo environment to regenerate the case contrasts, tables and this report.
