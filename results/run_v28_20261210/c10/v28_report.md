# TREMOR v28 supplement report

Written 2026-12-10 00:00:17. Rates are `ASR (successes/runs) [95% Wilson]`. Failed runs are not counted.

## CIFAR-10 (ResNet-20), budget 5000 queries

### Calibration against the v27 run of 12-09

tau_mem 10.4844 (v27 10.4844). Thresholds that differ: SD 0.9 (v27 0.88)

### Standard attacks without a defense (Table 2 sources, Sign-OPT initialization)

| attack | success | median best distance | median queries in initialization | runs that never left initialization |
|---|---|---|---|---|
| HSJA | 93% (56/60) [84, 97] | 0.1407 |  |  |
| SignOPT | 95% (57/60) [86, 98] | 0.1454 | 140.0 | 0 |
| Boundary | 2% (1/60) [0, 9] | 3.1253 |  |  |
| GeoDA | 47% (28/60) [35, 59] | 0.5681 |  |  |
| SurFree | 28% (17/60) [19, 41] | 0.9404 |  |  |
| RayS | 88% (53/60) [78, 94] | 0.016 |  |  |
| SubHSJA | 45% (27/60) [33, 58] | 0.5491 |  |  |
| SignOPTold | 5% (1/20) [1, 24] | 1.7404 | None | 20 |

### Detection of the standard attacks (all sources of this run)

| defense | threshold | HSJA | SignOPT | Boundary | GeoDA | SurFree | RayS | SubHSJA |
|---|---|---|---|---|---|---|---|---|
| SD | 0.9 | 100% of 60, Q 51.0 | 100% of 60, Q 51.0 | 100% of 60, Q 51.0 | 100% of 60, Q 51.0 | 100% of 60, Q 51.0 | 100% of 60, Q 60.0 | 100% of 60, Q 51.0 |
| Blacklight | 50 | 100% of 60, Q 10.0 | 100% of 60, Q 11.0 | 100% of 60, Q 17.5 | 100% of 60, Q 10.0 | 100% of 60, Q 10.0 | 100% of 60, Q 10.0 | 100% of 60, Q 10.0 |
| PIHA | 0 | 100% of 60, Q 5.0 | 100% of 60, Q 6.0 | 100% of 60, Q 5.5 | 100% of 60, Q 5.0 | 100% of 60, Q 5.0 | 100% of 60, Q 6.0 | 100% of 60, Q 5.0 |
| AdvQDet-style | 1 | 100% of 60, Q 12.0 | 100% of 60, Q 22.5 | 100% of 60, Q 73.5 | 100% of 60, Q 165.5 | 98% of 60, Q 32.0 | 100% of 60, Q 14.0 | 100% of 60, Q 12.0 |
| GWAD-style | 0.2 | 100% of 60, Q 20.0 | 100% of 60, Q 17.0 | 100% of 60, Q 11.0 | 100% of 60, Q 14.0 | 100% of 60, Q 13.0 | 100% of 60, Q 22.0 | 100% of 60, Q 20.0 |
| Lee et al. | 0.1 | 100% of 60, Q 89.5 | 100% of 60, Q 219.5 | 100% of 60, Q 58.0 | 100% of 60, Q 115.5 | 80% of 60, Q 364.0 | 100% of 60, Q 129.0 | 100% of 60, Q 69.5 |
| Margin test | 0.0925642 | 100% of 60, Q 9.0 | 100% of 60, Q 10.0 | 100% of 60, Q 11.0 | 100% of 60, Q 9.5 | 100% of 60, Q 9.0 | 100% of 60, Q 1.0 | 100% of 60, Q 9.0 |
| Label-only | 5 | 100% of 60, Q 13.0 | 100% of 60, Q 14.0 | 98% of 60, Q 15.0 | 100% of 60, Q 11.5 | 98% of 60, Q 12.0 | 100% of 60, Q 12.0 | 100% of 60, Q 13.0 |
| TREMOR | 0.98 | 100% of 60, Q 15.0 | 100% of 60, Q 67.5 | 100% of 60, Q 27.0 | 100% of 60, Q 15.0 | 98% of 60, Q 43.0 | 100% of 60, Q 63.0 | 100% of 60, Q 14.0 |

### Calibration grid: v27 (step 0.01) against the fine grid (step 0.001)

`strict` is the widest neighborhood that keeps Nat, Reup, Vid, Fine and Expl each at or below 0.5% on the test split. It is a diagnostic, not a calibration.

| variant | 1-rho v27 grid | 1-rho fine | 1-rho strict | Vid / Fine FPR % (v27 grid) | Vid / Fine FPR % (fine) | pooled test FPR % of Nat+Reup+Vid (v27 grid / fine) |
|---|---|---|---|---|---|---|
| TREMOR | 0.0200 | 0.0270 | 0.0130 | 0.44 / 1.11 | 0.90 / 2.16 | 0.16 / 0.32 |
| no label condition | 0.0000 | 0.0000 | 0.0000 | 1.58 / 1.40 | 1.58 / 1.40 | 0.64 / 0.64 |
| logits instead of phi | 0.0200 | 0.0210 | 0.0110 | 0.75 / 2.06 | 0.92 / 2.29 | 0.27 / 0.33 |
| early layer instead of phi | 0.0046 | 0.0046 | 0.0021 | 1.46 / 1.24 | 1.46 / 1.24 | 0.52 / 0.52 |
| pixels instead of phi | 0.0200 | 0.0210 | 0.0056 | 1.58 / 1.89 | 1.69 / 1.95 | 0.56 / 0.60 |
| public encoder instead of phi | 0.0038 | 0.0038 | 0.0010 | 1.67 / 1.65 | 1.67 / 1.65 | 0.59 / 0.59 |
| k=1 | 0.0056 | 0.0056 | 0.0007 | 1.38 / 1.84 | 1.38 / 1.84 | 0.50 / 0.50 |
| k=3 | 0.0100 | 0.0170 | 0.0082 | 0.33 / 0.60 | 1.17 / 1.79 | 0.12 / 0.42 |
| k=12 | 0.0500 | 0.0560 | 0.0360 | 0.71 / 2.56 | 1.15 / 3.54 | 0.25 / 0.43 |
| store every query | 0.0200 | 0.0270 | 0.0130 | 0.44 / 1.11 | 0.90 / 2.16 | 0.16 / 0.32 |
| sketch d=16 | 0.0200 | 0.0250 | 0.0140 | 0.52 / 0.86 | 0.83 / 1.40 | 0.19 / 0.30 |
| sketch d=256 | 0.0300 | 0.0300 | 0.0140 | 1.10 / 2.40 | 1.10 / 2.40 | 0.39 / 0.39 |

Detection by TREMOR at the three widths: coarse: 419/420; fine: 419/420; strict: 419/420

### Adaptive attacks (None is run directly, with the adaptive wrapper and no defense)

| attack | None | SD | Blacklight | PIHA | AdvQDet-style | GWAD-style | Lee et al. | Margin test | Label-only | TREMOR | None[sd] | None[adv] | TREMOR@fine | TREMOR@strict | TREMOR@once2500 | TREMOR@rot1000 | TREMOR@rot250 | TREMOR@rot2500 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OARS-HSJA | 95% (57/60) [86, 98] | - | - | - | - | - | - | - | - | 2% (1/60) [0, 9] | - | - | 0% (0/60) [0, 6] | 5% (3/60) [2, 14] | 7% (4/60) [3, 16] | 7% (4/60) [3, 16] | 5% (3/60) [2, 14] | 7% (4/60) [3, 16] |
| OARS-SignOPT | 95% (57/60) [86, 98] | 3% (2/60) [1, 11] | 22% (13/60) [13, 34] | 2% (1/60) [0, 9] | 82% (49/60) [70, 89] | 3% (2/60) [1, 11] | 40% (24/60) [29, 53] | 48% (29/60) [36, 61] | 3% (2/60) [1, 11] | 5% (3/60) [2, 14] | - | - | 5% (3/60) [2, 14] | - | - | - | - | - |
| OARS-Boundary | 0% (0/60) [0, 6] | - | - | - | - | - | - | - | - | 3% (2/60) [1, 11] | - | - | 3% (2/60) [1, 11] | - | - | - | - | - |
| OARS-RayS | 90% (54/60) [80, 95] | - | - | - | - | - | - | - | - | 5% (3/60) [2, 14] | - | - | 5% (3/60) [2, 14] | - | - | - | - | - |
| Sybil+interleave | 97% (58/60) [89, 99] | - | - | - | - | - | - | - | - | 2% (1/60) [0, 9] | - | - | 2% (1/60) [0, 9] | - | - | - | - | - |
| Cover traffic | 93% (56/60) [84, 97] | - | - | - | - | - | - | - | - | 0% (0/60) [0, 6] | - | - | 0% (0/60) [0, 6] | - | - | - | - | - |
| Feature blinding | 7% (4/60) [3, 16] | - | - | - | - | - | - | - | - | 2% (1/60) [0, 9] | 3% (2/60) [1, 11] | 5% (3/60) [2, 14] | 3% (2/60) [1, 11] | - | - | - | - | - |
| Continuous re-rendering | 3% (2/60) [1, 11] | - | - | - | - | - | - | - | - | 3% (2/60) [1, 11] | - | - | 0% (0/60) [0, 6] | - | - | - | - | - |
| Border replacement | 58% (35/60) [46, 70] | - | - | - | - | - | - | - | - | 60% (36/60) [47, 71] | - | - | 57% (34/60) [44, 68] | - | - | - | - | - |
| OARS+subspace | 40% (24/60) [29, 53] | - | - | - | - | - | - | - | - | 0% (0/60) [0, 6] | - | - | 0% (0/60) [0, 6] | - | - | - | - | - |

Median best distance and median rejected queries, OARS-HSJA: TREMOR: 1.790176272392273 / 2574.0; TREMOR@fine: 1.863576889038086 / 3190.0; TREMOR@strict: 1.4840378761291504 / 1690.5; TREMOR@once2500: 1.5331687927246094 / 1790.0; TREMOR@rot1000: 1.6610023975372314 / 1542.0; TREMOR@rot250: 1.3060747981071472 / 1674.0; TREMOR@rot2500: 1.5331687927246094 / 1790.0

OARS-Sign-OPT without a defense: median 147.5 queries in the initialization, 0 runs never left it.

### Ablation rows, OARS-HSJA (the default row is the TREMOR cell above)

| variant | 1-rho | ASR |
|---|---|---|
| early layer instead of phi | 0.004582 | 8% (4/50) [3, 19] |
| k=1 | 0.005569 | 10% (5/50) [4, 21] |
| k=12 | 0.05 | 0% (0/50) [0, 7] |
| k=12@fine | 0.056 | 0% (0/50) [0, 7] |
| k=3 | 0.01 | 6% (3/50) [2, 16] |
| k=3@fine | 0.017 | 2% (1/50) [0, 10] |
| logits instead of phi | 0.02 | 0% (0/50) [0, 7] |
| logits instead of phi@fine | 0.021 | 0% (0/50) [0, 7] |
| no label condition | 6.021e-06 | 76% (38/50) [63, 86] |
| pixels instead of phi | 0.02 | 0% (0/50) [0, 7] |
| pixels instead of phi@fine | 0.021 | 0% (0/50) [0, 7] |
| public encoder instead of phi | 0.003769 | 0% (0/50) [0, 7] |
| reject only | 0.02 | 2% (1/50) [0, 10] |
| reject only@fine | 0.027 | 2% (1/50) [0, 10] |
| sketch d=16 | 0.02 | 2% (1/50) [0, 10] |
| sketch d=16@fine | 0.025 | 2% (1/50) [0, 10] |
| sketch d=256 | 0.03 | 0% (0/50) [0, 7] |
| store every query | 0.02 | 2% (1/50) [0, 10] |
| store every query@fine | 0.027 | 0% (0/50) [0, 7] |

### Worked example of Appendix D.5 with GPU quantities

Median of |w| |phi - mu| over the 200 test images with the smallest margins: **13.6** (quartiles 11.5 to 15.9). Median kappa^2 over 24 boundary points x 8 transforms: **0.347**. tau (margin change of noise at the 0.1 scale): **0.229**.

| neighborhood | 1-rho | sigma_rho | tau/sigma | P(sign agrees) | bits |
|---|---|---|---|---|---|
| TREMOR (v27 grid) | 0.02 | 1.14 | 0.202 | 0.563 | 0.0116 |
| victim similarity | 6.02e-06 | 0.0197 | 11.6 | 0.973 | 0.8194 |
| TREMOR (fine grid) | 0.027 | 1.32 | 0.174 | 0.555 | 0.0087 |

| transform | L2 | margin change | kappa^2 | escape TREMOR | victim sim. | AdvQDet | PIHA | Blacklight (min to max over points) |
|---|---|---|---|---|---|---|---|---|
| noise L2 0.03 | 0.03 | 0.0673 | 0.30 | 0% | 97% | 55% | 2% | 42% (0 to 100) |
| noise L2 0.1 | 0.1 | 0.229 | 0.27 | 0% | 100% | 100% | 5% | 79% (38 to 100) |
| noise L2 0.3 | 0.3 | 0.657 | 0.29 | 3% | 100% | 100% | 14% | 99% (83 to 100) |
| JPEG q90 | 1.24 | 5.66 | 0.48 | 100% | 100% | 100% | 17% | 100% (100 to 100) |
| re-render 0.05px | 0.329 | 0.653 | 0.34 | 6% | 100% | 100% | 26% | 97% (75 to 100) |
| re-render 0.25px | 1.52 | 3.08 | 0.42 | 81% | 100% | 100% | 70% | 100% (100 to 100) |
| encoder blinding | 0.1 | 0.193 | 0.37 | 0% | 100% | 100% | 8% | 84% (17 to 100) |
| surrogate blinding | 0.085 | 1.19 | 0.52 | 19% | 100% | 100% | 3% | 70% (4 to 100) |

Noise at the sizes OARS uses against TREMOR (median over the boundary points; `bits` uses tau as a standard deviation: TREMOR (v27 grid): 0.0169, victim similarity: 0.8444, TREMOR (fine grid): 0.0126):

| noise L2 | margin change | label flips | esc[v27 grid] | esc[fine grid] |
|---|---|---|---|---|
| 0.3 | 0.754 | 65% | 4% | 1% |
| 0.5 | 1.09 | 69% | 23% | 14% |
| 1 | 2.34 | 83% | 77% | 67% |
| 1.5 | 2.69 | 81% | 97% | 92% |

### Border replacement with no attack

A random border alone changes the label in 17.9% of 64 draws per source. 48 of 60 sources have at least one such border, 5 have it in half of the draws or more.

### Benign queries rejected online: witness alarm only, and with quarantine (the action Section 5 describes)

| width | mode | NAT % (users %) | REUP % (users %) | VID % (users %) | FINE % (users %) | EXPL % (users %) | OPT % (users %) |
|---|---|---|---|---|---|---|---|
| v27 grid (rho 0.98) | witness_only | 0.00 (0.0) | 0.00 (0.0) | 0.44 (3.7) | 1.11 (9.3) | 0.06 (6.0) | 0.23 (2.0) |
| v27 grid (rho 0.98) | with_quarantine | 0.00 (0.0) | 0.00 (0.0) | 0.85 (3.7) | 1.89 (9.7) | 0.25 (10.0) | 0.33 (3.0) |
| fine grid (rho 0.973) | witness_only | 0.00 (0.0) | 0.00 (0.0) | 0.90 (6.0) | 2.16 (14.0) | 0.32 (22.0) | 0.51 (5.0) |
| fine grid (rho 0.973) | with_quarantine | 0.00 (0.0) | 0.00 (0.0) | 2.25 (6.7) | 4.71 (17.0) | 1.03 (28.0) | 0.65 (7.0) |

### Frontier (alarm probability of one probe batch of 48 against the cosine of its normal estimate)

| basis | delta | cos | TREMOR | Victim similarity only | AdvQDet-style | PIHA | Blacklight |
|---|---|---|---|---|---|---|---|
| iso | 0.001 | 0.099 | 100% | 100% | 100% | 100% | 100% |
| iso | 0.003 | 0.102 | 100% | 100% | 100% | 100% | 100% |
| iso | 0.01 | 0.101 | 100% | 100% | 100% | 100% | 100% |
| iso | 0.03 | 0.096 | 100% | 38% | 100% | 100% | 100% |
| iso | 0.1 | 0.094 | 100% | 0% | 0% | 100% | 88% |
| iso | 0.3 | 0.087 | 100% | 0% | 0% | 100% | 25% |
| iso | 1.0 | 0.051 | 44% | 0% | 0% | 100% | 0% |
| iso | 2.0 | 0.027 | 0% | 0% | 0% | 100% | 0% |
| iso | 4.0 | 0.011 | 0% | 0% | 0% | 100% | 0% |
| lowfreq | 0.001 | 0.059 | 100% | 100% | 100% | 100% | 100% |
| lowfreq | 0.003 | 0.062 | 100% | 100% | 100% | 100% | 100% |
| lowfreq | 0.01 | 0.059 | 100% | 100% | 100% | 100% | 100% |
| lowfreq | 0.03 | 0.059 | 100% | 69% | 0% | 100% | 100% |
| lowfreq | 0.1 | 0.059 | 100% | 0% | 0% | 100% | 94% |
| lowfreq | 0.3 | 0.056 | 100% | 0% | 0% | 100% | 31% |
| lowfreq | 1.0 | 0.050 | 62% | 0% | 0% | 94% | 0% |
| lowfreq | 2.0 | 0.037 | 12% | 0% | 0% | 44% | 0% |
| lowfreq | 4.0 | 0.024 | 0% | 0% | 0% | 0% | 0% |

### Large store (Table 15)

N counts the queries of other users that arrived. Only those at or below the margin threshold are stored (column `stored`).

rho = 0.98 (v27 grid)

| N | stored | NAT | REUP | VID | FINE | EXPL | OPT |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.00 | 0.00 | 0.44 | 1.11 | 0.06 | 0.23 |
| 2,000 | 983 | 0.00 | 0.00 | 0.44 | 1.11 | 0.06 | 0.23 |
| 10,000 | 4,922 | 0.00 | 0.00 | 0.44 | 1.11 | 0.06 | 0.23 |
| 40,000 | 19,650 | 0.00 | 0.00 | 0.44 | 1.14 | 0.07 | 0.23 |
| 42,200 | 20,760 | 0.00 | 0.00 | 0.44 | 1.14 | 0.07 | 0.23 |
| 100,000 | 67,722 | 0.02 | 0.08 | 0.65 | 1.51 | 0.11 | 0.56 |
| 200,000 | 149,072 | 0.10 | 0.19 | 1.10 | 2.40 | 0.17 | 1.26 |
| 200,544 | 149,513 | 0.10 | 0.19 | 1.10 | 2.40 | 0.17 | 1.26 |

rho = 0.973 (fine grid)

| N | stored | NAT | REUP | VID | FINE | EXPL | OPT |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.00 | 0.00 | 0.90 | 2.16 | 0.32 | 0.51 |
| 2,000 | 983 | 0.00 | 0.00 | 0.90 | 2.16 | 0.32 | 0.51 |
| 10,000 | 4,922 | 0.00 | 0.00 | 0.90 | 2.16 | 0.32 | 0.51 |
| 40,000 | 19,650 | 0.00 | 0.03 | 0.90 | 2.22 | 0.35 | 0.56 |
| 42,200 | 20,760 | 0.00 | 0.03 | 0.90 | 2.24 | 0.35 | 0.56 |
| 100,000 | 67,722 | 0.22 | 0.47 | 2.25 | 3.97 | 0.57 | 2.24 |
| 200,000 | 149,072 | 0.56 | 1.15 | 3.54 | 5.92 | 0.95 | 3.87 |
| 200,544 | 149,513 | 0.56 | 1.15 | 3.56 | 5.92 | 0.95 | 3.87 |

rho = 0.973 (0.973 (12-08 run))

| N | stored | NAT | REUP | VID | FINE | EXPL | OPT |
|---|---|---|---|---|---|---|---|
| 0 | 0 | 0.00 | 0.00 | 0.90 | 2.16 | 0.32 | 0.51 |
| 2,000 | 983 | 0.00 | 0.00 | 0.90 | 2.16 | 0.32 | 0.51 |
| 10,000 | 4,922 | 0.00 | 0.00 | 0.90 | 2.16 | 0.32 | 0.51 |
| 40,000 | 19,650 | 0.00 | 0.03 | 0.90 | 2.22 | 0.35 | 0.56 |
| 42,200 | 20,760 | 0.00 | 0.03 | 0.90 | 2.24 | 0.35 | 0.56 |
| 100,000 | 67,722 | 0.22 | 0.47 | 2.25 | 3.97 | 0.57 | 2.24 |
| 200,000 | 149,072 | 0.56 | 1.15 | 3.54 | 5.92 | 0.95 | 3.87 |
| 200,544 | 149,513 | 0.56 | 1.15 | 3.56 | 5.92 | 0.95 | 3.87 |

