# TREMOR v28 supplement report

Written 2026-12-10 09:40:53. Rates are `ASR (successes/runs) [95% Wilson]`. Failed runs are not counted.

## ImageNet (ResNet-50), budget 10000 queries

### Calibration against the v27 run of 12-09

tau_mem 3.17676 (v27 3.1748). All thresholds match v27.

### Standard attacks without a defense (Table 2 sources, Sign-OPT initialization)

| attack | success | median best distance | median queries in initialization | runs that never left initialization |
|---|---|---|---|---|
| SignOPT | 65% (26/40) [50, 78] | 6.6564 | 139.0 | 0 |
| SignOPTold | 10% (1/10) [2, 40] | 45.6208 | None | 10 |

### Detection of the standard attacks (all sources of this run)

| defense | threshold | HSJA | SignOPT | Boundary | GeoDA | SurFree | RayS | SubHSJA |
|---|---|---|---|---|---|---|---|---|
| SD | 0.5 | - | 100% of 40, Q 51.0 | - | - | - | - | - |
| Blacklight | 47 | - | 100% of 40, Q 11.0 | - | - | - | - | - |
| PIHA | 0 | - | 100% of 40, Q 4.0 | - | - | - | - | - |
| AdvQDet-style | 0.999908 | - | 100% of 40, Q 10.0 | - | - | - | - | - |
| GWAD-style | 0.82 | - | 100% of 40, Q 55.0 | - | - | - | - | - |
| Lee et al. | 0.096 | - | 100% of 40, Q 362.0 | - | - | - | - | - |
| Margin test | 0.0166524 | - | 100% of 40, Q 11.0 | - | - | - | - | - |
| Label-only | 5 | - | 100% of 40, Q 14.5 | - | - | - | - | - |
| TREMOR | 0.93 | - | 100% of 40, Q 21.5 | - | - | - | - | - |

### Calibration grid: v27 (step 0.01) against the fine grid (step 0.001)

`strict` is the widest neighborhood that keeps Nat, Reup, Vid, Fine and Expl each at or below 0.5% on the test split. It is a diagnostic, not a calibration.

| variant | 1-rho v27 grid | 1-rho fine | 1-rho strict | Vid / Fine FPR % (v27 grid) | Vid / Fine FPR % (fine) | pooled test FPR % of Nat+Reup+Vid (v27 grid / fine) |
|---|---|---|---|---|---|---|
| TREMOR | 0.0700 | 0.0700 | 0.0310 | 0.78 / 1.73 | 0.78 / 1.73 | 0.31 / 0.31 |
| no label condition | 0.0017 | 0.0017 | 0.0001 | 1.25 / 2.23 | 1.25 / 2.23 | 0.59 / 0.59 |
| logits instead of phi | 0.0600 | 0.0600 | 0.0190 | 1.25 / 2.00 | 1.25 / 2.00 | 0.50 / 0.50 |
| early layer instead of phi | 0.0100 | 0.0140 | 0.0068 | 0.16 / 0.74 | 0.38 / 1.18 | 0.06 / 0.15 |
| pixels instead of phi | 0.0500 | 0.0590 | 0.0056 | 0.97 / 1.83 | 1.81 / 2.25 | 0.47 / 0.87 |
| public encoder instead of phi | 0.0800 | 0.0810 | 0.0330 | 0.91 / 2.11 | 0.91 / 2.15 | 0.37 / 0.37 |
| k=1 | 0.0200 | 0.0220 | 0.0082 | 1.38 / 2.25 | 1.62 / 2.57 | 0.63 / 0.73 |
| k=3 | 0.0500 | 0.0510 | 0.0190 | 1.31 / 2.51 | 1.38 / 2.69 | 0.53 / 0.55 |
| k=12 | 0.2600 | 0.2630 | 0.0640 | 1.69 / 2.46 | 1.75 / 2.63 | 0.74 / 0.79 |
| store every query | 0.0700 | 0.0700 | 0.0310 | 0.78 / 1.73 | 0.78 / 1.73 | 0.31 / 0.31 |
| sketch d=16 | 0.0500 | 0.0580 | 0.0260 | 0.69 / 1.20 | 0.81 / 1.54 | 0.28 / 0.33 |
| sketch d=256 | 0.0700 | 0.0720 | 0.0290 | 0.75 / 1.87 | 0.91 / 1.90 | 0.30 / 0.37 |

Detection by TREMOR at the three widths: coarse: 40/40; fine: 40/40; strict: 40/40

### Adaptive attacks (None is run directly, with the adaptive wrapper and no defense)

| attack | None | SD | Blacklight | PIHA | AdvQDet-style | GWAD-style | Lee et al. | Margin test | Label-only | TREMOR | TREMOR@rot1000 | TREMOR@rot5000 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| OARS-HSJA | 90% (36/40) [77, 96] | - | - | - | - | - | - | - | - | 0% (0/20) [0, 16] | 0% (0/20) [0, 16] | 0% (0/20) [0, 16] |
| OARS-SignOPT | 75% (30/40) [60, 86] | 10% (1/10) [2, 40] | 80% (8/10) [49, 94] | 0% (0/10) [0, 28] | 80% (8/10) [49, 94] | 10% (1/10) [2, 40] | 20% (2/10) [6, 51] | 70% (7/10) [40, 89] | 0% (0/10) [0, 28] | 2% (1/40) [0, 13] | - | - |
| OARS-Boundary | 0% (0/40) [0, 9] | - | - | - | - | - | - | - | - | - | - | - |
| OARS-RayS | 28% (11/40) [16, 43] | - | - | - | - | - | - | - | - | - | - | - |
| Sybil+interleave | 78% (31/40) [62, 88] | - | - | - | - | - | - | - | - | - | - | - |
| Cover traffic | 85% (34/40) [71, 93] | - | - | - | - | - | - | - | - | - | - | - |
| Feature blinding | 5% (2/40) [1, 17] | - | - | - | - | - | - | - | - | - | - | - |
| Continuous re-rendering | 5% (2/40) [1, 17] | - | - | - | - | - | - | - | - | - | - | - |
| Border replacement | 100% (40/40) [91, 100] | - | - | - | - | - | - | - | - | - | - | - |
| OARS+subspace | 100% (40/40) [91, 100] | - | - | - | - | - | - | - | - | - | - | - |

Median best distance and median rejected queries, OARS-HSJA: TREMOR: 59.96863555908203 / 5352.5; TREMOR@rot1000: 55.52593421936035 / 1239.5; TREMOR@rot5000: 55.258440017700195 / 4662.5

OARS-Sign-OPT without a defense: median 146.0 queries in the initialization, 0 runs never left it.

### Ablation rows, OARS-HSJA (the default row is the TREMOR cell above)

| variant | 1-rho | ASR |
|---|---|---|
| early layer instead of phi | 0.01 | 0% (0/30) [0, 11] |
| early layer instead of phi@fine | 0.014 | 0% (0/30) [0, 11] |
| k=1 | 0.02 | 3% (1/30) [1, 17] |
| k=12 | 0.26 | 0% (0/30) [0, 11] |
| k=12@fine | 0.263 | 0% (0/30) [0, 11] |
| k=1@fine | 0.022 | 0% (0/30) [0, 11] |
| k=3 | 0.05 | 0% (0/30) [0, 11] |
| k=3@fine | 0.051 | 0% (0/30) [0, 11] |
| logits instead of phi | 0.06 | 0% (0/30) [0, 11] |
| no label condition | 0.001727 | 77% (23/30) [59, 88] |
| pixels instead of phi | 0.05 | 0% (0/30) [0, 11] |
| pixels instead of phi@fine | 0.059 | 0% (0/30) [0, 11] |
| public encoder instead of phi | 0.08 | 0% (0/30) [0, 11] |
| public encoder instead of phi@fine | 0.081 | 0% (0/30) [0, 11] |
| reject only | 0.07 | 0% (0/30) [0, 11] |
| sketch d=16 | 0.05 | 0% (0/30) [0, 11] |
| sketch d=16@fine | 0.058 | 0% (0/30) [0, 11] |
| sketch d=256 | 0.07 | 0% (0/30) [0, 11] |
| sketch d=256@fine | 0.072 | 0% (0/30) [0, 11] |
| store every query | 0.07 | 0% (0/30) [0, 11] |

### Worked example of Appendix D.5 with GPU quantities

Median of |w| |phi - mu| over the 200 test images with the smallest margins: **21.6** (quartiles 17.9 to 25.7). Median kappa^2 over 12 boundary points x 8 transforms: **0.00784**. tau (margin change of noise at the 0.1 scale): **0.0317**.

| neighborhood | 1-rho | sigma_rho | tau/sigma | P(sign agrees) | bits |
|---|---|---|---|---|---|
| TREMOR (v27 grid) | 0.07 | 0.506 | 0.0627 | 0.520 | 0.0011 |
| victim similarity | 0.00173 | 0.0794 | 0.399 | 0.621 | 0.0426 |
| TREMOR (fine grid) | 0.07 | 0.506 | 0.0627 | 0.520 | 0.0011 |

| transform | L2 | margin change | kappa^2 | escape TREMOR | victim sim. | AdvQDet | PIHA | Blacklight (min to max over points) |
|---|---|---|---|---|---|---|---|---|
| noise L2 0.21 | 0.21 | 0.0101 | 0.01 | 0% | 0% | 0% | 0% | 48% (0 to 96) |
| noise L2 0.7 | 0.7 | 0.0317 | 0.01 | 0% | 0% | 13% | 0% | 91% (33 to 100) |
| noise L2 2.1 | 2.1 | 0.0853 | 0.01 | 0% | 14% | 89% | 0% | 100% (96 to 100) |
| JPEG q90 | 28.5 | 0.865 | 0.02 | 83% | 100% | 100% | 0% | 100% (100 to 100) |
| re-render 0.05px | 1.36 | 0.0244 | 0.01 | 0% | 3% | 54% | 4% | 90% (79 to 100) |
| re-render 0.25px | 7.32 | 0.223 | 0.01 | 0% | 79% | 99% | 29% | 100% (100 to 100) |
| encoder blinding | 0.7 | 0.127 | 0.01 | 0% | 26% | 100% | 0% | 88% (4 to 100) |
| surrogate blinding | 0.7 | 0.244 | 0.01 | 1% | 82% | 97% | 0% | 88% (25 to 100) |

Noise at the sizes OARS uses against TREMOR (median over the boundary points; `bits` uses tau as a standard deviation: TREMOR (v27 grid): 0.0015, victim similarity: 0.0539, TREMOR (fine grid): 0.0015):

| noise L2 | margin change | label flips | esc[v27 grid] | esc[fine grid] |
|---|---|---|---|---|
| 2.1 | 0.0802 | 46% | 0% | 0% |
| 3.5 | 0.134 | 56% | 0% | 0% |
| 7 | 0.204 | 56% | 0% | 0% |
| 10.5 | 0.272 | 56% | 8% | 8% |

### Border replacement with no attack

A random border alone changes the label in 29.0% of 64 draws per source. 40 of 40 sources have at least one such border, 3 have it in half of the draws or more.

### Benign queries rejected online: witness alarm only, and with quarantine (the action Section 5 describes)

| width | mode | NAT % (users %) | REUP % (users %) | VID % (users %) | FINE % (users %) | EXPL % (users %) | OPT % (users %) |
|---|---|---|---|---|---|---|---|
| v27 grid (rho 0.93) | witness_only | 0.00 (0.0) | 0.00 (0.0) | 0.78 (5.5) | 1.73 (11.6) | 1.51 (32.5) | 0.87 (8.8) |
| v27 grid (rho 0.93) | with_quarantine | 0.00 (0.0) | 0.00 (0.0) | 1.88 (5.5) | 3.89 (11.6) | 4.03 (32.5) | 1.57 (8.8) |
| fine grid (rho 0.93) | witness_only | 0.00 (0.0) | 0.00 (0.0) | 0.78 (5.5) | 1.73 (11.6) | 1.51 (32.5) | 0.87 (8.8) |
| fine grid (rho 0.93) | with_quarantine | 0.00 (0.0) | 0.00 (0.0) | 1.88 (5.5) | 3.89 (11.6) | 4.03 (32.5) | 1.57 (8.8) |

### Frontier (alarm probability of one probe batch of 48 against the cosine of its normal estimate)

| basis | delta | cos | TREMOR | Victim similarity only | AdvQDet-style | PIHA | Blacklight |
|---|---|---|---|---|---|---|---|
| iso | 0.001 | 0.013 | 100% | 100% | 100% | 100% | 100% |
| iso | 0.003 | 0.014 | 100% | 100% | 100% | 100% | 100% |
| iso | 0.01 | 0.014 | 100% | 100% | 100% | 100% | 100% |
| iso | 0.03 | 0.013 | 100% | 100% | 100% | 100% | 100% |
| iso | 0.1 | 0.013 | 100% | 100% | 100% | 100% | 50% |
| iso | 0.3 | 0.012 | 100% | 100% | 25% | 100% | 12% |
| iso | 1.0 | 0.011 | 100% | 0% | 0% | 100% | 0% |
| iso | 2.0 | 0.008 | 100% | 0% | 0% | 100% | 0% |
| iso | 4.0 | 0.006 | 100% | 0% | 0% | 100% | 0% |
| lowfreq | 0.001 | 0.023 | 100% | 100% | 100% | 100% | 100% |
| lowfreq | 0.003 | 0.023 | 100% | 100% | 100% | 100% | 100% |
| lowfreq | 0.01 | 0.023 | 100% | 100% | 100% | 100% | 100% |
| lowfreq | 0.03 | 0.023 | 100% | 100% | 100% | 100% | 100% |
| lowfreq | 0.1 | 0.023 | 100% | 100% | 38% | 100% | 50% |
| lowfreq | 0.3 | 0.019 | 100% | 75% | 0% | 100% | 12% |
| lowfreq | 1.0 | 0.014 | 100% | 0% | 0% | 100% | 0% |
| lowfreq | 2.0 | 0.007 | 100% | 0% | 0% | 100% | 0% |
| lowfreq | 4.0 | 0.004 | 75% | 0% | 0% | 100% | 0% |

