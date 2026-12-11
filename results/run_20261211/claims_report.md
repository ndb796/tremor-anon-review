# Claim check of the paper's prose against this result folder

result folder: run_final

| where | claim | status | evidence |
|---|---|---|---|
| abstract, intro, RQ1 | TREMOR detects every standard attack | **HOLDS** | c10: 231/231 runs detected; in: 229/229 runs detected |
| abstract, intro | TREMOR stops most adaptive attacks | **CHECK** | c10: 9/10 rows at or below 10%; in: 9/10 rows at or below 10% |
| abstract, RQ1 | TREMOR raises few false alarms (max over look-alike categories) | **HOLDS** | c10: max FPR 1.11%; in: max FPR 1.73% |
| RQ1 | Blacklight detects every run (c10) | **HOLDS** | 231/231, VID FPR 9.5% |
| RQ1 | PIHA detects every run (c10) | **HOLDS** | 231/231, VID FPR 41.3% |
| RQ1 | Blacklight detects every run (in) | **HOLDS** | 229/229, VID FPR 0.8% |
| RQ1 | PIHA detects every run (in) | **HOLDS** | 229/229, VID FPR 18.9% |
| RQ1 | embedding detectors do better on video than the hash detectors (c10) | **HOLDS** | embedding max 1.73% vs hash min 9.52% |
| RQ1 | AdvQDet-style threshold is at near-exact duplicates (c10) | **HOLDS** | thr 0.9999999 |
| RQ1 | Explanation clients: SD and label-only flag most (>50%), Blacklight more than a third (c10) | **HOLDS** | SD 81.1%, Label-only 71.1%, Blacklight 38.5% |
| RQ1 | Explanation is the hardest category (c10) | **CHECK** | mean FPR per category over the baselines: NAT 0.1%, REUP 1.8%, VID 6.9%, FINE 7.1%, EXPL 27.0%, OPT 18.5% |
| RQ1 | label-only spares re-uploads and video (c10) | **HOLDS** | REUP 0.03%, VID 0.73%, EXPL 71.1% |
| RQ1 | margin test keeps false alarms low and detects every run (c10) | **HOLDS** | 231/231, FPR NAT 0.3, REUP 0.7, VID 1.3, FINE 2.3, EXPL 2.1 |
| RQ1 | TREMOR q90 exists (c10) | **HOLDS** | q90 103, median 22 |
| RQ1 | TREMOR q90 exists (in) | **HOLDS** | q90 70, median 16 |
| RQ2 | OARS-HSJA keeps most of its success against Blacklight, AdvQDet, Lee, margin (>=50%) | **HOLDS** | Blacklight 77% (46/60, CI 64.6 to 85.6); AdvQDet-style 88% (53/60, CI 77.8 to 94.2); Lee et al. 85% (51/60, CI 73.9 to 91.9); Margin test 85% (51/60, CI 73.9 to 91.9) |
| RQ2 | SD, PIHA and GWAD stop OARS-HSJA (<=10%) | **HOLDS** | SD 0% (0/60, CI 0.0 to 6.0); PIHA 0% (0/60, CI 0.0 to 6.0); GWAD-style 0% (0/60, CI 0.0 to 6.0) |
| RQ2 | Against TREMOR OARS-HSJA success falls to X% | **CHECK** | 2% (1/60, CI 0.3 to 8.9) |
| RQ2 | Sybil defeats per-account defenses (SD, GWAD, Lee, Label-only >=50%) and not TREMOR (<=10%) | **HOLDS** | SD 97% (58/60, CI 88.6 to 99.1); GWAD-style 93% (56/60, CI 84.1 to 97.4); Lee et al. 93% (56/60, CI 84.1 to 97.4); Label-only 97% (58/60, CI 88.6 to 99.1); TREMOR 2% (1/60, CI 0.3 to 8.9) |
| RQ2 | Cover traffic defeats GWAD and Lee (>=50%) but not TREMOR (<=10%) | **BREAKS** | GWAD-style 42% (25/60, CI 30.1 to 54.3); Lee et al. 90% (54/60, CI 79.9 to 95.3); TREMOR 0% (0/60, CI 0.0 to 6.0) |
| RQ2 | Feature blinding succeeds in 97% of runs without a defense and in at most 15% against any defense (CIFAR-10) | **BREAKS** | SD 2% (n=60); Blacklight 7% (n=60); PIHA 3% (n=60); AdvQDet-style 3% (n=60); GWAD-style 7% (n=60); Lee et al. 12% (n=60); Margin test 7% (n=60); Label-only 5% (n=60); TREMOR 2% (n=60); no defense 97% (32/33, CI 84.7 to 99.5) |
| RQ2 | Sign-OPT, Boundary and continuous re-rendering reach eps without a defense in 9%, 3% and 3% of runs | **HOLDS** | OARS-SignOPT 9% (3/33, CI 3.1 to 23.6); OARS-Boundary 3% (1/33, CI 0.5 to 15.3); Continuous re-rendering 3% (2/60, CI 0.9 to 11.4) |
| RQ2 | label-only stops most input-only evasions (rows other than Sybil at or below 10%) | **CHECK** | OARS-HSJA 3%; OARS-SignOPT 7%; OARS-Boundary 2%; OARS-RayS 2%; Sybil+interleave 97%; Cover traffic 7%; Feature blinding 5%; Continuous re-rendering 3%; Border replacement 58%; OARS+subspace 3% |
| RQ2 | margin test falls to OARS-HSJA | **CHECK** | 85% (51/60, CI 73.9 to 91.9) |
| RQ2 | TREMOR stays at or near zero (<=10%) in every row but one (border replacement) | **HOLDS** | rows above 10%: Border replacement 58% |
| RQ2, discussion | Border replacement: no defense stops it, it succeeds without a defense, only SD lowers it | **CHECK** | None 58% (35/60, CI 45.7 to 69.9); SD 22% (13/60, CI 13.1 to 33.6); Blacklight 60% (36/60, CI 47.4 to 71.4); PIHA 55% (33/60, CI 42.5 to 66.9); AdvQDet-style 53% (32/60, CI 40.9 to 65.4); GWAD-style 60% (36/60, CI 47.4 to 71.4); Lee et al. 60% (36/60, CI 47.4 to 71.4); Margin test 58% (35/60, CI 45.7 to 69.9); Label-only 58% (35/60, CI 45.7 to 69.9); TREMOR 58% (35/60, CI 45.7 to 69.9) |
| RQ2 | Among low-FPR defenses only TREMOR stays near zero in all rows but one | **CHECK** | low-FPR baselines (max FPR <= 5% outside OPT): AdvQDet-style, Lee et al., Margin test; their rows above 10%: AdvQDet-style: 4; Lee et al.: 7; Margin test: 4 |
| RQ2 ImageNet | TREMOR stays at or below 5% in every ImageNet row but border replacement | **HOLDS** | OARS-HSJA 0% (n=40); OARS-SignOPT 0% (n=40); OARS-Boundary 0% (n=40); OARS-RayS 0% (n=40); Sybil+interleave 2% (n=40); Cover traffic 0% (n=40); Feature blinding 2% (n=40); Continuous re-rendering 0% (n=40); Border replacement 100% (n=40); OARS+subspace 5% (n=40) |
| RQ2 ImageNet | the defenses that fall on CIFAR-10 fall in the same rows on ImageNet | **CHECK** | SD: c10 falls 1, in falls 2, shared 1; Blacklight: c10 falls 2, in falls 3, shared 2; PIHA: c10 falls 1, in falls 1, shared 1; AdvQDet-style: c10 falls 3, in falls 3, shared 2; GWAD-style: c10 falls 2, in falls 2, shared 2; Lee et al.: c10 falls 5, in falls 5, shared 4; Margin test: c10 falls 3, in falls 3, shared 2; Label-only: c10 falls 2, in falls 2, shared 2 |
| RQ2 other victims | c10/resnet56: detects 80 of 84 standard runs and OARS-HSJA never succeeds | **HOLDS** | DR 80/84, OARS-HSJA 0% (0/12, CI 0.0 to 24.3), FPR vid+fine 3.32% |
| RQ2 other victims | c10/vgg13_bn: detects every standard run and OARS-HSJA never succeeds | **HOLDS** | DR 84/84, OARS-HSJA 0% (0/12, CI 0.0 to 24.3), FPR vid+fine 4.38% |
| RQ2 other victims | c10/mobilenetv2_x1_0: detects every standard run and OARS-HSJA never succeeds | **HOLDS** | DR 84/84, OARS-HSJA 0% (0/12, CI 0.0 to 24.3), FPR vid+fine 2.76% |
| RQ2 other victims | in/vit_b_16: detects every standard run and OARS-HSJA never succeeds | **HOLDS** | DR 70/70, OARS-HSJA 0% (0/10, CI 0.0 to 27.8), FPR vid+fine 3.33% |
| RQ3 | precision floor grows with the width | **HOLDS** | 1-rho=0.001: median 0.52 (n=20), 1-rho=0.003: median 0.76 (n=20), 1-rho=0.01: median 1.30 (n=20), 1-rho=0.03: median 1.68 (n=20), 1-rho=0.1: median 2.82 (n=20) |
| discussion | a distilled surrogate may transfer better (S4b: steered vs isotropic OARS) | **CHECK** | Blacklight/iso 5% (3/60, CI 1.7 to 13.7); Blacklight/surrogate 3% (2/60, CI 0.9 to 11.4); None/iso 8% (5/60, CI 3.6 to 18.1); None/surrogate 5% (3/60, CI 1.7 to 13.7); TREMOR/iso 0% (0/60, CI 0.0 to 6.0); TREMOR/surrogate 2% (1/60, CI 0.3 to 8.9) |
| appendix ablation | c10: no label condition, OARS-HSJA succeeds again (prose c10 70%, in 80%) | **CHECK** | ASR 74% (37/50, CI 60.4 to 84.1); thr 0.9999939791055067; default ASR 2% (1/50, CI 0.4 to 10.5) |
| appendix ablation | c10: other spaces keep OARS-HSJA at or below 10% and raise false alarms above the default | **HOLDS** | default FPR 0.8%; logits FPR 1.4% ASR 0.0; early FPR 1.3% ASR 8.0; pixels FPR 1.7% ASR 0.0; public FPR 1.8% ASR 0.0 |
| appendix ablation | c10: every attack detected for k 1 to 12; FPR range; ASR at most X | **HOLDS** | k=1 DR 231/231 FPR 1.6% ASR 10.0; k=3 DR 231/231 FPR 0.5% ASR 6.0; k=12 DR 231/231 FPR 1.6% ASR 0.0 |
| appendix ablation | c10: storing every query changes nothing measurable | **CHECK** | FPR 0.77% vs 0.77%, DR 231/231 vs 231/231, ASR 2% (1/50, CI 0.4 to 10.5) vs 2% (1/50, CI 0.4 to 10.5) |
| appendix ablation | c10: sketch d 16 to 256 detect every attack; FPR range | **HOLDS** | sketch d=16 DR 231/231 FPR 0.7% ASR 2.0; sketch d=256 DR 231/231 FPR 1.8% ASR 0.0 |
| appendix ablation | c10: without quarantine rejection alone lets X% succeed, quarantine removes them | **CHECK** | reject only 2% (1/50, CI 0.4 to 10.5); with quarantine 2% (1/50, CI 0.4 to 10.5) |
| appendix ablation | in: no label condition, OARS-HSJA succeeds again (prose c10 70%, in 80%) | **CHECK** | ASR 73% (22/30, CI 55.6 to 85.8); thr 0.9982730167093405; default ASR 0% (0/30, CI 0.0 to 11.4) |
| appendix ablation | in: other spaces keep OARS-HSJA at or below 10% | **HOLDS** | default FPR 1.3%; logits FPR 1.6% ASR 0.0; early FPR 0.4% ASR 0.0; pixels FPR 1.4% ASR 0.0; public FPR 1.5% ASR 0.0 |
| appendix ablation | in: every attack detected for k 1 to 12; FPR range; ASR at most X | **HOLDS** | k=1 DR 229/229 FPR 1.8% ASR 3.3333333333333335; k=3 DR 229/229 FPR 1.9% ASR 0.0; k=12 DR 229/229 FPR 2.1% ASR 0.0 |
| appendix ablation | in: storing every query changes nothing measurable | **CHECK** | FPR 1.26% vs 1.26%, DR 229/229 vs 229/229, ASR 0% (0/30, CI 0.0 to 11.4) vs 0% (0/30, CI 0.0 to 11.4) |
| appendix ablation | in: sketch d 16 to 256 detect every attack; FPR range | **HOLDS** | sketch d=16 DR 229/229 FPR 0.9% ASR 0.0; sketch d=256 DR 229/229 FPR 1.3% ASR 0.0 |
| appendix ablation | in: without quarantine rejection alone lets X% succeed, quarantine removes them | **CHECK** | reject only 0% (0/30, CI 0.0 to 11.4); with quarantine 0% (0/30, CI 0.0 to 11.4) |
| all tables | no failed run left in the ledgers | **HOLDS** | {'active/ledger.jsonl': 0, 'ablation/ledger.jsonl': 0, 'surrogate/ledger.jsonl': 0, 'coupling/floor_ledger.jsonl': 0} |

HOLDS 31, BREAKS 2, CHECK 15
