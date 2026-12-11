# run_v28_20261210 (supplementary run)

A supplementary run on one RTX 4090. It completes the main run in `../run_20261211` and does not replace it.

- `c10/`: CIFAR-10 (ResNet-20, 5,000 queries). Seven standard attacks on 60 sources each, the adaptive attacks, ablations on 50 sources.
- `in/`: the ImageNet subset (ResNet-50, 10,000 queries). Sign-OPT on 40 sources, the None column of the adaptive table on 40 sources, ablations on 30 sources.

`v28_report.md` in each folder summarizes the run with 95% Wilson intervals. The raw data are the ledgers (JSONL) in `active/`, `ablation/` and `traces/` and the JSON files in `coupling/`.

## What the paper takes from this run

- The None column of Tables 3 and 5 (each adaptive attack run with no defense) and the OARS-Sign-OPT row, whose initialization follows the reference implementation.
- Table 2 on CIFAR-10 and the Sign-OPT runs of Table 2 on ImageNet.
- The decision-noise table (`coupling/kappa_*.json`), the worked example of Appendix D.4 and the large noise of Section 8.4 (`coupling/d5_*.json`), and the frontier of Section 8.4 (`coupling/frontier_*.json`).
- The ablation table (`ablation/`), key rotation (the `TREMOR@rot*` columns of `v28_report.md`), the calibration grid, the benign replay with quarantine (`benign_online_*.json`), the random border flip (`coupling/border_flip_*.json`) and the origin of the Imagenette validation images (`in/imagenette_val_origin.json`).

## Notes

- The thresholds equal those of the main run (`anchor_*.json`). The similarity encoders of SD, AdvQDet and GWAD were trained anew in this run, so their numbers differ a little.
- The code is in `code/v28_supplement/`.
