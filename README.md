# TREMOR artifact

This repository holds the code, the raw results and the scripts behind the paper.

## What is here

```
code/tremor_experiments.ipynb   every GPU experiment, from data to the paper's tables
code/tools/                     rebuild the tables, numbers and figures from a result folder
code/pilot/                     the CPU pilot of Section 4, with its outputs in code/pilot/out
figures/                        the code that draws the real-image figures
results/run_20261211/           the main run behind the tables and numbers of the paper
results/run_20261202_channels/  the per-query measurements behind the evidence and channel figures
results/run_20261209/           an earlier run, kept for its recorded real-image queries (Figures 1 and 7)
code/tremor_v28_quick.ipynb     the replay of the full policy and the center sketch of Appendix D.8
results/run_v28_quick/          the results of that notebook (Table 16 and the center-sketch numbers)
code/v28_supplement/            a supplementary run with the Sign-OPT start of the reference implementation
results/run_v28_20261210/       its results (the None column and Sign-OPT row of Tables 3 and 5, Table 2 on
                                CIFAR-10, Table 4, the ablations and the other measurements listed in its README)
paper/paper_submission.pdf      the paper
```

## Running the experiments

Open `code/tremor_experiments.ipynb` in JupyterLab on a machine with one CUDA GPU and Run All.
The first cell sets a wall-clock budget and an output folder. Nothing else needs editing.
The notebook downloads the public datasets and the pretrained victims, trains the baseline
encoders, builds the benign streams of the benchmark, runs the attacks and the defenses, and
writes the paper's tables, numbers and figures at the end. Every stage appends to a ledger, so an
interrupted run continues where it stopped when the notebook is run again.

A run of the size in the paper takes about three days on one RTX 5090. A smaller run is set by
the budget in the first cell, and the tables are then built from whatever finished.

## Checking the paper without a GPU

```bash
python3 code/tools/nb_report_v5.py code/tremor_experiments.ipynb results/run_20261211 /tmp/rebuild
python3 code/tools/paper_update_v6.py results/run_20261211 /tmp/claims
python3 code/tools/tremor_figs_v6.py results/run_20261211 /tmp/figs
python3 code/tools/tremor_figs_v6.py results/run_20261202_channels /tmp/figs_channels
cd figures && python3 figs_imagenet_v34.py out
```

The first rebuilds every table and number from the raw ledgers. The second checks every result
claim of the paper against those ledgers and writes `claims_report.md`. The other three redraw
the figures. A figure whose data is not in the given folder is skipped with a note.

## The finished run in `results/run_20261211`

`active/`, `ablation/`, `surrogate/` and `traces/` each hold a `ledger.jsonl` with one JSON
object per finished work unit: the dataset, victim, defense, attack, source index, whether the
attack succeeded and the distance it reached. A row with an `error` key was retried and is left out
of the tables. `passive_*.json` hold the calibration and detection of every detector on every
victim, `coupling/` the decision-noise, frontier and precision-floor measurements, and
`paper_artifacts/` the tables and numbers as the paper prints them.
`paper_artifacts/ci_table.txt` gives k/n and a 95% Wilson interval for every cell of the adaptive tables
(Tables 3 and 5), and `paper_artifacts/cells.json` holds the same numbers as JSON. The None column and the
Sign-OPT row of those tables come from `results/run_v28_20261210`, whose `v28_report.md` gives k/n and the same intervals. `claims_report.md` is the
output of the second command above. The `DONE_*` files mark the stages that finished.

## The earlier run in `results/run_20261209`

`visuals/` holds real recorded queries, with the source image, the best adversarial example at a
ladder of query counts, and per-query labels and margins in the npz files. `visuals_v18_3/` holds
the recorded queries of an earlier run of the notebook, which Figure 1 and some rows of Figure 7
use. `figures/figs_imagenet_v34.py` redraws both figures from these two folders. The numbers of the
paper come from `results/run_20261211` and `results/run_v28_20261210`.
