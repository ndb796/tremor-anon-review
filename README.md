# TREMOR, artifact for review

This repository holds everything needed to check and reproduce the paper
*A Hard-Label Attack Cannot Hide Where It Touches the Boundary*.
It is an anonymized copy for double-blind review.

## What is here

```
code/tremor_experiments.ipynb   every GPU experiment, from data to the paper's tables
code/tools/                     rebuild the tables, numbers and figures from a result folder
code/pilot/                     the CPU pilot of Section 4
figures/                        the code that draws the paper's figures
results/run_20261209/           the run behind the paper: raw ledgers, calibration, tables, numbers
paper/paper_submission.pdf      the submitted paper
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
python3 code/tools/nb_report_v5.py code/tremor_experiments.ipynb results/run_20261209 /tmp/rebuild
python3 code/tools/paper_update_v5.py results/run_20261209 /tmp/claims
python3 code/tools/tremor_figs_v5.py results/run_20261209 /tmp/figs
cd figures && python3 figs_imagenet_v34.py out
```

The first rebuilds the tables and the numbers from the raw ledgers. The second checks every
result claim of the paper against those ledgers and writes `claims_report.md`. The third and
fourth redraw the figures.

## The run in `results/run_20261209`

`ledgers/` holds one JSON object per finished work unit, with the dataset, victim, defense,
attack, source index, whether the attack succeeded and the distance it reached. A row with an
`error` key was retried and is left out of the tables. `paper_artifacts/` holds the tables and
numbers as the paper uses them. `visuals/` holds real recorded queries, with the source image,
the best adversarial example at a ladder of query counts, and per-query labels and margins in the
npz files. The per-query images beyond the first eight were left out to keep this archive small
and are reproduced by the notebook. `visuals_v18_3/` holds the recorded queries of an earlier run of the experiment notebook, which Figure 1 and some rows of Figure 8 use. `figures/figs_imagenet_v34.py` redraws both figures from these two folders.
