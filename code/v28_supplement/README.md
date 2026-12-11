# v28 supplement

Code of the supplementary run that completes the main run. Its results are in `results/run_v28_20261210/`.

- `tremor_v28_supplement.ipynb` and `tremor_v28_supplement.py`: the notebook and the same code as a script. They are the cells of `code/tremor_experiments.ipynb` followed by the v28 cells.
- `v28_cells.py`: the code that is new in v28. It holds the Sign-OPT initialization of the reference implementation, per-shard ledgers and status files, the calibration grid, key rotation, the benign replay with quarantine and the large-noise measurement.
- `build_v28.py`: builds the notebook and the script above from the main notebook and `v28_cells.py`.
- `runpod/setup_v28.sh`, `run_v28.sh`, `status_v28.sh`: setup, run and progress check on one rented RTX 4090.

## Running

```bash
bash runpod/setup_v28.sh
V28_QUICK=1 bash runpod/run_v28.sh cifar 2
bash runpod/run_v28.sh cifar 6
bash runpod/run_v28.sh imagenet 2
bash runpod/status_v28.sh
```

The second argument is the number of workers on one GPU. A stopped run continues when the same command runs again. The time budget and the sources per cell are set at the top of `runpod/run_v28.sh`.
