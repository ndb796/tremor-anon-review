#!/usr/bin/env python3
"""Rebuild the paper tables and numbers of the v27 notebook from a results snapshot, on CPU.

usage: python3 nb_report_v5.py NOTEBOOK.ipynb SNAPSHOT(.zip or folder) WORKDIR

The snapshot is the zip of tremor_snapshot_v1.py (or any folder that holds a run folder with
passive_*.json at its top). Nothing needs models, data or a GPU. Only the writers that read ledgers
and JSON files run: table_main, table_adaptive (CIFAR-10 and ImageNet), table_ablation,
table_generality, table_cost, table_kappa_gpu, fig_qdet, fig_floor, fig_frontier_gpu, fig_progress,
write_numbers, write_cells_json, fig_progress_v27, fig_ci_v27. Writers that need benign signatures
or trace arrays (table_bench, fig_evidence_gpu, channel curves) are skipped, and their old outputs
stay in the paper.

WORKDIR/snap/            the unpacked snapshot (left as it is)
WORKDIR/out/             a copy of the run folder that the notebook code reads and writes
WORKDIR/out/paper_artifacts/  tables/*.tex, figures/*, gpu2_numbers.tex, cells.json
WORKDIR/nb_report.json   which writers ran, which failed, and the numbers they produced
"""
import ast, json, os, shutil, sys, time, traceback, zipfile
from pathlib import Path


def find_run(root):
    """The folder that holds passive_*.json at its top, the main run folder first."""
    cands = []
    for dp, dns, fns in os.walk(root):
        if any(f.startswith("passive_") and f.endswith(".json") for f in fns):
            cands.append(Path(dp))
    if not cands:
        sys.exit(f"no run folder with passive_*.json under {root}")
    cands.sort(key=lambda p: (p.name != "tremor_runs_v19_both", len(str(p))))
    return cands[0]


def main():
    nb_path, snap, work = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
    work.mkdir(parents=True, exist_ok=True)
    if snap.is_file():
        sd = work / "snap"
        if not sd.exists():
            sd.mkdir()
            with zipfile.ZipFile(snap) as z:
                for m in z.infolist():                      # refuse paths that leave the folder
                    t = (sd / m.filename).resolve()
                    if not str(t).startswith(str(sd.resolve())):
                        sys.exit(f"unsafe path in zip: {m.filename}")
                z.extractall(sd)
        snap = sd
    run = find_run(snap)
    out = work / "out"
    if out.exists():
        out = work / f"out_{time.strftime('%H%M%S')}"
    shutil.copytree(run, out)
    print(f"run folder {run}\ncopy      {out}")

    os.environ.update(TREMOR_OUT=str(out), TREMOR_SMOKE="0", TREMOR_BUDGET_H="1", TREMOR_DATASETS="both",
                      TREMOR_DATA=str(work / "data_unused"), MPLBACKEND="Agg")
    nb = json.load(open(nb_path))
    cells = [c for c in nb["cells"] if c["cell_type"] == "code"]
    srcs = ["".join(c["source"]) for c in cells]
    first = next(i for i, s in enumerate(srcs) if "Cell 1. Configuration" in s)
    last = next(i for i, s in enumerate(srcs) if "def write_cells_json" in s)
    g = {"__name__": "tremor_report", "display": print, "get_ipython": lambda: None}
    for i in range(first, last + 1):
        exec(compile(srcs[i], f"<cell {i}>", "exec"), g)
    print(f"executed code cells {first}..{last}")

    # the caption list of stage_S8, read from the notebook so that it always matches
    s8 = next(n for n in ast.walk(ast.parse(srcs[next(i for i, s in enumerate(srcs) if "def stage_S8" in s)]))
              if isinstance(n, ast.FunctionDef) and n.name == "stage_S8")
    adapt_specs = None
    for n in ast.walk(s8):
        if isinstance(n, ast.For) and isinstance(n.iter, ast.List) and n.iter.elts and isinstance(n.iter.elts[0], ast.Tuple) \
                and len(n.iter.elts[0].elts) == 4:
            adapt_specs = eval(compile(ast.Expression(n.iter), "<specs>", "eval"), g)
            break
    rep = dict(snapshot=str(sys.argv[2]), run=str(run), ran=[], failed={}, skipped=[])

    def run_fn(name, *a):
        try:
            r = g[name](*a)
            rep["ran"].append(name + (f"({a[0]})" if a else ""))
            return r
        except Exception as e:
            rep["failed"][name + (f"({a[0]})" if a else "")] = f"{e}"
            print(f"[{name}] failed: {e}\n{traceback.format_exc()}")
            return None

    g["status"]("S8_report (rebuilt from a snapshot)")
    (g["PA"] / "figures").mkdir(parents=True, exist_ok=True)
    out_main = run_fn("table_main")
    S = out_main[0] if out_main is not None else None
    for ds, fn, lab, cap in adapt_specs:
        run_fn("table_adaptive", ds, fn, lab, cap)
    for name in ["table_ablation", "table_generality", "table_cost", "table_kappa_gpu",
                 "fig_qdet", "fig_floor", "fig_frontier_gpu", "fig_progress"]:
        run_fn(name)
    rep["skipped"] = ["table_bench (needs benign signatures)", "fig_evidence_gpu (needs trace arrays)",
                      "fig_channels_gpu and chan.* numbers (channel curves need trace arrays)",
                      "export_evidence, export_visuals, write_bundle"]
    run_fn("write_numbers", S)
    for name in ["write_cells_json", "fig_progress_v27", "fig_ci_v27"]:
        run_fn(name)
    rep["nums"] = dict(g["NUMS"])
    pa = g["PA"]
    rep["tables"] = sorted(p.name for p in (pa / "tables").glob("*.tex") if p.stat().st_mtime > time.time() - 3600)
    rep["figures"] = sorted(p.name for p in (pa / "figures").glob("*") if p.stat().st_mtime > time.time() - 3600)
    json.dump(rep, open(work / "nb_report.json", "w"), indent=1, ensure_ascii=False)
    print(json.dumps({k: rep[k] for k in ("ran", "failed", "tables", "figures")}, indent=1))
    print(f"numbers: {len(rep['nums'])}  ->  {pa / 'gpu2_numbers.tex'}")


if __name__ == "__main__":
    main()
