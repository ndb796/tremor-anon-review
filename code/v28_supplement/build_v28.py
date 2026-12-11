"""Builds tremor_v28_supplement.ipynb from the v27 notebook and v28_cells.py.

    python build_v28.py <path to tremor_v27_oneshot.ipynb> [output folder]

The v27 notebook has its definitions in code cells 2 to 21 (cell 1 is its configuration, cells 22 and later run
its stages). This script keeps cells 2 to 21 unchanged, puts the v28 configuration in front and the v28 cells behind.
It also writes the flat script (tremor_v28_supplement.py) and checks that it parses.
"""
import ast, io, json, os, sys

here = os.path.dirname(os.path.abspath(__file__))
src = sys.argv[1]
out_dir = sys.argv[2] if len(sys.argv) > 2 else here
nb = json.load(io.open(src, encoding="utf-8"))
cells = nb["cells"]

# guards: the layout of the v27 notebook this script was written for
assert "".join(cells[1]["source"]).lstrip().startswith("# === 출력 폴더는"), "cell 1 is not the v27 configuration cell"
assert "def fig_ci_v27" in "".join(cells[21]["source"]), "cell 21 is not the last v27 definition cell"
assert "".join(cells[23]["source"]).strip() != "" and all(
    "run_stage(" not in "".join(c["source"]) or "def run_stage" in "".join(c["source"]) for c in cells[2:22]), "a stage runs inside cells 2 to 21"
for need in ("def adaptive_run(", "def sign_opt(", "class OnlineTremor", "def stage_S1(", "def stage_S3(", "def kappa_rows(", "def frontier("):
    assert any(need in "".join(c["source"]) for c in cells[2:22]), f"missing in v27: {need}"


def mk(kind, text):
    lines = text.rstrip("\n").split("\n")
    c = {"cell_type": kind, "metadata": {}, "source": [l + "\n" for l in lines[:-1]] + [lines[-1]]}
    if kind == "code":
        c.update(execution_count=None, outputs=[])
    return c


parts, cur, kind = [], [], None
for line in io.open(os.path.join(here, "v28_cells.py"), encoding="utf-8").read().split("\n"):
    if line.startswith("# %% ["):
        if kind is not None:
            parts.append((kind, "\n".join(cur)))
        kind, cur = line[len("# %% ["):].split("]")[0], []
    else:
        cur.append(line)
parts.append((kind, "\n".join(cur)))

new = []
for kind, text in parts:
    if kind == "md":
        new.append(mk("markdown", "\n".join(l[2:] if l.startswith("# ") else l.lstrip("#") for l in text.strip("\n").split("\n"))))
    elif kind == "config":
        new.append(mk("code", text.strip("\n")))
        for c in cells[2:22]:                      # the v27 definitions, unchanged
            c = dict(c)
            if c["cell_type"] == "code":
                c["outputs"], c["execution_count"] = [], None
            new.append(c)
    else:
        new.append(mk("code", text.strip("\n")))

nb["cells"] = new
os.makedirs(out_dir, exist_ok=True)
p_nb = os.path.join(out_dir, "tremor_v28_supplement.ipynb")
json.dump(nb, io.open(p_nb, "w", encoding="utf-8"), ensure_ascii=False, indent=1)
flat = "\n\n".join("".join(c["source"]) for c in new if c["cell_type"] == "code") + "\n"
p_py = os.path.join(out_dir, "tremor_v28_supplement.py")
io.open(p_py, "w", encoding="utf-8").write(flat)
ast.parse(flat)
print("wrote", p_nb, "and", p_py, "|", len(new), "cells,", flat.count("\n"), "lines; the script parses")
