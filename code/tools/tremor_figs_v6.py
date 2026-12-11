#!/usr/bin/env python3
"""TREMOR figures, v3.4 design pass. Builds on tremor_figs_v5 and changes three things.

1. The similarity baselines keep the blue family but get four lightness steps, so they can be told
   apart where they overlap: Blacklight dark, victim similarity mid, encoders light, hashes lightest.
2. One name per detector across the pilot figures: the witness detector is "TREMOR (ours)" and the
   pixel-window detector is "Blacklight-style", as in Table 1.
3. Figure 3 gets a tick at every measured noise level, and the pilot frontier (Figure 10) is drawn
   against the probe radius, with the boundary information in its own panel, instead of crowding
   five radii at the right edge.

    python3 tremor_figs_v6.py RUN_DIR OUTDIR
Writes fig_pilot_channels_v34, fig_pilot_price_v34, fig_pilot_frontier_v34 and, from the GPU run,
fig_frontier_gpu_v34, fig_channels_gpu_v34, fig_evidence_gpu_v34, fig_qdet_v34, fig_floor_v34.
"""
import json
import math
import os
import shutil
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import tremor_figs_v5 as F            # noqa: E402
import tremor_style as TS             # noqa: E402
from matplotlib.lines import Line2D   # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter  # noqa: E402

# ---------------------------------------------------------------- 1. four blues of one family
BLUE_DARK, BLUE_MID, BLUE_LIGHT, BLUE_PALE = "#1F4C8F", "#2F6DB5", "#5E92D9", "#86AEE6"
for name, col in [("Blacklight", BLUE_DARK), ("Blacklight-style", BLUE_DARK),
                  ("Victim similarity", BLUE_MID),
                  ("SD", BLUE_LIGHT), ("AdvQDet-style", BLUE_LIGHT), ("Independent encoder", BLUE_LIGHT),
                  ("PIHA", BLUE_PALE), ("Perceptual hash", BLUE_PALE)]:
    _, mk, lab = TS.ENTITY[name]
    TS.ENTITY[name] = (col, mk, lab)


def renamed(outdir, old, new):
    for ext in (".pdf", ".png"):
        src = Path(outdir) / (old + ext)
        if src.exists():
            shutil.move(str(src), str(Path(outdir) / (new + ext)))


# ---------------------------------------------------------------- 2. Figure 2 with one name per detector
def fig_pilot_channels_v34(run_dir, outdir):
    src = F.fig_pilot_channels.__code__
    # same function body; only the legend names of the right panel change
    old_show = None
    import inspect
    code = inspect.getsource(F.fig_pilot_channels)
    code = code.replace('SHOW = {"Label change": "Witness detector", "Boundary proximity": "Margin test", "Pixel similarity": "Pixel similarity",',
                        'SHOW = {"Label change": "TREMOR (ours)", "Boundary proximity": "Margin test", "Pixel similarity": "Blacklight-style",')
    code = code.replace("fig = new_fig(TEXTW, 2.75)", "fig = new_fig(TEXTW, 2.52)")      # v3.4: flatter panels, same content
    assert "2.52" in code
    assert "TREMOR (ours)" in code, "legend map not found"
    ns = dict(F.__dict__)
    exec(compile(code, "fig_pilot_channels_v34", "exec"), ns)
    out = ns["fig_pilot_channels"](run_dir, outdir)
    renamed(outdir, "fig_pilot_channels", "fig_pilot_channels_v34")
    return out


# ---------------------------------------------------------------- 3a. Figure 3 with a tick per level
def fig_pilot_price_v34(run_dir, outdir):
    import inspect
    code = inspect.getsource(F.fig_pilot_price)
    code = code.replace("ticks = [X0, 0.03, 0.1, 0.3, 1, 3]", "ticks = [X0, 0.03, 0.1, 0.3, 0.5, 1.5, 3]")
    code = code.replace("fig = new_fig(COLW, 2.6)", "fig = new_fig(COLW, 2.45)")
    assert "2.45" in code
    assert "0.5, 1.5, 3]" in code
    ns = dict(F.__dict__)
    exec(compile(code, "fig_pilot_price_v34", "exec"), ns)
    out = ns["fig_pilot_price"](run_dir, outdir)
    renamed(outdir, "fig_pilot_price", "fig_pilot_price_v34")
    return out


# ---------------------------------------------------------------- 3a'. Figure 3, final review (v34b)
def fig_pilot_price_v34b(run_dir, outdir):
    """Figure 3 as in v34, but the bottom panel's y label is one short line. The two-line label sat
    right under the top label, and 'runs detected (%)' and 'no defense (%)' read as one string."""
    import inspect
    code = inspect.getsource(F.fig_pilot_price)
    code = code.replace("ticks = [X0, 0.03, 0.1, 0.3, 1, 3]", "ticks = [X0, 0.03, 0.1, 0.3, 0.5, 1.5, 3]")
    code = code.replace("fig = new_fig(COLW, 2.6)", "fig = new_fig(COLW, 2.45)")
    code = code.replace('bx.set_ylabel("attack success,\\nno defense (%)")', 'bx.set_ylabel("success (%)")')
    code = code.replace('    out = save_exact(fig, "fig_pilot_price", outdir)',
                        '    fig.align_ylabels([ax, bx])\n    out = save_exact(fig, "fig_pilot_price", outdir)')
    assert "2.45" in code and "0.5, 1.5, 3]" in code
    assert 'bx.set_ylabel("success (%)")' in code, "bottom label not replaced"
    assert "fig.align_ylabels([ax, bx])" in code
    ns = dict(F.__dict__)
    exec(compile(code, "fig_pilot_price_v34b", "exec"), ns)
    out = ns["fig_pilot_price"](run_dir, outdir)
    renamed(outdir, "fig_pilot_price", "fig_pilot_price_v34b")
    return out


# ---------------------------------------------------------------- 3b. Figure 10 against the probe radius
def fig_pilot_frontier_v34(run_dir, outdir, pilot_dir=None):
    pilot_dir = Path(pilot_dir or F.DEFAULT_PILOT)
    rows = json.load(open(pilot_dir / "out" / "toy_frontier.json"))
    dets = [("Blacklight-style", "Blacklight-style"), ("pHash (PIHA-style)", "Perceptual hash"),
            ("Indep. encoder (SD/AdvQDet-style)", "Independent encoder"),
            ("Victim sim. only", "Victim similarity"), ("TREMOR k=5", "TREMOR")]
    tab = F.frontier_table(rows, [k for k, _ in dets], "iso", 4.0)
    r = np.array([t["delta"] for t in tab])
    peak = max(t["cos"] for t in tab)
    info = np.array([100.0 * t["cos"] / peak for t in tab])
    # radii at which the batch still keeps at least half of its peak information
    half = r[info >= 50]
    lo_r, hi_r = r[0] / 1.6, math.sqrt(half[-1] * r[np.argmax(r > half[-1])]) if (r > half[-1]).any() else r[-1] * 1.6

    fig = F.new_fig(F.COLW, 2.95)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.45, 1])
    ax = fig.add_subplot(gs[0]); bx = fig.add_subplot(gs[1], sharex=ax)
    for a in (ax, bx):
        F.setup_axes(a)
        a.set_xscale("log")
        a.axvspan(lo_r, hi_r, color=F.NEUTRAL_TINT, lw=0, zorder=0)
    F.ref_label(ax, math.sqrt(lo_r * hi_r), 112, "half or more of the information left", ha="center",
                va="center", color=F.INK2)
    order = [d for d in dets if d[1] != "TREMOR"] + [d for d in dets if d[1] == "TREMOR"]
    for key, name in order:
        y = np.array([100.0 * t.get(key, np.nan) for t in tab])
        hero = name == "TREMOR"
        F.draw_series(ax, r, y, name, lw=F.LW * 1.15 if hero else 1.2, ms=F.MS if hero else 4.0)
    ax.set_ylim(-5, 122)
    ax.yaxis.set_major_locator(FixedLocator([0, 50, 100]))
    ax.set_ylabel("batches that\nraise an alarm (%)")
    ax.tick_params(labelbottom=False)
    bx.plot(r, info, color=F.INK2, lw=1.2, marker="o", ms=3.6, markeredgecolor=F.SURFACE, markeredgewidth=0.8, zorder=3)
    for d, txt in [(0.1, None), (0.3, None), (1.0, None)]:
        i = int(np.argmin(abs(r - d)))
        bx.annotate(f"{info[i]:.0f}%", (r[i], info[i]), xytext=(3, 3), textcoords="offset points",
                    fontsize=F.FS_SMALL, color=F.INK, ha="left", va="bottom")
    bx.set_ylim(-8, 118)
    bx.yaxis.set_major_locator(FixedLocator([0, 50, 100]))
    bx.set_ylabel("information\nleft (% of peak)")
    bx.set_xlabel("radius of the probe batch (L₂)")
    bx.set_xlim(lo_r, r[-1] * 1.6)
    bx.xaxis.set_major_locator(FixedLocator([0.001, 0.01, 0.1, 1]))
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: F.fmt_plain(v)))
    for a in (ax, bx):
        F.style_ticks(a)
    order_l = [dets[-1]] + dets[:-1]
    hs = [F.series_handle(n, lw=F.LW * 1.15 if n == "TREMOR" else 1.2) for _, n in order_l]
    F.legend_below(fig, hs, [F.label_of(n) for _, n in order_l], ncol=3)
    out = F.save_exact(fig, "fig_pilot_frontier_v34", outdir)
    out["notes"] = (f"radii {list(r)}; information left {[round(v) for v in info]}; shaded up to radius {hi_r:.3g}")
    return out


def main():
    run_dir, outdir = sys.argv[1], sys.argv[2]
    os.makedirs(outdir, exist_ok=True)
    jobs = [("fig_pilot_channels_v34", fig_pilot_channels_v34), ("fig_pilot_price_v34", fig_pilot_price_v34),
            ("fig_pilot_frontier_v34", fig_pilot_frontier_v34)]
    # the GPU figures of the extended version, recolored only
    for name in ["fig_frontier_gpu", "fig_channels_gpu", "fig_evidence_gpu", "fig_qdet", "fig_floor"]:
        def job(rd, od, _n=name):
            out = getattr(F, _n)(rd, od)
            renamed(od, _n, _n + "_v34")
            return out
        jobs.append((name + "_v34", job))
    for name, fn in jobs:
        try:
            out = fn(run_dir, outdir)
            probs = out.get("problems") if isinstance(out, dict) else None
            print(f"{name:26s} OK  {out.get('notes', '') if isinstance(out, dict) else ''}"[:240])
            if probs:
                print("   text problems:", probs)
        except Exception as e:      # a missing data file skips one figure, never the rest
            print(f"{name:26s} SKIP {type(e).__name__}: {e}"[:240])


if __name__ == "__main__":
    main()
