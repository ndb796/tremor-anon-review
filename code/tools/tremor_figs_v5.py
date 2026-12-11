"""TREMOR paper: every data figure, rebuilt from measured results in the shared TREMOR style.

Usage
    python3 tremor_figs.py RUN_DIR OUTDIR
    python3 tremor_figs.py RUN_DIR [RUN_DIR ...] OUTDIR [--pilot PILOT_DIR] [--only fig_a,fig_b]

RUN_DIR is an unpacked result bundle of the v18 notebook (passive_*.json, coupling/, traces/,
active/, ablation/, cost.json, paper_artifacts/). The CIFAR-10 and ImageNet runs of v18.2 write
separate folders, so several RUN_DIRs may be given: files are looked up in order and ledgers are
merged. PILOT_DIR holds the CPU pilot (out/*.json and cache/stats_k32.pkl), default code/pilot.

Every figure is drawn at print size (one column = 3.33 in = 241 pt, full width = 7.0 in = 506 pt)
and saved at exactly that width (NAME.pdf for LaTeX, NAME.png at 300 dpi for review). A figure is
saved only when its text has no overlaps, nothing leaves the canvas and no text is below 6.2 pt.
A figure whose data is missing is not drawn; the reason is printed and returned.
"""
from __future__ import annotations

import glob
import json
import math
import os
import pickle
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
from tremor_style import *  # noqa: E402,F401,F403  (palette, ENTITY, apply_style, setup_axes, plot_series, QA)
import tremor_style as TS  # noqa: E402

import matplotlib as mpl  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch, Rectangle  # noqa: E402
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator  # noqa: E402

DEFAULT_PILOT = os.environ.get("TREMOR_PILOT_DIR", __import__("os").path.join(__import__("os").path.dirname(__import__("os").path.abspath(__file__)), "..", "pilot"))
MIN_FONT_PT = 6.2

# Exact ACM sigconf widths of DESIGN.md (241 pt and 506 pt). tremor_style.COL_W / TEXT_W are the
# rounded 3.33 in and 7.00 in (239.8 pt and 504 pt); these are the same widths without rounding.
COLW = 241.0 / 72.0
TEXTW = 506.0 / 72.0

# ------------------------------------------------------------------ experiment constants (v18 PLAN)
DS_ORDER = ["c10", "in"]
DS_NAME = {"c10": "CIFAR-10", "in": "ImageNet subset"}
MAIN = {"c10": "resnet20", "in": "resnet50"}
VIC_NAME = {"resnet20": "ResNet-20", "resnet56": "ResNet-56", "vgg13_bn": "VGG-13",
            "mobilenetv2_x1_0": "MobileNetV2", "resnet50": "ResNet-50", "vit_b_16": "ViT-B/16"}
BUDGET = {"c10": 5000, "in": 10000}
EPS_L2 = {"c10": 0.5, "in": 10.0}

# defenses in the order of the paper's tables, grouped by family
DET_ORDER = ["TREMOR", "Label-only", "Margin test", "Lee et al.",
             "SD", "Blacklight", "PIHA", "AdvQDet-style", "GWAD-style"]

# One marker per entity across all figures. The shared ENTITY map gives AdvQDet-style and
# Victim similarity the same marker (X), and the two meet in the frontier figures, so victim
# similarity gets the pentagon here. Colors are untouched.
MARK = {name: m for name, (_, m, _) in TS.ENTITY.items()}
MARK["Victim similarity"] = "p"
MARK["Victim similarity only"] = "p"

# readable names for the benign test categories of LOOKALIKE
CAT_NAME = {"Nat": "Natural uploads", "Reup": "Re-uploads", "Vid": "Video frames",
            "Fine": "Low-margin images", "Expl": "Explanation clients"}
CAT_ORDER = ["Nat", "Reup", "Vid", "Fine", "Expl"]


def color_of(name):
    return TS.entity(name)[0]


def label_of(name):
    return TS.entity(name)[2]


# ------------------------------------------------------------------ run folder access
class Run:
    """One or more result folders. Files are looked up in order; JSONL ledgers are merged by key."""

    def __init__(self, run_dir):
        dirs = run_dir if isinstance(run_dir, (list, tuple)) else [run_dir]
        self.dirs = [Path(d) for d in dirs if d]

    def find(self, rel):
        for d in self.dirs:
            p = d / rel
            if p.exists():
                return p
        return None

    def json(self, rel):
        p = self.find(rel)
        return None if p is None else json.load(open(p))

    def jsonl(self, rel):
        rows = {}
        for d in self.dirs:
            p = d / rel
            if not p.exists():
                continue
            for line in open(p):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                except json.JSONDecodeError:
                    continue
                rows[r.get("key", len(rows))] = r      # a later row of the same key replaces the earlier one
        rows = {k: r for k, r in rows.items() if "error" not in r}   # v4: failed runs never enter a figure
        return list(rows.values())

    def passive(self, ds, victim=None):
        return self.json(f"passive_{ds}_{victim or MAIN[ds]}.json")

    def datasets(self, rel_fmt):
        """Datasets (in paper order) for which the file rel_fmt.format(ds=...) exists."""
        return [ds for ds in DS_ORDER if self.find(rel_fmt.format(ds=ds)) is not None]


# ------------------------------------------------------------------ figure helpers
def new_fig(width, height, **kw):
    apply_style()
    mpl.rcParams["legend.labelcolor"] = INK2          # legend text in secondary ink, like axis text
    fig = plt.figure(figsize=(width, height), layout="constrained", **kw)
    fig.get_layout_engine().set(w_pad=0.03, h_pad=0.03, wspace=0.04, hspace=0.04)
    return fig


def fmt_plain(v, _pos=None):
    """0.001 -> '0.001', 1 -> '1', 2.5 -> '2.5', 5000 -> '5,000'."""
    if v == 0:
        return "0"
    if abs(v) >= 1000:
        return f"{v:,.0f}"
    if abs(v) >= 1:
        return f"{v:g}"
    return f"{v:.6f}".rstrip("0").rstrip(".")


SUP = str.maketrans("-0123456789", "⁻⁰¹²³⁴⁵⁶⁷⁸⁹")


def fmt_pow10(v, _pos=None):
    """Powers of ten as 10⁻⁶, drawn in Inter (no mathtext)."""
    if v <= 0:
        return ""
    e = math.log10(v)
    if abs(e - round(e)) > 1e-6:
        return ""
    e = int(round(e))
    if e == 0:
        return "1"
    return "10" + str(e).translate(SUP)


def pct_axis(ax, which="y", lo=0, hi=100, step=25):
    getattr(ax, f"set_{which}lim")(lo - (hi - lo) * 0.03, hi + (hi - lo) * 0.03)
    getattr(ax, f"{which}axis").set_major_locator(FixedLocator(np.arange(lo, hi + 1e-9, step)))


def style_ticks(ax, minor=False):
    ax.tick_params(which="both", colors=INK2, labelcolor=INK2)
    if not minor:
        ax.xaxis.set_minor_locator(NullLocator())
        ax.yaxis.set_minor_locator(NullLocator())


def _line_points(ln, ax):
    """Display-space points along a drawn Line2D (steps applied, densified, clipped to the axes)."""
    xy = np.asarray(ln.get_xydata(), float)
    if xy.ndim != 2 or len(xy) == 0:
        return np.zeros((0, 2)), np.zeros((0, 2))
    pts = ln.get_transform().transform(xy)
    pts = pts[np.all(np.isfinite(pts), axis=1)]
    marks = pts.copy()
    ds = ln.get_drawstyle()
    if ds and ds != "default" and len(pts) > 1:
        sx, sy = mpl.cbook.STEP_LOOKUP_MAP[ds](pts[:, 0], pts[:, 1])
        pts = np.column_stack([sx, sy])
    dense = [pts[:1]]
    for a, b in zip(pts[:-1], pts[1:]):
        n = int(max(2, np.hypot(*(b - a)) / 0.75))
        dense.append(np.linspace(a, b, n)[1:])
    dense = np.concatenate(dense) if len(pts) else pts
    if ln.get_clip_on():
        bb = ax.bbox
        keep = (dense[:, 0] >= bb.x0 - 0.5) & (dense[:, 0] <= bb.x1 + 0.5) & \
               (dense[:, 1] >= bb.y0 - 0.5) & (dense[:, 1] <= bb.y1 + 0.5)
        dense = dense[keep]
    if ln.get_linestyle() in ("None", "none", "", " ") or ln.get_linewidth() == 0:
        dense = np.zeros((0, 2))
    if ln.get_marker() in (None, "None", "none", "", " "):
        marks = np.zeros((0, 2))
    return dense, marks


def stroke_text_problems(fig, shrink=0.8):
    """Data lines or markers that run through a text run or a legend (the figqa 'stroke-text' rule).

    Gridlines are ignored. A line tagged with gid 'qa-skip' is ignored (reference rules that a
    label is meant to sit on are drawn that way only when stated in the code).
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    texts = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        try:
            bb = t.get_window_extent(r)
        except Exception:
            continue
        if bb.width > 0 and bb.height > 0:
            texts.append((t.get_text().strip().replace("\n", " "), bb))
    for lg in [a.get_legend() for a in fig.axes if a.get_legend()] + list(fig.legends):
        texts.append(("<legend>", lg.get_window_extent(r)))
    probs = []
    for ax in fig.axes:
        grid = set(ax.xaxis.get_gridlines()) | set(ax.yaxis.get_gridlines())
        for ln in ax.get_lines():
            if ln in grid or not ln.get_visible() or ln.get_gid() == "qa-skip":
                continue
            dense, marks = _line_points(ln, ax)
            rad = ln.get_markersize() / 72.0 * fig.dpi / 2.0
            for s_, bb in texts:
                x0, y0, x1, y1 = bb.x0 + shrink, bb.y0 + shrink, bb.x1 - shrink, bb.y1 - shrink
                hit = len(dense) and np.any((dense[:, 0] > x0) & (dense[:, 0] < x1) &
                                            (dense[:, 1] > y0) & (dense[:, 1] < y1))
                if not hit and len(marks):
                    hit = np.any((marks[:, 0] > x0 - rad) & (marks[:, 0] < x1 + rad) &
                                 (marks[:, 1] > y0 - rad) & (marks[:, 1] < y1 + rad))
                if hit:
                    probs.append(f"STROKE THROUGH TEXT: line '{ln.get_label()}' x '{s_}'")
        for coll in ax.collections:          # scatter markers
            if not isinstance(coll, mpl.collections.PathCollection) or coll.get_gid() == "qa-skip":
                continue
            offs = coll.get_offset_transform().transform(coll.get_offsets())
            sizes = coll.get_sizes()
            rad = (np.sqrt(sizes.max()) if len(sizes) else 4.0) / 72.0 * fig.dpi / 2.0
            for s_, bb in texts:
                if np.any((offs[:, 0] > bb.x0 - rad + shrink) & (offs[:, 0] < bb.x1 + rad - shrink) &
                          (offs[:, 1] > bb.y0 - rad + shrink) & (offs[:, 1] < bb.y1 + rad - shrink)):
                    probs.append(f"MARKER UNDER TEXT: scatter x '{s_}'")
    return probs


def text_problems(fig):
    """Overlaps and off-canvas text (shared QA), strokes through text or legends, and any text
    below the print minimum."""
    probs = list(mpl_text_overlaps(fig))
    probs += stroke_text_problems(fig)
    for t in fig.findobj(mpl.text.Text):
        if t.get_visible() and t.get_text().strip() and t.get_fontsize() < MIN_FONT_PT - 1e-6:
            probs.append(f"TOO SMALL ({t.get_fontsize():.1f} pt): '{t.get_text().strip()}'")
    return probs


def save_exact(fig, name, outdir):
    """Save NAME.pdf and NAME.png (300 dpi) at the exact figure size, after the text QA passes.

    Same outputs as tremor_style.save_fig, but without the tight bounding box, so the PDF is
    exactly 241 pt (one column) or 506 pt (full width) wide and 1 pt in the file is 1 pt on paper.
    """
    for ax in fig.axes:              # axis-off panels draw no ticks; drop their stale tick texts
        if not ax.axison:
            for axis in (ax.xaxis, ax.yaxis):
                axis.label.set_visible(False)
                for t in axis.get_majorticklabels() + axis.get_minorticklabels():
                    t.set_visible(False)
    probs = text_problems(fig)
    if probs and os.environ.get("TREMOR_FIGS_DRAFT") != "1":
        plt.close(fig)
        raise RuntimeError(f"{name}: text QA failed:\n  " + "\n  ".join(probs))
    if probs:
        print(f"[draft] {name}: " + "; ".join(probs))
    os.makedirs(outdir, exist_ok=True)
    pdf = os.path.join(outdir, f"{name}.pdf")
    png = os.path.join(outdir, f"{name}.png")
    fig.savefig(pdf)
    fig.savefig(png, dpi=300)
    w, h = fig.get_size_inches()
    plt.close(fig)
    return {"pdf": pdf, "png": png, "size_pt": (round(w * 72, 1), round(h * 72, 1))}


class Skip(Exception):
    """Raised when the data a figure needs is not in the run folder(s)."""


def ref_label(ax, x, y, text, ha="left", va="bottom", color=INK2, **kw):
    kw.setdefault("fontsize", FS_SMALL)
    return ax.text(x, y, text, ha=ha, va=va, color=color, **kw)


def rowwise(items, ncol):
    """Reorder legend items so that a matplotlib legend (filled column by column) reads by rows."""
    items = list(items)
    nrow = int(math.ceil(len(items) / ncol))
    rows = [items[i * ncol:(i + 1) * ncol] for i in range(nrow)]
    return [rows[r][c] for c in range(ncol) for r in range(nrow) if c < len(rows[r])]


def legend_below(fig, handles, labels, ncol, y=0.0, **kw):
    handles, labels = rowwise(handles, ncol), rowwise(labels, ncol)
    kw.setdefault("handlelength", 1.8)
    kw.setdefault("columnspacing", 1.4)
    kw.setdefault("handletextpad", 0.5)
    return fig.legend(handles, labels, loc="outside lower center", ncol=ncol, frameon=False,
                      fontsize=FS_SMALL, labelcolor=INK2, **kw)


def inner_legend(ax, *args, **kw):
    """A legend inside the axes on an opaque surface patch, so gridlines do not run through it."""
    kw.setdefault("handlelength", 1.6)
    kw.setdefault("borderaxespad", 0.2)
    lg = ax.legend(*args, frameon=True, facecolor=SURFACE, edgecolor="none", framealpha=1.0,
                   borderpad=0.25, **kw)
    lg.set_zorder(6)
    return lg


# thin marker shapes read lighter than filled ones at the same size; this evens them out
THIN_MARK = {"P": 1.25, "X": 1.22, "+": 1.3, "x": 1.3, "*": 1.3}


def ms_for(marker, base):
    return base * THIN_MARK.get(marker, 1.0)


def mew_for(marker):
    """White ring width: thin shapes (filled plus, filled x) keep their arms with a finer ring."""
    return 0.35 if marker in ("P", "X") else 0.8


def series_handle(name, **kw):
    color, _, _ = TS.entity(name)
    lw = kw.pop("lw", LW * (1.15 if name == "TREMOR" else 1.0))
    marker = kw.pop("marker", MARK.get(name, "o"))
    return Line2D([], [], color=color, marker=marker or None, lw=lw, ms=ms_for(marker, kw.pop("ms", MS)),
                  markeredgecolor=SURFACE, markeredgewidth=mew_for(marker), **kw)


def draw_series(ax, x, y, name, **kw):
    """tremor_style.plot_series with this module's marker map; same line, ring and z-order rules."""
    color, _, label = TS.entity(name)
    marker = kw.pop("marker", MARK.get(name, "o"))
    z = kw.pop("zorder", 4 if name == "TREMOR" else 3)
    lw = kw.pop("lw", LW * (1.15 if name == "TREMOR" else 1.0))
    return ax.plot(x, y, color=kw.pop("color", color), marker=marker or None, lw=lw,
                   ms=ms_for(marker, kw.pop("ms", MS)),
                   markeredgecolor=SURFACE, markeredgewidth=mew_for(marker), label=kw.pop("label", label),
                   zorder=z, **kw)


# ==================================================================================================
# fig_floor  (one column)  Precision floor on CIFAR-10
# ==================================================================================================
def fig_floor(run_dir, outdir):
    R = Run(run_dir)
    led = [r for r in R.jsonl("coupling/floor_ledger.jsonl") if r.get("best") is not None]
    if not led:
        raise Skip("coupling/floor_ledger.jsonl is missing or empty")
    ds = "c10"
    widths = sorted({float(r["width"]) for r in led})
    best = {w: np.array([r["best"] for r in led if float(r["width"]) == w], float) for w in widths}
    n_src = {w: len(best[w]) for w in widths}
    med = np.array([np.median(best[w]) for w in widths])
    q1 = np.array([np.percentile(best[w], 25) for w in widths])
    q3 = np.array([np.percentile(best[w], 75) for w in widths])
    ref = [r["best_adv"] for r in R.jsonl("traces/ledger.jsonl")
           if r.get("ds") == ds and r.get("victim") == MAIN[ds] and r.get("attack") == "HSJA"]
    fpr = R.json("coupling/floor_fpr.json") or {}
    fmax = []
    for w in widths:                 # worst false alarm rate over the look-alike categories
        cell = fpr.get(f"{1 - w:.6f}")
        look = [v for k, v in (cell or {}).items() if not k.startswith("NAT")]
        fmax.append(max(look) if look else np.nan)
    fmax = np.array(fmax, float)
    P = R.passive(ds)
    w_cal = 1 - float(P["dets"]["TREMOR"]["thr"]) if P else None

    fig = new_fig(COLW, 2.5)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.5, 1])
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1], sharex=ax)
    for a in (ax, bx):
        setup_axes(a)
        a.set_xscale("log")
    # success region of the attack, a quiet band
    eps = EPS_L2[ds]
    lo_y = 0.1 if not ref else min(0.1, 0.7 * float(np.median(ref)))
    hi_y = max(5.5, 1.15 * q3.max())
    ax.axhspan(lo_y, eps, color=NEUTRAL_TINT, lw=0, zorder=0)
    ref_label(ax, widths[0] * 0.93, eps * 0.66, f"attack succeeds (L₂ ≤ {fmt_plain(eps)})",
              va="top", color=INK3)
    # reference: the undefended attack
    if ref:
        r_med = float(np.median(ref))
        ax.axhline(r_med, color=NEUTRAL, lw=1.0, zorder=2)
        ref_label(ax, widths[-1] * 1.05, r_med * 1.07, "HSJA, no defense", ha="right")
    # the hero: OARS-HSJA against TREMOR
    ax.fill_between(widths, q1, q3, color=OURS, alpha=0.12, lw=0, zorder=1)
    draw_series(ax, widths, med, "TREMOR", label="OARS-HSJA vs TREMOR")
    ax.set_yscale("log")
    ax.set_ylim(lo_y, hi_y)
    yt = [t for t in [0.05, 0.1, 0.2, 0.5, 1, 2, 5, 10] if lo_y <= t <= hi_y]
    ax.yaxis.set_major_locator(FixedLocator(yt))
    ax.yaxis.set_major_formatter(FuncFormatter(fmt_plain))
    ax.set_ylabel("L₂ distance reached")
    ax.tick_params(labelbottom=False)
    style_ticks(ax)
    # lower panel: the price, false alarms on look-alike traffic at the same width
    ok = np.isfinite(fmax)
    if ok.any():
        draw_series(bx, np.array(widths)[ok], fmax[ok], "TREMOR", label="_")
    top = max(5.0, 5 * math.ceil(np.nanmax(fmax) / 5 * 1.05)) if ok.any() else 5
    bx.set_ylim(-top * 0.06, top)
    bx.yaxis.set_major_locator(FixedLocator(np.linspace(0, top, 3)))
    bx.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    bx.set_ylabel("worst look-alike\nFPR (%)")
    bx.set_xlabel("neighborhood width 1 − ρ")
    bx.xaxis.set_major_locator(FixedLocator(widths))
    bx.xaxis.set_major_formatter(FuncFormatter(fmt_plain))
    style_ticks(bx)
    bx.set_xlim(widths[0] / 1.35, widths[-1] * 1.35)
    # the calibrated width sits between the two ends
    if w_cal:
        for a in (ax, bx):
            a.axvline(w_cal, color=INK3, lw=0.8, zorder=1.5)
        ref_label(bx, w_cal * 1.08, top * 0.97, f"calibrated\nwidth {fmt_plain(round(w_cal, 4))}",
                  va="top", color=INK2)
    # one series: a direct label above its left end instead of a legend box
    ax.text(widths[0] * 0.93, hi_y * 0.93, "OARS-HSJA vs TREMOR\nmedian and interquartile band",
            ha="left", va="top", fontsize=FS_SMALL, color=INK, linespacing=1.25)
    out = save_exact(fig, "fig_floor", outdir)
    out["notes"] = (f"sources per width {sorted(set(n_src.values()))}; HSJA no-defense reference from "
                    f"{len(ref)} sources; calibrated 1-rho={w_cal}")
    return out


# ==================================================================================================
# Frontier: alarm probability of a probe batch against the boundary information it still carries
# ==================================================================================================
def frontier_table(rows, keys, basis="iso", dmax=4.0):
    """Mean cosine and mean alarm per probe radius, over the boundary points of one basis."""
    rows = [r for r in rows if r.get("basis") == basis and float(r["delta"]) <= dmax + 1e-9]
    out = []
    for d in sorted({float(r["delta"]) for r in rows}):
        rr = [r for r in rows if abs(float(r["delta"]) - d) < 1e-12]
        rec = {"delta": d, "n": len(rr), "cos": float(np.mean([r["cos"] for r in rr]))}
        for k in keys:
            vals = [r[k] for r in rr if k in r]
            if vals:
                rec[k] = float(np.mean(vals))
        out.append(rec)
    return out


def draw_frontier(ax, tab, dets, band_text=True):
    """dets: list of (data key, entity name); TREMOR is drawn last, on top."""
    peak = max(t["cos"] for t in tab)
    x = np.array([100.0 * t["cos"] / peak for t in tab])
    setup_axes(ax)
    # quiet band: the batch still carries at least half of its peak boundary information
    ax.axvspan(50, 104, color=NEUTRAL_TINT, lw=0, zorder=0)
    if band_text:
        ref_label(ax, 52, 110, "most information left", va="center", color=INK2)
    order = [d for d in dets if d[1] != "TREMOR"] + [d for d in dets if d[1] == "TREMOR"]
    for key, name in order:
        if key not in tab[0]:
            continue
        y = np.array([100.0 * t.get(key, np.nan) for t in tab])
        hero = name == "TREMOR"
        draw_series(ax, x, y, name, lw=LW * 1.15 if hero else 1.2, ms=MS if hero else 4.0,
                    label=label_of(name))
    ax.set_xlim(-3, 104)
    ax.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    ax.set_ylim(-4, 117)                      # headroom above 100 % holds the band label
    ax.yaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    style_ticks(ax)
    return x


def fig_pilot_frontier(run_dir, outdir, pilot_dir=None):
    pilot_dir = Path(pilot_dir or DEFAULT_PILOT)
    f = pilot_dir / "out" / "toy_frontier.json"
    if not f.exists():
        raise Skip(f"pilot frontier data {f} is missing")
    rows = json.load(open(f))
    dets = [("Blacklight-style", "Blacklight-style"), ("pHash (PIHA-style)", "Perceptual hash"),
            ("Indep. encoder (SD/AdvQDet-style)", "Independent encoder"),
            ("Victim sim. only", "Victim similarity"), ("TREMOR k=5", "TREMOR")]
    tab = frontier_table(rows, [k for k, _ in dets], "iso", 4.0)
    fig = new_fig(COLW, 2.35)
    ax = fig.add_subplot(1, 1, 1)
    draw_frontier(ax, tab, dets)
    ax.set_xlabel("boundary information left (% of peak)")
    ax.set_ylabel("batches that raise an alarm (%)")
    order = [dets[-1]] + dets[:-1]
    hs = [series_handle(n, lw=LW * 1.15 if n == "TREMOR" else 1.2) for _, n in order]
    legend_below(fig, hs, [label_of(n) for _, n in order], ncol=3)
    out = save_exact(fig, "fig_pilot_frontier", outdir)
    out["notes"] = f"{tab[0]['n']} boundary points per radius, radii {[t['delta'] for t in tab]}"
    return out


def fig_frontier_gpu(run_dir, outdir):
    R = Run(run_dir)
    have = R.datasets("coupling/frontier_{ds}.json")
    if not have:
        raise Skip("coupling/frontier_<ds>.json is missing for every dataset")
    dets = [("Blacklight", "Blacklight"), ("PIHA", "PIHA"), ("AdvQDet-style", "AdvQDet-style"),
            ("Victim similarity only", "Victim similarity"), ("TREMOR", "TREMOR")]
    fig = new_fig(TEXTW, 2.25)
    axes = fig.subplots(1, len(DS_ORDER), sharey=True)
    notes = []
    for ax, ds in zip(axes, DS_ORDER):
        if ds not in have:
            pending_panel(ax, ds)
            continue
        rows = R.json(f"coupling/frontier_{ds}.json")
        tab = frontier_table(rows, [k for k, _ in dets], "iso", 4.0)
        draw_frontier(ax, tab, dets, band_text=(ds == have[0]))
        ax.set_title(f"{DS_NAME[ds]} · {VIC_NAME[MAIN[ds]]}")
        ax.set_xlabel("boundary information left (% of peak)")
        notes.append(f"{ds}: {tab[0]['n']} boundary points per radius")
    axes[0].set_ylabel("batches that raise an alarm (%)")
    order = [dets[-1]] + dets[:-1]
    hs = [series_handle(n, lw=LW * 1.15 if n == "TREMOR" else 1.2) for _, n in order]
    legend_below(fig, hs, [label_of(n) for _, n in order], ncol=5)
    out = save_exact(fig, "fig_frontier_gpu", outdir)
    out["notes"] = "; ".join(notes) + ("" if len(have) == len(DS_ORDER) else
                                       f"; pending: {[d for d in DS_ORDER if d not in have]}")
    return out


def pilot_file(*parts):
    p = Path(DEFAULT_PILOT).joinpath(*parts)
    if not p.exists():
        raise Skip(f"pilot data {p} is missing")
    return p


# ==================================================================================================
# fig_pilot_price  (one column)  Detection rate and attack outcome under growing evasion noise
# ==================================================================================================
PRICE_SHOW_PHASH = False   # the perceptual hash never meets the 0.5 % target, so it has no
                           # detection rate at matched calibration (Finding 4); set True to add it


def fig_pilot_price(run_dir, outdir):
    R = json.load(open(pilot_file("out", "toy_passive_results.json")))
    OP = R["lookalike@0.005"]
    levels = [("hsja_plain", 0.0), ("hsja_coarse0.03", 0.03), ("hsja_coarse0.1", 0.1),
              ("hsja_coarse0.3", 0.3), ("hsja_coarse0.5", 0.5), ("hsja_coarse1.5", 1.5),
              ("hsja_coarse3.0", 3.0)]
    levels = [(a, c) for a, c in levels if a in OP["TREMOR k=5"]["attacks"]]
    dets = [("Blacklight-style", "Blacklight-style"), ("Indep. encoder (SD/AdvQDet-style)", "Independent encoder"),
            ("Victim sim. only", "Victim similarity"), ("TREMOR k=5", "TREMOR")]
    if PRICE_SHOW_PHASH:
        dets.insert(1, ("pHash (PIHA-style)", "Perceptual hash"))
    X0 = 0.012                                    # where "no noise" sits on the log axis
    xs = np.array([c if c > 0 else X0 for _, c in levels])
    det = {n: 100 * np.array([OP[k]["attacks"][a]["det"] for a, _ in levels]) for k, n in dets}
    tre = OP["TREMOR k=5"]["attacks"]
    s05 = 100 * np.array([tre[a]["succ05"] for a, _ in levels])
    s10 = 100 * np.array([tre[a].get("succ10", np.nan) for a, _ in levels])

    fig = new_fig(COLW, 2.6)
    gs = fig.add_gridspec(2, 1, height_ratios=[1.35, 1])
    ax = fig.add_subplot(gs[0])
    bx = fig.add_subplot(gs[1], sharex=ax)
    # noise levels at which every similarity detector is blind while the attack still succeeds
    sims = [n for _, n in dets if n != "TREMOR"]
    blind = [i for i in range(len(levels)) if max(det[n][i] for n in sims) <= 10 and s05[i] > 0]
    for a in (ax, bx):
        setup_axes(a)
        a.set_xscale("log")
        if blind:
            a.axvspan(xs[blind[0]] / 1.18, xs[blind[-1]] * 1.18, color=NEUTRAL_TINT, lw=0, zorder=0)
    for _, n in [d for d in dets if d[1] != "TREMOR"] + [d for d in dets if d[1] == "TREMOR"]:
        draw_series(ax, xs, det[n], n, lw=LW * 1.15 if n == "TREMOR" else 1.2,
                    ms=MS if n == "TREMOR" else 4.0)
    ax.set_ylim(-5, 122)
    ax.yaxis.set_major_locator(FixedLocator([0, 50, 100]))
    ax.set_ylabel("runs detected (%)")
    ax.tick_params(labelbottom=False)
    if blind:
        xm = math.sqrt(xs[blind[0]] * xs[blind[-1]])
        ref_label(ax, xm, 112, "evaded, attack still works", ha="center", va="center", color=INK2)
    # the same attack without any defense
    bx.plot(xs, s10, color=NEUTRAL, lw=1.2, marker="s", ms=4.0, markeredgecolor=SURFACE,
            markeredgewidth=0.8, label="success at L₂ ≤ 1", zorder=3)
    bx.plot(xs, s05, color=INK2, lw=1.2, marker="o", ms=4.0, markeredgecolor=SURFACE,
            markeredgewidth=0.8, label="success at L₂ ≤ 0.5", zorder=3)
    bx.set_ylim(-8, 108)
    bx.yaxis.set_major_locator(FixedLocator([0, 50, 100]))
    bx.set_ylabel("attack success,\nno defense (%)")
    bx.set_xlabel("evasion noise added to every query (L₂ norm)")
    ticks = [X0, 0.03, 0.1, 0.3, 1, 3]
    bx.xaxis.set_major_locator(FixedLocator(ticks))
    bx.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: "none" if abs(v - X0) < 1e-9 else fmt_plain(v)))
    bx.set_xlim(X0 / 1.45, xs[-1] * 1.45)
    for a in (ax, bx):
        style_ticks(a)
    inner_legend(bx, loc="lower left")
    order = [dets[-1]] + dets[:-1]
    hs = [series_handle(n, lw=LW * 1.15 if n == "TREMOR" else 1.2) for _, n in order]
    legend_below(fig, hs, [label_of(n) for _, n in order], ncol=2)
    out = save_exact(fig, "fig_pilot_price", outdir)
    out["notes"] = f"noise levels {[c for _, c in levels]}; blind window {[levels[i][1] for i in blind]}"
    return out


# ==================================================================================================
# Evidence per alarm at the same neighborhood width (pilot channels, left; GPU channels)
# ==================================================================================================
CHANGE_LBL = "change test (a nearby query got a different label)"
SIM_LBL = "similarity test (a nearby query exists)"


def draw_channel_panel(ax, widths, S, W, w_cal, title):
    """One benign category: evidence per alarm of the change test (TREMOR, vermillion) and of the
    similarity test (blue) at the same width; the shaded gap is what the label condition adds."""
    setup_axes(ax)
    ax.set_xscale("log")
    S, W = np.asarray(S, float), np.asarray(W, float)
    ax.fill_between(widths, S, W, where=W >= S, color=OURS, alpha=0.12, lw=0, zorder=1,
                    interpolate=True)
    ax.plot(widths, S, color=SIM, lw=1.2, zorder=3, label="similarity")
    ax.plot(widths, W, color=OURS, lw=LW * 1.15, zorder=4, label="change")
    if w_cal:
        ax.axvline(w_cal, color=INK3, lw=0.8, zorder=2)
    ax.set_title(title, fontsize=FS_TITLE, pad=3)
    ax.xaxis.set_major_locator(FixedLocator([1e-6, 1e-4, 1e-2]))
    ax.xaxis.set_major_formatter(FuncFormatter(fmt_pow10))
    style_ticks(ax)


def channel_legend_items(w_cal_text="calibrated width of TREMOR"):
    hs = [Line2D([], [], color=OURS, lw=LW * 1.15), Line2D([], [], color=SIM, lw=1.2),
          Patch(color=OURS, alpha=0.12, lw=0), Line2D([], [], color=INK3, lw=0.8)]
    ls = [CHANGE_LBL, SIM_LBL, "evidence that the label condition adds", w_cal_text]
    return hs, ls


def fig_pilot_channels(run_dir, outdir):
    C = json.load(open(pilot_file("out", "pilot_curves.json")))
    sw = C["same_width"]
    widths = np.array(sw["width"], float)
    w_cal = 1.0 - float(C["rho"])
    ymax = max(max(max(sw["S"][c]), max(sw["W"][c])) for c in CAT_ORDER)

    fig = new_fig(TEXTW, 2.75)
    left, right = fig.subfigures(1, 2, width_ratios=[1.8, 1.1], wspace=0.02)
    axs = left.subplots(2, 3, sharex=True, sharey=True)
    for i, c in enumerate(CAT_ORDER):
        ax = axs.flat[i]
        draw_channel_panel(ax, widths, sw["S"][c], sw["W"][c], w_cal, CAT_NAME[c])
        ax.set_ylim(-0.6, math.ceil(ymax / 4) * 4 + 0.8)
        ax.yaxis.set_major_locator(FixedLocator(np.arange(0, ymax + 4, 4)))
        if i == 2:
            ax.tick_params(labelbottom=True)
    lg = axs.flat[5]
    lg.set_axis_off()
    hs, ls = channel_legend_items()
    lg.legend(hs, ["change test", "similarity test", "added by labels", "calibrated width"],
              loc="center left", frameon=False, handlelength=1.6, borderaxespad=0.0,
              labelcolor=INK2)
    left.supylabel("evidence per alarm (bits)", fontsize=FS, color=INK2)
    left.supxlabel("neighborhood width 1 − ρ in the victim sketch", fontsize=FS, color=INK2)
    left.suptitle("Same neighborhood, plain attacks", fontsize=FS_TITLE, fontweight="semibold",
                  x=0.02, ha="left", color=INK)

    # right: the attacker adds noise of norm 0.3; attack firing rate against the worst benign rate
    ax = right.subplots(1, 1)
    setup_axes(ax)
    roc = C["roc"]
    j = roc["cols"].index("noise 0.3")
    tests = [("Pixel similarity", "Blacklight-style"), ("Victim similarity", "Victim similarity"),
             ("Boundary proximity", "Margin test"), ("Label change", "TREMOR")]
    SHOW = {"Label change": "Witness detector", "Boundary proximity": "Margin test", "Pixel similarity": "Pixel similarity",
            "Victim similarity": "Victim similarity"}
    xlo = 1e-2          # percent
    for lab, ent in tests:
        rows = np.array(roc["tests"][lab], float)
        x = np.maximum(100 * rows[:, 1], xlo)
        y = 100 * rows[:, j]
        o = np.lexsort((y, x))
        x, y = x[o], y[o]
        y = np.maximum.accumulate(y)
        hero = ent == "TREMOR"
        color = color_of(ent)
        ax.plot(x, y, color=color, lw=LW * 1.15 if hero else 1.2, drawstyle="steps-post",
                zorder=4 if hero else 3)
        # identity markers where the curve first reaches 25, 50 and 75 % of attack queries
        mi = [int(np.argmax(y >= q)) for q in (25, 50, 75) if (y >= q).any()]
        ax.plot(x[mi], y[mi], ls="none", marker=MARK[ent], ms=ms_for(MARK[ent], MS if hero else 4.0), color=color,
                markeredgecolor=SURFACE, markeredgewidth=mew_for(MARK[ent]), zorder=5 if hero else 3.5)
    ax.axvline(5, color=INK3, lw=0.8, zorder=2)
    ref_label(ax, 5 * 0.88, 104, "5%", ha="right", va="center", color=INK2)
    ax.set_xscale("log")
    ax.set_xlim(xlo / 1.3, 130)
    ax.xaxis.set_major_locator(FixedLocator([0.01, 0.1, 1, 10, 100]))
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _p: fmt_plain(v) + "%"))
    ax.set_ylim(-4, 110)
    ax.yaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    ax.set_xlabel("worst benign firing rate")
    ax.set_ylabel("attack queries flagged (%)")
    ax.set_title("Attacker adds noise of L₂ norm 0.3", fontsize=FS_TITLE, loc="left")
    style_ticks(ax)
    hs = [Line2D([], [], color=color_of(e), lw=LW * 1.15 if e == "TREMOR" else 1.2, marker=MARK[e],
                 ms=ms_for(MARK[e], MS if e == "TREMOR" else 4.0), markeredgecolor=SURFACE,
                 markeredgewidth=mew_for(MARK[e]))
          for _, e in tests[::-1]]
    # the region left of 1 % holds no curve above 5 %: the legend goes there
    inner_legend(ax, hs, [SHOW.get(lab, lab) for lab, _ in tests[::-1]], loc="center left", bbox_to_anchor=(0.0, 0.47),
                 handlelength=1.2, handletextpad=0.4)
    out = save_exact(fig, "fig_pilot_channels", outdir)
    at = C.get("at_rho", {})
    out["notes"] = (f"calibrated 1-rho={w_cal:.4f}; attack W|S at rho={at.get('attack_W_given_S', float('nan')):.4f}")
    return out


def channels_from_run(R, ds):
    """The notebook's channel_curves() output, channels_<ds>.json (not in the v18 result bundle)."""
    C = R.json(f"channels_{ds}.json")
    if C is None:
        return None
    w = list(C["width"])
    S, W = C["S"], C["W"]
    # the notebook appends the calibrated width as a 41st point; the curves are the first 40
    if len(w) == len(next(iter(S.values()))) and len(w) > 2 and w[-1] < w[-2]:
        w, S, W = w[:-1], {k: v[:-1] for k, v in S.items()}, {k: v[:-1] for k, v in W.items()}
    return {"width": np.array(w, float), "S": S, "W": W, "rho": float(C["rho"])}


def fig_channels_gpu(run_dir, outdir):
    R = Run(run_dir)
    have = [ds for ds in DS_ORDER if R.find(f"channels_{ds}.json")]
    if not have:
        raise Skip("channels_<ds>.json is not in the run folder: the notebook writes it to OUT "
                   "(channel_curves) but the v18 result bundle does not include it")
    data = {ds: channels_from_run(R, ds) for ds in have}
    nrow = len(have)                       # rows only for the datasets in the run folder(s)
    fig = new_fig(TEXTW, 0.62 + 1.3 * nrow)
    axs = fig.subplots(nrow, len(CAT_ORDER), sharex=True, sharey=True, squeeze=False)
    ymax = max(max(max(d["S"][c]), max(d["W"][c])) for d in data.values() for c in CAT_ORDER)
    for r, ds in enumerate(have):
        d = data[ds]
        for c, ax in zip(CAT_ORDER, axs[r]):
            draw_channel_panel(ax, d["width"], d["S"][c], d["W"][c], 1 - d["rho"],
                               CAT_NAME[c] if r == 0 else "")
            ax.set_ylim(-0.8, math.ceil(ymax / 5) * 5 + 1)
            ax.yaxis.set_major_locator(FixedLocator(np.arange(0, ymax + 5, 5)))
        axs[r][0].set_ylabel(f"{DS_NAME[ds]}\nbits per alarm")
    # x label on the middle panel of the bottom row (a figure-level label would meet the legend)
    axs[nrow - 1][len(CAT_ORDER) // 2].set_xlabel("neighborhood width 1 − ρ in the victim sketch")
    hs, ls = channel_legend_items()
    legend_below(fig, hs, ["change test", "similarity test", "evidence added by labels",
                           "calibrated width of TREMOR"], ncol=4)
    out = save_exact(fig, "fig_channels_gpu", outdir)
    miss = [d for d in DS_ORDER if d not in have]
    out["notes"] = f"datasets {have}" + (f"; not in the run folder(s): {miss}" if miss else "")
    return out


# ==================================================================================================
# Evidence distributions: largest cosine to a stored query, and the fifth witness cosine
# ==================================================================================================
_PILOT_STATS = {}


def pilot_stats():
    """The pilot's per-query statistics (cache/stats_k32.pkl): loaded once, 125 MB."""
    if "ST" not in _PILOT_STATS:
        _PILOT_STATS["ST"] = pickle.load(open(pilot_file("cache", "stats_k32.pkl"), "rb"))
    return _PILOT_STATS["ST"]


EV_LO, EV_HI = 1e-6, 1.0          # log range of 1 - cosine; below EV_LO counts as a near duplicate
EV_ZERO_X, EV_NONE_X = 10 ** -6.8, 10 ** 0.8
EV_EDGES = np.logspace(-6, 0, 6 * 3 + 1)


def ev_hist(cos):
    """Share of queries (%) per bin of 1 - cosine: [near duplicate, log bins..., none]."""
    cos = np.asarray(cos, float)
    none = cos < -1.5                          # the notebooks store -1e9 when there is no neighbor
    d = np.clip(1.0 - cos[~none], 0.0, None)
    n = max(1, len(cos))
    zero = np.sum(d < EV_LO)
    mid, _ = np.histogram(np.clip(d[d >= EV_LO], EV_LO, EV_HI * 0.999999), EV_EDGES)
    return 100.0 * zero / n, 100.0 * mid / n, 100.0 * none.sum() / n


def draw_evidence_panel(ax, ben, atk, title, show_none, ytop):
    """ben/atk: cosine arrays; share of queries per bin of 1 - cosine (log), plus a near-duplicate
    bin on the left and, for witnesses, a 'none' bin on the right."""
    setup_axes(ax)
    ax.set_xscale("log")
    for arr, is_atk in ((ben, False), (atk, True)):
        z, mid, none = ev_hist(arr)
        edges = list(EV_EDGES)
        pieces = [(mid, edges)]
        if z > 0:
            pieces.append(([z], [EV_ZERO_X / 10 ** 0.18, EV_ZERO_X * 10 ** 0.18]))
        if show_none and none > 0:
            pieces.append(([none], [EV_NONE_X / 10 ** 0.18, EV_NONE_X * 10 ** 0.18]))
        for vals, e in pieces:
            if is_atk:
                ax.stairs(vals, e, fill=True, color=OURS, alpha=0.14, lw=0, zorder=3)
                ax.stairs(vals, e, color=OURS, lw=1.2, zorder=4, baseline=0)
            else:
                ax.stairs(vals, e, fill=True, color=NEUTRAL, alpha=0.40, lw=0, zorder=2)
    ax.set_ylim(0, ytop)
    ax.yaxis.set_major_locator(FixedLocator([0, 50, 100] if ytop >= 100 else np.linspace(0, ytop, 3)))
    ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _p: f"{v:g}"))
    ax.set_title(title, fontsize=FS_TITLE, pad=3)
    style_ticks(ax)


def evidence_xaxis(ax, show_none=True):
    ticks = [EV_ZERO_X, 1e-6, 1e-4, 1e-2, 1] + ([EV_NONE_X] if show_none else [])
    ax.xaxis.set_major_locator(FixedLocator(ticks))

    def f(v, _p):
        lv = math.log10(v)
        if abs(lv - math.log10(EV_ZERO_X)) < 1e-6:
            return "≈0"
        if abs(lv - math.log10(EV_NONE_X)) < 1e-6:
            return "none"
        return fmt_pow10(v)
    ax.xaxis.set_major_formatter(FuncFormatter(f))
    ax.set_xlim(EV_ZERO_X / 10 ** 0.45, EV_NONE_X * 10 ** 0.45)


def evidence_thresholds(axes, w_vsim, w_tremor, ytop):
    """Vertical rules at the calibrated widths, through every panel; labels in the top panel.
    v4: the labels first point toward each other (between the two rules). If they would touch, they point
    away from each other, as long as the left one stays clear of the near-duplicate bar. Otherwise the
    TREMOR label moves down. Placement is checked on the drawn canvas."""
    for ax in axes:
        for w in (w_vsim, w_tremor):
            ax.axvline(w, color=INK3, lw=0.8, zorder=1.5)
    ax = axes[0]; fig = ax.figure
    layouts = [((w_vsim * 1.3, "left", 0.97), (w_tremor / 1.3, "right", 0.97)),
               ((w_vsim / 1.3, "right", 0.97), (w_tremor * 1.3, "left", 0.97)),
               ((w_vsim * 1.3, "left", 0.97), (w_tremor * 1.3, "left", 0.55))]
    for (xv, hv, yv), (xt, ht, yt) in layouts:
        a = ref_label(ax, xv, ytop * yv, "victim-similarity\nthreshold", ha=hv, va="top", color=INK2)
        b = ref_label(ax, xt, ytop * yt, "TREMOR\nwidth", ha=ht, va="top", color=INK2)
        fig.canvas.draw(); r = fig.canvas.get_renderer()
        ba, bb = a.get_window_extent(r), b.get_window_extent(r)
        inv = ax.transData.inverted()
        xa0 = inv.transform([[ba.x0, ba.y0]])[0, 0]; xb1 = inv.transform([[bb.x1, bb.y0]])[0, 0]
        ax_bb = ax.get_window_extent(r)
        clear = (not ba.overlaps(bb) and xa0 > EV_ZERO_X * 10 ** 0.3 and ba.x0 >= ax_bb.x0 and bb.x1 <= ax_bb.x1
                 and xb1 < EV_NONE_X / 10 ** 0.3)
        if clear:
            return
        a.remove(); b.remove()
    ref_label(ax, w_vsim * 1.3, ytop * 0.97, "victim-similarity\nthreshold", ha="left", va="top", color=INK2)
    ref_label(ax, w_tremor * 1.3, ytop * 0.55, "TREMOR\nwidth", ha="left", va="top", color=INK2)


def evidence_legend_items():
    return ([Patch(color=NEUTRAL, alpha=0.40, lw=0),
             (Patch(color=OURS, alpha=0.14, lw=0), Line2D([], [], color=OURS, lw=1.2))],
            ["benign look-alikes", "attack queries"])


def evidence_ytop(arrays):
    m = max(max(ev_hist(a)[0], ev_hist(a)[1].max(), ev_hist(a)[2]) for a in arrays)
    return 105.0 if m > 72 else 25 * math.ceil(1.04 * m / 25)


def fig_pilot_evidence(run_dir, outdir):
    ST = pilot_stats()
    R = json.load(open(pilot_file("out", "toy_passive_results.json")))
    OP = R["lookalike@0.005"]
    look = ["B2_test", "B3_test", "B4_test"]                 # re-uploads, video frames, low margin
    ben_sim = np.concatenate([ST["benign"][k]["vsim"][:, 0] for k in look])
    ben_wit = np.concatenate([ST["benign"][k]["tremor_inf"][:, 4] for k in look])
    akeys = [k for k in ST["attack"] if k[0] in ("hsja_plain", "boundary_plain")]
    atk_sim = np.concatenate([ST["attack"][k]["vsim"][:, 0] for k in akeys])
    atk_wit = np.concatenate([ST["attack"][k]["tremor_inf"][:, 4] for k in akeys])
    thr_v, thr_t = float(OP["Victim sim. only"]["thr"]), float(OP["TREMOR k=5"]["thr"])
    ytop = evidence_ytop([ben_sim, ben_wit, atk_sim, atk_wit])
    fig = new_fig(COLW, 2.6)
    ax, bx = fig.subplots(2, 1, sharex=True, sharey=True)
    draw_evidence_panel(ax, ben_sim, atk_sim, "Largest cosine to a stored query", False, ytop)
    draw_evidence_panel(bx, ben_wit, atk_wit, "Fifth witness, a stored query with another label", True, ytop)
    evidence_xaxis(bx, show_none=True)
    evidence_thresholds([ax, bx], 1 - thr_v, 1 - thr_t, ytop)
    fig.supylabel("queries (%)", fontsize=FS, color=INK2)
    bx.set_xlabel("1 − cosine in the victim's representation")
    hs, ls = evidence_legend_items()
    legend_below(fig, hs, ls, ncol=2)
    out = save_exact(fig, "fig_pilot_evidence", outdir)
    out["notes"] = (f"benign n={len(ben_sim)}, attack n={len(atk_sim)}; at the TREMOR width: similarity fires on "
                    f"benign {100 * np.mean(ben_sim >= thr_t):.1f}% / attack {100 * np.mean(atk_sim >= thr_t):.1f}%, "
                    f"witness on benign {100 * np.mean(ben_wit >= thr_t):.1f}% / attack {100 * np.mean(atk_wit >= thr_t):.1f}%")
    return out


def fig_evidence_gpu(run_dir, outdir):
    """Reads evidence_<ds>.npz: arrays sim_<CAT>, wit_<CAT> (largest cosine to an earlier query, fifth
    largest cosine among earlier queries with another label, -1e9 when absent) for CAT in REUP VID FINE
    and HSJA, and the scalars thr_vsim and thr_tremor (calibrated thresholds)."""
    R = Run(run_dir)
    have = [ds for ds in DS_ORDER if R.find(f"evidence_{ds}.npz")]
    if not have:
        raise Skip("evidence_<ds>.npz is not in the run folder: the v18 notebook draws these "
                   "histograms from per-query signatures (benign/*.npz, traces/*.npz) and exports no data")
    look = ["REUP", "VID", "FINE"]
    data = {}
    for ds in have:
        Z = np.load(R.find(f"evidence_{ds}.npz"))
        data[ds] = dict(bs=np.concatenate([Z[f"sim_{c}"] for c in look]), as_=Z["sim_HSJA"],
                        bw=np.concatenate([Z[f"wit_{c}"] for c in look]), aw=Z["wit_HSJA"],
                        tv=float(Z["thr_vsim"]), tt=float(Z["thr_tremor"]))
    ytop = evidence_ytop([a for d in data.values() for a in (d["bs"], d["as_"], d["bw"], d["aw"])])
    fig = new_fig(TEXTW, 2.6)
    cols = fig.subfigures(1, len(DS_ORDER), wspace=0.03)
    for col, ds in zip(cols, DS_ORDER):
        if ds not in data:
            ax = col.subplots(1, 1)
            pending_panel(ax, ds)
            continue
        d = data[ds]
        ax, bx = col.subplots(2, 1, sharex=True, sharey=True)
        draw_evidence_panel(ax, d["bs"], d["as_"], "Largest cosine to an earlier query", False, ytop)
        draw_evidence_panel(bx, d["bw"], d["aw"], "Fifth witness, an earlier query with another label", True, ytop)
        evidence_xaxis(bx, show_none=True)
        evidence_thresholds([ax, bx], 1 - d["tv"], 1 - d["tt"], ytop)
        col.suptitle(f"{DS_NAME[ds]} · {VIC_NAME[MAIN[ds]]}", fontsize=FS_TITLE, fontweight="semibold",
                     x=0.02, ha="left", color=INK)
        col.supylabel("queries (%)", fontsize=FS, color=INK2)
        bx.set_xlabel("1 − cosine in the victim's representation")
    hs, ls = evidence_legend_items()
    legend_below(fig, hs, ["benign look-alikes", "HSJA queries"], ncol=2)
    out = save_exact(fig, "fig_evidence_gpu", outdir)
    out["notes"] = f"datasets {have}"
    return out


# ==================================================================================================
# fig_pilot_witness  (full width)  Witness counts along attack runs, and per traffic category
# ==================================================================================================
def fig_pilot_witness(run_dir, outdir):
    ST = pilot_stats()
    R = json.load(open(pilot_file("out", "toy_passive_results.json")))
    rho = float(R["lookalike@0.005"]["TREMOR k=5"]["thr"])
    K, NQ = 5, 400
    fig = new_fig(TEXTW, 2.35)
    left, right = fig.subfigures(1, 2, width_ratios=[1.62, 1.0], wspace=0.03)
    axs = left.subplots(2, 1, sharex=True, sharey=True)
    runs = [("hsja_plain", "HSJA"), ("boundary_plain", "Boundary Attack")]
    cap = ST["attack"][(runs[0][0], 0)]["tremor_inf"].shape[1]
    for ax, (key, name) in zip(axs, runs):
        setup_axes(ax)
        w = (ST["attack"][(key, 0)]["tremor_inf"] >= rho).sum(1)[:NQ]
        q = np.arange(1, len(w) + 1)
        ax.axhline(K, color=INK3, lw=0.8, zorder=2)
        ax.plot(q, w, color=OURS, lw=1.1, drawstyle="steps-mid", zorder=4)
        ax.set_ylim(-1.5, cap + 2)
        ax.yaxis.set_major_locator(FixedLocator([0, K, cap]))
        first = int(np.argmax(w >= K)) + 1 if (w >= K).any() else None
        ttl = f"{name}, one run" + (f", first alarm (k = {K}) at query {first}" if first else "")
        ax.set_title(ttl, fontsize=FS_TITLE, pad=3)
        if first:
            ax.plot([first], [w[first - 1]], ls="none", marker="o", ms=MS, color=OURS,
                    markeredgecolor=SURFACE, markeredgewidth=0.8, zorder=5)
        style_ticks(ax)
    axs[1].set_xlabel("query index within the attack")
    axs[1].set_xlim(0, NQ + 4)
    left.supylabel(f"witnesses |W(x)|, capped at {cap}", fontsize=FS, color=INK2)

    # right: share of queries with at least one and at least k witnesses
    bx = right.subplots(1, 1)
    setup_axes(bx, xgrid=True, ygrid=False)
    cats = [("B1_test", "Natural uploads"), ("B2_test", "Re-uploads"), ("B3_test", "Video frames"),
            ("B4_test", "Low-margin images"), ("B5_test", "Explanation clients")]
    vals = []
    for k, n in cats:
        w = (ST["benign"][k]["tremor_inf"] >= rho).sum(1)
        vals.append((n, 100 * np.mean(w >= 1), 100 * np.mean(w >= K)))
    aw = np.concatenate([(ST["attack"][key]["tremor_inf"] >= rho).sum(1) for key in ST["attack"]
                         if key[0] in ("hsja_plain", "boundary_plain")])
    vals.append(("Attack queries", 100 * np.mean(aw >= 1), 100 * np.mean(aw >= K)))
    y = np.arange(len(vals))[::-1].astype(float)
    h = 0.34
    bx.barh(y + h / 2 + 0.02, [v[1] for v in vals], height=h, color=NEUTRAL, alpha=0.55, lw=0,
            label="at least one witness")
    bx.barh(y - h / 2 - 0.02, [v[2] for v in vals], height=h, color=OURS, lw=0,
            label=f"at least {K} witnesses (alarm)")
    for yi, v in zip(y, vals):          # label the alarm bars only
        val = v[2]
        txt = f"{val:.1f}" if 0 < val < 99.95 else f"{val:.0f}"
        bx.text(val + 1.5, yi - h / 2 - 0.02, txt, va="center", ha="left", fontsize=FS_SMALL, color=INK2)
    bx.set_yticks(y)
    bx.set_yticklabels([v[0] for v in vals])
    bx.tick_params(axis="y", length=0)
    bx.set_xlim(0, 112)
    bx.xaxis.set_major_locator(FixedLocator([0, 25, 50, 75, 100]))
    bx.set_xlabel("queries (%)")
    bx.set_title("Queries with witnesses", fontsize=FS_TITLE, pad=3, loc="left")
    inner_legend(bx, loc="upper right", handlelength=1.0)
    style_ticks(bx)
    out = save_exact(fig, "fig_pilot_witness", outdir)
    out["notes"] = "; ".join(f"{n}: >=1 {a:.1f}%, >={K} {b:.1f}%" for n, a, b in vals)
    return out


# ==================================================================================================
# fig_qdet  (full width)  When each detector raises its first alarm, every standard attack run
# ==================================================================================================
def first_alarms(P, det):
    """First-alarm queries of the detected runs, the number of runs, and the 90 % point (None when
    fewer than 90 % of runs are detected), as passive_summary() in the notebook computes it."""
    R = P["dets"].get(det)
    if R is None:
        return None
    qs = sorted(float(q) for r in R["attacks"].values() for q in r.get("qs", []))
    n = sum(int(r["n"]) for r in R["attacks"].values())
    need = int(math.ceil(0.9 * n))
    q90 = qs[need - 1] if n and need <= len(qs) else None
    return np.array(qs), n, q90


def place_row_label(ax, text, y, lo, hi, xmin, xmax):
    """Put a label on a dot row, right of the dots if it fits before xmax, else left of them if it
    fits after xmin, else nowhere. Works on log x axes; widths are measured after a draw."""
    fig = ax.figure
    for side in ("right", "left"):
        x = hi * 1.3 if side == "right" else lo / 1.3
        t = ax.text(x, y, text, ha="left" if side == "right" else "right", va="center",
                    fontsize=FS_SMALL, color=INK, zorder=6,
                    bbox=dict(boxstyle="square,pad=0.12", fc=OURS_TINT, ec="none"))
        fig.canvas.draw()
        bb = t.get_window_extent(fig.canvas.get_renderer())
        x0, x1 = ax.transData.inverted().transform([[bb.x0, 0], [bb.x1, 0]])[:, 0]
        if (side == "right" and x1 < xmax / 1.15) or (side == "left" and x0 > xmin * 1.1):
            return t
        t.remove()
    return None


def fig_qdet(run_dir, outdir):
    R = Run(run_dir)
    have = [ds for ds in DS_ORDER if R.passive(ds) is not None]
    if not have:
        raise Skip("passive_<ds>_<main victim>.json is missing for every dataset")
    dets = [d for d in DET_ORDER]
    fig = new_fig(TEXTW, 2.45)
    axs = fig.subplots(1, len(DS_ORDER), sharey=True)
    # rows from the top, with a small gap between families
    fam = {"TREMOR": 0, "Label-only": 1, "Margin test": 1, "Lee et al.": 2}
    ypos, y = {}, 0.0
    prev = None
    for d in dets:
        f = fam.get(d, 3)
        if prev is not None and f != prev:
            y += 0.45
        ypos[d] = y
        y += 1.0
        prev = f
    notes = []
    for ax, ds in zip(axs, DS_ORDER):
        if ds not in have:
            pending_panel(ax, ds)
            continue
        P = R.passive(ds)
        B = BUDGET[ds]
        miss_x = B * 6.0        # v4: far enough right that "missed" never touches the budget tick label
        setup_axes(ax, xgrid=True, ygrid=False)
        ax.set_xscale("log")
        ax.set_xlim(0.7, B * 1.6)
        ax.axhspan(ypos["TREMOR"] - 0.5, ypos["TREMOR"] + 0.5, color=OURS_TINT, lw=0, zorder=0)
        ax.axvline(B, color=NEUTRAL, lw=1.0, zorder=1)
        # v4: the final x range is fixed before any label is placed, so label widths are measured on it
        any_miss = any((lambda r: r is not None and r[1] > len(r[0]))(first_alarms(P, d)) for d in dets)
        ax.set_xlim(0.7, (miss_x if any_miss else B) * 1.6)
        for d in dets:
            res = first_alarms(P, d)
            if res is None:
                continue
            qs, n, q90 = res
            color = color_of(d)
            k = np.arange(len(qs))
            jit = ((k * 0.6180339887) % 1.0 - 0.5) * 0.56
            ax.scatter(qs, ypos[d] + jit, s=9 if d == "TREMOR" else 7, color=color, alpha=0.75,
                       linewidths=0.4, edgecolors=SURFACE, zorder=3)
            if n > len(qs):                                  # runs never detected within the budget
                km = np.arange(n - len(qs))
                ax.scatter(np.full(len(km), miss_x), ypos[d] + ((km * 0.618) % 1 - 0.5) * 0.56, s=7,
                           facecolors="none", edgecolors=color, linewidths=0.7, zorder=3)
            if q90 is not None:
                ax.plot([q90, q90], [ypos[d] - 0.38, ypos[d] + 0.38], color=INK, lw=1.2,
                        solid_capstyle="butt", zorder=4)
            if d == "TREMOR":
                notes.append(f"{ds}: TREMOR median {np.median(qs):.0f}, 90% within {q90}, {len(qs)}/{n} runs")
                if q90 is not None:
                    place_row_label(ax, f"90% by query {q90:,.0f}", ypos[d], qs.min(), qs.max(), 0.9, B)
        ticks = [1, 10, 100, 1000, B]
        if any_miss:
            ticks.append(miss_x)
        ax.xaxis.set_major_locator(FixedLocator(ticks))
        ax.xaxis.set_major_formatter(FuncFormatter(
            lambda v, _p, mx=miss_x: "missed" if abs(v - mx) < 1e-6 else fmt_plain(v)))
        ax.set_xlim(0.7, (miss_x if any_miss else B) * 1.6)
        ax.set_xlabel("queries before the first alarm")
        ax.set_title(f"{DS_NAME[ds]} · {VIC_NAME[MAIN[ds]]}, budget {B:,} queries")
        style_ticks(ax)
    axs[0].set_yticks([ypos[d] for d in dets])
    axs[0].set_yticklabels([label_of(d) for d in dets])
    axs[0].set_ylim(y - 0.4, -0.6)
    axs[0].tick_params(axis="y", length=0)
    hs = [Line2D([], [], ls="none", marker="o", ms=3.2, color=NEUTRAL, markeredgecolor=SURFACE,
                 markeredgewidth=0.4),
          Line2D([], [], color=INK, lw=1.2, marker="|", ls="none", ms=7, markeredgewidth=1.2),
          Line2D([], [], color=NEUTRAL, lw=1.0)]
    legend_below(fig, hs, ["one attack run (first alarm)", "90% of runs detected", "query budget"],
                 ncol=3)
    out = save_exact(fig, "fig_qdet", outdir)
    out["notes"] = "; ".join(notes) + ("" if len(have) == len(DS_ORDER) else
                                       f"; pending: {[d for d in DS_ORDER if d not in have]}")
    return out


def pending_panel(ax, ds, what="results"):
    """A quiet empty slot for a dataset that is not in the run folder(s). No data is drawn."""
    ax.set_axis_off()
    ax.add_patch(Rectangle((0.02, 0.06), 0.96, 0.88, transform=ax.transAxes, fill=False,
                           ec=GRID, lw=0.8))
    ax.text(0.5, 0.5, f"{DS_NAME[ds]}\n{what} not in this run", transform=ax.transAxes,
            ha="center", va="center", color="#1A3FD9", fontsize=FS_SMALL)


# ==================================================================================================
FIGURES = ["fig_pilot_channels", "fig_pilot_price", "fig_pilot_frontier", "fig_pilot_evidence",
           "fig_pilot_witness", "fig_channels_gpu", "fig_frontier_gpu", "fig_evidence_gpu", "fig_qdet",
           "fig_floor"]


def main(argv=None):
    global DEFAULT_PILOT
    argv = list(sys.argv[1:] if argv is None else argv)
    pilot, only = DEFAULT_PILOT, None
    if "--pilot" in argv:
        i = argv.index("--pilot"); pilot = argv[i + 1]; del argv[i:i + 2]
    if "--only" in argv:
        i = argv.index("--only"); only = argv[i + 1].split(","); del argv[i:i + 2]
    if len(argv) < 2:
        print(__doc__)
        return 2
    run_dirs, outdir = argv[:-1], argv[-1]
    DEFAULT_PILOT = pilot
    rows = []
    for name in FIGURES:
        if only and name not in only:
            continue
        fn = globals()[name]
        try:
            out = fn(run_dirs, outdir)
            rows.append((name, "ok", f"{out['size_pt'][0]:.0f} x {out['size_pt'][1]:.0f} pt  {out.get('notes', '')}"))
        except Skip as e:
            rows.append((name, "SKIPPED", str(e)))
        except Exception as e:  # keep going, report at the end
            rows.append((name, "FAILED", f"{type(e).__name__}: {e}"))
    w = max(len(r[0]) for r in rows) if rows else 10
    for name, st, msg in rows:
        print(f"{name:<{w}}  {st:<8} {msg}")
    return 0 if all(st != "FAILED" for _, st, _ in rows) else 1


if __name__ == "__main__":
    sys.exit(main())
