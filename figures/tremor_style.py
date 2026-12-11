"""TREMOR paper design system. Single source of truth for every figure.

Import this in any plotting code:
    import sys; sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
    from tremor_style import *
    apply_style()

Rules (also in DESIGN.md):
  * Fixed categorical order, validated with the dataviz validator (all checks pass, light mode):
        1 OURS   #E4572E  (TREMOR, the label-change channel)
        2 SIM    #2F6DB5  (input-similarity defenses / the similarity channel)
        3 LABEL  #0B9A8B  (label-only isolates: Label-only, Margin test)
        4 OTHER  #7B4FD0  (any fourth family, e.g. output-statistics detectors)
    Neutral gray is NEVER a peer identity. It is only for references ("no defense"),
    context, and de-emphasis.
  * One family = one hue. Members of a family are told apart by MARKER + direct label,
    never by a lightness ramp (a ramp on nominal categories is an anti-pattern).
  * Lines 1.6pt at print size, markers >= 4.5pt with a white ring, hairline solid grid,
    no top/right spines, text always in ink tokens (never in a series color).
  * Figures are drawn AT PRINT SIZE so 1pt of text in the file is 1pt on paper.
"""
from __future__ import annotations

import os

import matplotlib as mpl
import matplotlib.pyplot as plt

# ---------------------------------------------------------------- colors
OURS = "#E4572E"     # vermillion  : TREMOR / label-change channel
SIM = "#2F6DB5"      # blue        : input-similarity defenses / similarity channel
LABEL = "#0B9A8B"    # teal        : label-only isolates
OTHER = "#7B4FD0"    # violet      : a fourth family if ever needed
NEUTRAL = "#8C96A5"  # gray        : references and context only, never an identity

# light tints for diagram boxes and panels (same hue, near white)
OURS_TINT = "#FCEBE4"
SIM_TINT = "#E7EEF8"
LABEL_TINT = "#E2F3F1"
OTHER_TINT = "#EFE9FA"
NEUTRAL_TINT = "#F3F5F8"

# darker steps for strokes / emphasis text on tints
OURS_DARK = "#B23E1C"
SIM_DARK = "#1F4C8F"
LABEL_DARK = "#077367"
OTHER_DARK = "#5A35A8"

# ink and chrome
INK = "#1B2130"       # primary text
INK2 = "#5B6577"      # secondary text: axis titles, ticks, legend, notes
INK3 = "#8A93A3"      # tertiary: small captions inside figures
GRID = "#E6E9EE"      # hairline gridlines
AXIS = "#C4C9D1"      # baseline / axis rule
SURFACE = "#FFFFFF"
PANEL = "#F7F8FA"     # very light panel fill

PALETTE = [OURS, SIM, LABEL, OTHER]  # the validated fixed order

# ---------------------------------------------------------------- entities
# defense / channel name -> (color, marker, short legend label)
ENTITY = {
    "TREMOR":               (OURS,  "o", "TREMOR (ours)"),
    "Label-only":           (LABEL, "^", "Label-only"),
    "Margin test":          (LABEL, "v", "Margin test"),
    "SD":                   (SIM,   "s", "SD"),
    "Blacklight":           (SIM,   "D", "Blacklight"),
    "PIHA":                 (SIM,   "P", "PIHA"),
    "AdvQDet-style":        (SIM,   "X", "AdvQDet"),
    "GWAD-style":           (SIM,   "h", "GWAD"),
    "Lee et al.":           (OTHER, "*", "Lee et al."),
    # channel names used by the frontier / evidence experiments
    "Blacklight-style":     (SIM,   "D", "Blacklight-style"),
    "Perceptual hash":      (SIM,   "P", "Perceptual hash"),
    "Independent encoder":  (SIM,   "s", "Independent encoder"),
    "Victim similarity":    (SIM,   "X", "Victim similarity"),
    "None":                 (NEUTRAL, "", "No defense"),
}


def entity(name: str):
    """(color, marker, label) for a defense or channel; unknown names fall back to neutral."""
    return ENTITY.get(name, (NEUTRAL, "o", name))


# ---------------------------------------------------------------- sizes (inches)
COL_W = 3.33      # ACM sigconf single column  (241 pt)
TEXT_W = 7.00     # ACM sigconf full width     (506 pt)

FONT = "Inter"
FS = 7.5          # base font size at print scale (body text of the paper is 9 pt)
FS_SMALL = 6.6    # ticks, notes
FS_TITLE = 8.0    # panel titles

LW = 1.6          # data line width (pt)
MS = 4.6          # marker size (pt)


def apply_style():
    """Apply the TREMOR matplotlib style. Call once before plotting."""
    mpl.rcParams.update({
        "font.family": FONT,
        "font.size": FS,
        "axes.titlesize": FS_TITLE,
        "axes.titleweight": "semibold",
        "axes.titlelocation": "left",
        "axes.titlepad": 6,
        "axes.labelsize": FS,
        "axes.labelcolor": INK2,
        "axes.edgecolor": AXIS,
        "axes.linewidth": 0.6,
        "axes.spines.top": False,
        "axes.spines.right": False,
        "axes.grid": True,
        "axes.axisbelow": True,
        "axes.prop_cycle": mpl.cycler(color=PALETTE),
        "grid.color": GRID,
        "grid.linewidth": 0.5,
        "grid.linestyle": "-",
        "xtick.color": INK2,
        "ytick.color": INK2,
        "xtick.labelsize": FS_SMALL,
        "ytick.labelsize": FS_SMALL,
        "xtick.major.width": 0.6,
        "ytick.major.width": 0.6,
        "xtick.major.size": 2.5,
        "ytick.major.size": 2.5,
        "lines.linewidth": LW,
        "lines.markersize": MS,
        "lines.solid_capstyle": "round",
        "lines.solid_joinstyle": "round",
        "legend.fontsize": FS_SMALL,
        "legend.frameon": False,
        "legend.handlelength": 1.6,
        "legend.borderaxespad": 0.3,
        "text.color": INK,
        "figure.facecolor": SURFACE,
        "axes.facecolor": SURFACE,
        "savefig.facecolor": SURFACE,
        "pdf.fonttype": 42,   # embed TrueType, keeps text selectable and crisp
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "figure.dpi": 150,
    })


def setup_axes(ax, xgrid=False, ygrid=True):
    """Recessive chrome: hairline grid on the value axis only by default."""
    ax.grid(False)
    if ygrid:
        ax.yaxis.grid(True, color=GRID, linewidth=0.5)
    if xgrid:
        ax.xaxis.grid(True, color=GRID, linewidth=0.5)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(AXIS)
        ax.spines[s].set_linewidth(0.6)
    ax.tick_params(colors=INK2)
    return ax


def plot_series(ax, x, y, name, **kw):
    """Draw one series with the entity's color and marker, white ring on markers."""
    color, marker, label = entity(name)
    z = 4 if name == "TREMOR" else 3
    lw = kw.pop("lw", LW * (1.15 if name == "TREMOR" else 1.0))
    return ax.plot(x, y, color=color, marker=marker or None, lw=lw, ms=kw.pop("ms", MS),
                   markeredgecolor=SURFACE, markeredgewidth=0.8, label=kw.pop("label", label),
                   zorder=z, **kw)


def note(ax, x, y, text, **kw):
    """A small annotation in tertiary ink (never in a series color)."""
    kw.setdefault("fontsize", FS_SMALL)
    kw.setdefault("color", INK2)
    return ax.text(x, y, text, **kw)


def save_fig(fig, name, outdir="out"):
    """Save vector PDF (for LaTeX) and a 300 dpi PNG (for review). Returns the paths."""
    os.makedirs(outdir, exist_ok=True)
    pdf = os.path.join(outdir, f"{name}.pdf")
    png = os.path.join(outdir, f"{name}.png")
    fig.savefig(pdf, bbox_inches="tight", pad_inches=0.02)
    fig.savefig(png, dpi=300, bbox_inches="tight", pad_inches=0.02)
    return pdf, png


# ---------------------------------------------------------------- matplotlib QA
def mpl_text_overlaps(fig, pad_px=1.0):
    """Return a list of problems: overlapping text pairs and text leaving the figure.

    Draw the figure first. Checks every visible Text artist (titles, labels, ticks,
    legend text, annotations) against every other one and against the canvas.
    """
    fig.canvas.draw()
    r = fig.canvas.get_renderer()
    W, H = fig.canvas.get_width_height()
    texts = []
    for t in fig.findobj(mpl.text.Text):
        if not t.get_visible() or not t.get_text().strip():
            continue
        try:
            bb = t.get_window_extent(renderer=r)
        except Exception:
            continue
        if bb.width <= 0 or bb.height <= 0:
            continue
        texts.append((t.get_text().strip(), bb))
    problems = []
    for i in range(len(texts)):
        ti, bi = texts[i]
        if bi.x0 < -0.5 or bi.y0 < -0.5 or bi.x1 > W + 0.5 or bi.y1 > H + 0.5:
            problems.append(f"OUTSIDE canvas: '{ti}'")
        for j in range(i + 1, len(texts)):
            tj, bj = texts[j]
            ox = min(bi.x1, bj.x1) - max(bi.x0, bj.x0)
            oy = min(bi.y1, bj.y1) - max(bi.y0, bj.y0)
            if ox > pad_px and oy > pad_px:
                problems.append(f"TEXT OVERLAP: '{ti}'  x  '{tj}'")
    return problems


def fix_pdf_fonts(pdf):
    """matplotlib embeds the OpenType (CFF) Inter as a CID font that some PDF checkers flag.
    Re-writing the file through cairo re-embeds it cleanly (vectors and images are kept)."""
    import shutil, subprocess, os
    exe = shutil.which("pdftocairo")
    if exe and os.path.exists(pdf):
        tmp = pdf + ".cairo.pdf"
        if subprocess.run([exe, "-pdf", pdf, tmp], capture_output=True).returncode == 0:
            os.replace(tmp, pdf)
    return pdf
