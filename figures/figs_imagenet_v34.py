"""ImageNet figures of the TREMOR paper, drawn from the recorded real runs.

Every image here is a query that the ImageNet ResNet-50 service actually received in the paper's
own experiment code, with the same source and the same seed, and every label is the label the
service returned. The recordings come from two folders, the v18.3 export (visuals/in) and the v27
run (visuals_v27/in), and the figures say which source came from which.

    python3 figs_imagenet.py OUTDIR

Writes fig_gallery_in.pdf (two sources, for the submission), fig_gallery_in_full.pdf (three
sources, for the extended version), fig_border_in.pdf and fig_lookalike_in.pdf, each also as a
300 dpi PNG. A figure is written only when its text has no overlaps and nothing leaves the canvas.
"""
import json
import os
import sys
from pathlib import Path

import numpy as np
from PIL import Image

sys.path.insert(0, __import__("os").path.dirname(__import__("os").path.abspath(__file__)))
import tremor_style as ts
import matplotlib as mpl
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch

ts.apply_style()
INK, INK2, INK3 = ts.INK, ts.INK2, ts.INK3
EPS = 10.0                         # the success threshold of the ImageNet subset, in L2
V19 = Path("../results/run_20261209/visuals_v18_3/in")                                  # v18.3 export
V27 = Path("../results/run_20261209/visuals/in")          # v27 run
BENCH = V19                                                                            # benign examples

try:
    import torchvision
    CATS = torchvision.models.ResNet50_Weights.IMAGENET1K_V1.meta["categories"]
except Exception:                                                                      # names only, no weights
    CATS = [f"class {i}" for i in range(1000)]
SHORT = {"English springer": "springer", "cassette player": "cassette", "garbage truck": "garbage truck",
         "French horn": "horn", "golf ball": "golf ball", "chain saw": "chain saw"}


def cname(i):
    n = CATS[int(i)].split(",")[0]
    n = SHORT.get(n, n)
    return n if len(n) <= 16 else n[:15] + "."


class Canvas:
    """A figure plus an overlay axes in inch units, origin bottom left."""

    def __init__(self, w, h):
        self.w, self.h = w, h
        self.fig = plt.figure(figsize=(w, h))
        self.bg = self.fig.add_axes([0, 0, 1, 1], zorder=0)
        self.bg.set_xlim(0, w); self.bg.set_ylim(0, h); self.bg.axis("off")
        self.ov = self.fig.add_axes([0, 0, 1, 1], zorder=10)
        self.ov.set_xlim(0, w); self.ov.set_ylim(0, h); self.ov.axis("off")
        self.ov.patch.set_alpha(0)

    def axes(self, x, y, w, h, **kw):
        return self.fig.add_axes([x / self.w, y / self.h, w / self.w, h / self.h], **kw)

    def image(self, img, x, y, w, h=None, frame=ts.AXIS, lw=0.6, z=2):
        ax = self.axes(x, y, w, h or w, zorder=z)
        ax.imshow(img, interpolation="lanczos")
        ax.set_xticks([]); ax.set_yticks([])
        for sp in ax.spines.values():
            sp.set_visible(True); sp.set_color(frame); sp.set_linewidth(lw)
        return ax

    def text(self, x, y, s, size=ts.FS, color=INK, weight="normal", ha="left", va="baseline", **kw):
        kw.setdefault("zorder", 13)
        return self.ov.text(x, y, s, fontsize=size, color=color, fontweight=weight, ha=ha, va=va, **kw)

    def panel(self, x, y, w, h, fc, r=0.06):
        self.bg.add_patch(FancyBboxPatch((x, y), w, h, boxstyle=f"round,pad=0,rounding_size={r}",
                                         facecolor=fc, edgecolor="none", zorder=0))

    def save(self, outdir, name):
        os.makedirs(outdir, exist_ok=True)
        probs = ts.mpl_text_overlaps(self.fig)
        if probs:
            plt.close(self.fig)
            return probs
        self.fig.savefig(f"{outdir}/{name}.pdf", dpi=300)   # v3.4: photos embedded at 300 ppi, not 150
        self.fig.savefig(f"{outdir}/{name}.png", dpi=300)
        plt.close(self.fig)
        return []


# ---------------------------------------------------------------- the recordings
def jpg(p):
    return np.asarray(Image.open(p).convert("RGB"))


def run(folder, tag):
    """One recorded run: its source, its best image, the label of that image and its distance."""
    d = np.load(Path(folder) / f"{tag}.npz")
    meta = json.load(open(Path(folder) / "meta.json"))
    rec = next(r for r in meta["runs"] if r["tag"] == tag)
    best = float(rec["best"])
    curve = d["curve"]
    hit = curve[np.argmax(curve[:, 1] <= best + 1e-6), 0]          # the query that reached that distance
    lab = int(d["lab"][min(int(hit), len(d["lab"])) - 1])
    snaps = sorted(int(q) for q in d["snap_q"])
    img = jpg(Path(folder) / f"{tag}_best{snaps[-1]:05d}.jpg")
    return dict(tag=tag, best=best, lab=lab, y0=int(rec["y0"]), rejected=int(rec["rejected"]),
                img=img, src=jpg(Path(folder) / f"src{tag[3]}.jpg"), folder=str(folder))


SOURCES = [(V19, "src0"), (V27, "src2"), (V19, "src1")]   # the submission shows the first two


def gallery_rows(n):
    rows = []
    for folder, s in SOURCES[:n]:
        rows.append([run(folder, f"{s}_{m}_{d}") for m, d in
                     [("HSJA", "None"), ("OARS-HSJA", "Blacklight"), ("OARS-HSJA", "TREMOR")]])
    return rows


def cell_caption(cv, xc, y, lab, l2, size=6.6):
    """Distance only. The recording does not say which query reached the best distance, so naming the
    class of this one image would say more than the data does."""
    ok = l2 <= EPS
    cv.text(xc, y, f"L₂ = {l2:.1f} {'≤' if ok else '>'} ε   ·   " + ("succeeds" if ok else "fails"),
            size=size, color=ts.OURS_DARK if not ok else INK, weight="semibold" if not ok else "normal",
            ha="center")


def fig_gallery(outdir, n=2, name="fig_gallery_in", tsz=None):
    """Source, then the best example each attack reached, under no defense, Blacklight and TREMOR."""
    rows = gallery_rows(n)
    W, gap, tint = 7.0, 0.13, 0.08
    tsz = tsz or (W - 0.02 - 3 * gap - 2 * tint) / 4
    x0 = (W - (4 * tsz + 3 * gap + 2 * tint)) / 2      # the four columns stay centered on the page
    rh = tsz + 0.26
    H = 0.46 + n * rh + 0.04
    cv = Canvas(W, H)
    gx = [x0 + k * (tsz + gap) + (tint if k == 3 else 0) for k in range(4)]
    # v3.4: the tint panel keeps the same margin (tint) left and right of the TREMOR images
    cv.panel(gx[3] - tint, 0.02, tsz + 2 * tint, H - 0.04, ts.OURS_TINT)
    heads = [("Source", "a test image the service saw"), ("No defense", "HSJA"),
             ("Blacklight", "OARS-HSJA"), ("\\sys", "OARS-HSJA")]
    for k, (h1, h2) in enumerate(heads):
        h1 = "TREMOR (ours)" if k == 3 else h1
        cv.text(gx[k] + tsz / 2, H - 0.15, h1, size=ts.FS_TITLE, weight="semibold", ha="center",
                color=ts.OURS_DARK if k == 3 else INK)
        cv.text(gx[k] + tsz / 2, H - 0.29, h2, size=6.4, color=INK2, ha="center")
    for r, cells in enumerate(rows):
        yb = H - 0.42 - (r + 1) * rh + 0.22
        src = cells[0]
        cv.image(src["src"], gx[0], yb, tsz)
        cv.text(gx[0] + tsz / 2, yb - 0.135, f"{cname(src['y0'])}  ·  10,000 queries", size=6.6, ha="center")
        for k, c in enumerate(cells, start=1):
            cv.image(c["img"], gx[k], yb, tsz, frame=ts.OURS if k == 3 else ts.AXIS, lw=0.9 if k == 3 else 0.6)
            cell_caption(cv, gx[k] + tsz / 2, yb - 0.135, c["lab"], c["best"])
    return cv.save(outdir, name), [[dict(tag=c["tag"], best=c["best"], lab=cname(c["lab"]),
                                         rejected=c["rejected"]) for c in cs] for cs in rows]


def fig_border(outdir, name="fig_border_in"):
    """The one attack that TREMOR does not stop, on the ImageNet victim. It keeps the center of the
    image and replaces the border, so the center it is scored on converges while the query is far
    from the source in the sketch."""
    folder, s = V27, "src2"
    none, trem = run(folder, f"{s}_Border_None"), run(folder, f"{s}_Border_TREMOR")
    hs = run(folder, f"{s}_HSJA_None")
    W, x0, gap = 7.0, 0.04, 0.16
    tsz = (W - 2 * x0 - 3 * gap) / 4
    H = 0.46 + tsz + 0.42
    cv = Canvas(W, H)
    gx = [x0 + k * (tsz + gap) for k in range(4)]
    imgs = [(hs["src"], "Source", f"{cname(hs['y0'])}", None),
            (hs["img"], "HSJA, no defense", "the whole image moves", hs),
            (none["img"], "Border replacement, no defense", "the border is another image", none),
            (trem["img"], "Border replacement, TREMOR", "the center converges anyway", trem)]
    for k, (img, h1, h2, c) in enumerate(imgs):
        cv.image(img, gx[k], 0.40, tsz, frame=ts.OURS if k == 3 else ts.AXIS, lw=0.9 if k == 3 else 0.6)
        cv.text(gx[k] + tsz / 2, H - 0.15, h1, size=7.0, weight="semibold", ha="center",
                color=ts.OURS_DARK if k == 3 else INK)
        cv.text(gx[k] + tsz / 2, H - 0.28, h2, size=6.4, color=INK2, ha="center")
        if c is not None:
            cv.text(gx[k] + tsz / 2, 0.24, f"L₂ {c['best']:.2f} "
                    f"{'≤' if c['best'] <= EPS else '>'} ε", size=6.6, ha="center")
            cv.text(gx[k] + tsz / 2, 0.10, f"{c['rejected']:,} of 10,000 queries rejected", size=6.4,
                    color=INK2, ha="center")
        else:
            cv.text(gx[k] + tsz / 2, 0.24, "10,000 queries, $\\epsilon = 10$", size=6.6, ha="center")
    return cv.save(outdir, name), dict(none=none["best"], tremor=trem["best"], hsja=hs["best"])


BENCH_ROWS = [("NAT_te", "NAT", "distinct natural images"),
              ("REUP_te", "REUP", "one image, re-uploaded"),
              ("VID_te", "VID", "frames of a video"),
              ("FINE_te", "FINE", "an ambiguous image"),
              ("EXPL_te", "EXPL", "explanation masks"),
              ("OPT_te", "OPT", "a benign edit search")]


def bench_files(code):
    """The recorded benign queries of one user, in the order the service received them."""
    fs = sorted(BENCH.glob(f"bench_{code}_u*_*.jpg"))
    users = {}
    for f in fs:
        users.setdefault(f.name.split("_u")[1].split("_")[0], []).append(f)
    u = max(users, key=lambda k: len(users[k]))
    return users[u]


def fig_lookalike(outdir, name="fig_lookalike_in", nshow=4, fpr=None):
    """What LOOKALIKE traffic looks like on the ImageNet subset, with the false alarm rate of TREMOR."""
    W, x0, colgap, g = 7.0, 0.04, 0.26, 0.05
    cw = (W - 2 * x0 - colgap) / 2
    tsz = (cw - (nshow - 1) * g) / nshow
    ch = 0.20 + tsz + 0.12
    H = 3 * ch + 0.04
    cv = Canvas(W, H)
    for k, (cat, code, desc) in enumerate(BENCH_ROWS):
        col, row = k % 2, k // 2
        cx = x0 + col * (cw + colgap); top = H - 0.04 - row * ch
        cv.text(cx, top - 0.12, code, size=7.6, weight="semibold")
        cv.text(cx + 0.44, top - 0.12, desc, size=6.4, color=INK2)
        if fpr is not None:
            cv.text(cx + cw, top - 0.12, f"TREMOR alarms {fpr[cat]:.2f}%", size=6.4, color=ts.OURS_DARK, ha="right")
        fs = bench_files(cat)
        sel = np.linspace(0, len(fs) - 1, nshow).round().astype(int) if len(fs) >= nshow else range(len(fs))
        yb = top - 0.20 - tsz
        for i, q in enumerate(sel):
            cv.image(jpg(fs[q]), cx + i * (tsz + g), yb, tsz)
    return cv.save(outdir, name), {c: len(bench_files(c)) for c, _, _ in BENCH_ROWS}



def label_chip(cv, xc, y, name, filled, size=6.2):
    """Class label under a thumbnail: a filled dot for the source class, a ring for another class."""
    from matplotlib.patches import Circle
    t = cv.text(0, 0, name, size=size, color=INK)
    cv.fig.canvas.draw(); bb = t.get_window_extent(cv.fig.canvas.get_renderer())
    tw = bb.width / cv.fig.dpi; t.remove()
    r, gap = 0.022, 0.028
    x0 = xc - (2 * r + gap + tw) / 2
    cv.ov.add_patch(Circle((x0 + r, y + 0.024), r, facecolor=INK if filled else ts.SURFACE, edgecolor=INK,
                           lw=0.7, zorder=12))
    cv.text(x0 + 2 * r + gap, y, name, size=size, color=INK)


def fig_teaser(outdir, name="fig_teaser_in", vid_user=2362, tag="src0_OARS-HSJA_TREMOR", n_show=7, K=5):
    """Figure 1 on ImageNet. (a) frames of one benign video user, (b) the probes of an adaptive attack
    up to the query where TREMOR raises the alarm, (c) the witness count of every query of that attack.
    All three come from the recordings of the paper's own runs: the labels are the ones the service
    returned and the witness counts are the ones TREMOR computed."""
    meta = json.load(open(V19 / "meta.json"))
    vid = next(u for u in meta["bench"]["VID_te"] if u["user"] == vid_user)
    assert len(set(vid["labels"])) == 1, "the benign video must keep one label"
    vlab = cname(vid["labels"][0])
    d = np.load(V19 / f"{tag}.npz")
    lab, wit = d["lab"].astype(int), d["wit"].astype(int)
    y0 = int(next(r for r in meta["runs"] if r["tag"] == tag).get("y0", lab[0])) if any(
        "y0" in r for r in meta["runs"]) else int(np.bincount(lab[:64]).argmax())
    fa = int(np.argmax(wit >= K))                                  # 0-based index of the alarm query
    show = list(range(fa - n_show + 1, fa + 1))
    others = sorted({cname(lab[q]) for q in show} - {cname(y0)})
    cv = Canvas(7.0, 2.30)
    tsz, gap, x0 = 0.625, 0.052, 0.03
    xs = [x0 + i * (tsz + gap) for i in range(n_show)]
    # ---- row (a)
    cv.text(x0, 2.18, "(a) Benign look-alike traffic, frames of a short video", size=ts.FS_TITLE, weight="semibold")
    cv.text(x0, 2.065, f"Close neighbors in TREMOR’s sketch, all labeled {vlab}, so they are never witnesses "
            "of each other.", size=6.4, color=INK2)
    for i, k in enumerate(range(0, 2 * n_show, 2)):
        cv.image(jpg(V19 / f"bench_VID_te_u{vid_user}_{k:02d}.jpg"), xs[i], 1.37, tsz)
        label_chip(cv, xs[i] + tsz / 2, 1.255, vlab, filled=True)
    # ---- row (b)
    cv.text(x0, 1.045, "(b) An adaptive attack, OARS-HSJA probes against TREMOR", size=ts.FS_TITLE, weight="semibold")
    cv.text(x0, 0.93, f"Nearly identical probes, but the label flips between {cname(y0)} and "
            f"{' and '.join(others)}.", size=6.4, color=INK2)
    for i, q in enumerate(show):
        alarm = (q == fa)
        cv.image(jpg(V19 / f"{tag}_q{q:03d}.jpg"), xs[i], 0.235, tsz,
                 frame=ts.OURS if alarm else ts.AXIS, lw=1.6 if alarm else 0.6)
        label_chip(cv, xs[i] + tsz / 2, 0.12, cname(lab[q]), filled=(lab[q] == y0))
    xa = xs[-1] + tsz / 2
    tw = 0.44; cv.panel(xa - tw / 2, 0.875, tw, 0.105, ts.OURS, r=0.025)
    cv.text(xa, 0.902, f"query {fa + 1}", size=6.4, color="white", weight="semibold", ha="center")
    cv.text(x0, 0.0, "", size=1)
    # ---- panel (c)
    cv.text(5.02, 2.18, "(c) Witness count per query", size=ts.FS_TITLE, weight="semibold")
    ax = cv.axes(5.36, 0.40, 1.58, 1.54)
    ts.setup_axes(ax)
    n = 24; qa = np.arange(1, n + 1)
    top = max(12.9, float(wit[:n].max()) + 2.5)
    ax.axvspan(fa + 1 - n_show + 0.5, fa + 1.5, color=ts.NEUTRAL_TINT, lw=0, zorder=0)
    ax.text(fa + 1 - n_show / 2 + 0.5, top - 1.4, "shown in (b)", fontsize=6.2, color=INK3, ha="center", va="center")
    # v3.4: the count belongs to each query, so each query gets its own bar (a line would join them)
    w24 = wit[:n]
    # v3.4 review: one encoding only. Gray bars are counts, the vermillion bar is the query that raised the alarm.
    cols = [ts.OURS if q == fa + 1 else ts.NEUTRAL for q in qa]
    ax.bar(qa, w24, width=0.72, color=cols, edgecolor="none", linewidth=0, zorder=4)
    ax.axhline(K, color=INK3, lw=0.8, ls=(0, (3, 2)), zorder=5)
    ax.set_xlim(0.3, n + 0.7); ax.set_ylim(0, top)
    ax.set_xticks([1, 8, 16, 24]); ax.set_yticks([0, 5, 10, 15, 20] if top > 16 else [0, 5, 10])
    ax.set_xlabel("query", labelpad=1.5); ax.set_ylabel("witnesses |W(q)|", labelpad=2)
    ax.text(1.0, K + 0.6, f"k = {K}", fontsize=6.2, color=INK2, ha="left", va="bottom")
    ax.annotate(f"alarm at query {fa + 1}", xy=(fa + 1, wit[fa] + 0.15), xytext=(1.0, top * 0.62), fontsize=6.4,
                color=INK, ha="left", va="center",
                arrowprops=dict(arrowstyle="-", color=INK3, lw=0.6, shrinkA=1.5, shrinkB=1.0))
    probs = cv.save(outdir, name)
    return probs, dict(alarm_query=fa + 1, witnesses_at_alarm=int(wit[fa]), video_user=vid_user,
                       video_label=vlab, source_label=cname(y0), shown=[q + 1 for q in show],
                       labels=[cname(lab[q]) for q in show], first24=wit[:24].tolist())

def main():
    outdir = sys.argv[1] if len(sys.argv) > 1 else "out"
    P = json.load(open("../results/run_20261209/passive_in_resnet50.json"))
    fpr = P["dets"]["TREMOR"]["fpr"]
    for label, fn, kw in [("fig_teaser_in_v34", fig_teaser, dict(name="fig_teaser_in_v34")),
                          ("fig_gallery_in_v34b", fig_gallery, dict(n=2, name="fig_gallery_in_v34b")),
                          ("fig_gallery_in_full_v34b", fig_gallery, dict(n=3, name="fig_gallery_in_full_v34b"))]:
        probs, info = fn(outdir, **kw)
        print(f"{label:22s} {'OK' if not probs else 'TEXT PROBLEMS: ' + str(probs[:3])}")
        print("   ", json.dumps(info, default=float)[:400])


if __name__ == "__main__":
    main()
