"""Part K: evidence curves for the three channels on the pilot.

(1) Same neighborhood. For a sweep of widths 1-rho in the victim sketch, the evidence per alarm
    log2(attack rate / benign rate) of the similarity test S and of the change test W, per benign
    category, against plain attacks. Theorem 1 predicts W >= S - log2(1/P(W|S)) at every width.
(2) Under evasion. Attack firing rate against the worst benign firing rate (ROC-style) for pixel
    similarity, victim similarity, margin and change, when the attacker adds noise to every query.
Writes out/pilot_curves.json and figures/fig_pilot_channels.pdf in the given paper folder."""
import sys, os, glob, pickle, json, math
sys.path.insert(0, ".")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 7.5, "pdf.fonttype": 42, "axes.spines.top": False, "axes.spines.right": False})

C = "./cache"; O = "./out"
PAPER = sys.argv[1] if len(sys.argv) > 1 else "../_out"
ST = pickle.load(open(os.path.join(C, "stats_k32.pkl"), "rb"))
D = pickle.load(open(os.path.join(C, "benign_sigs.pkl"), "rb"))
R = json.load(open(os.path.join(O, "toy_passive_results.json")))
RHO = R["lookalike@0.005"]["TREMOR k=5"]["thr"]
traces = {}
for fn in sorted(glob.glob(os.path.join(C, "traces", "*.pkl"))):
    r = pickle.load(open(fn, "rb")); traces.setdefault(r["name"], []).append(r)
BEN = [("B1_test", "Nat"), ("B2_test", "Reup"), ("B3_test", "Vid"), ("B4_test", "Fine"), ("B5_test", "Expl")]
COL = {"Nat": "#718096", "Reup": "#3182ce", "Vid": "#38a169", "Fine": "#d69e2e", "Expl": "#805ad5"}


def bstat(key, what):
    st = ST["benign"][key]
    if what == "mar":
        return D["S"][key]["mar"].astype(np.float64)
    return st[what][:, 0].astype(np.float64) if st[what].ndim == 2 else st[what].astype(np.float64)


def astat(cfgs, what):
    out = []
    for c in cfgs:
        for r in traces[c]:
            st = ST["attack"][(c, r["si"])]
            if what == "mar":
                out.append(r["sig"]["mar"].astype(np.float64))
            else:
                out.append(st[what][:, 0].astype(np.float64) if st[what].ndim == 2 else st[what].astype(np.float64))
    return np.concatenate(out)


PLAIN = ["hsja_plain", "boundary_plain"]
res = {"rho": RHO}

# ---------------------------------------------------------------- (1) same neighborhood
widths = np.logspace(-6, -0.3, 40)
curve = {"width": widths.tolist(), "S": {}, "W": {}, "attack_S": [], "attack_W": [], "attack_W_given_S": []}
aS = astat(PLAIN, "vsim"); aW = astat(PLAIN, "tremor_inf")
for wd in widths:
    th = 1 - wd
    s = aS >= th; w = aW >= th
    curve["attack_S"].append(float(s.mean())); curve["attack_W"].append(float(w.mean()))
    curve["attack_W_given_S"].append(float(w[s].mean()) if s.any() else float("nan"))
for key, lab in BEN:
    bS = bstat(key, "vsim"); bW = bstat(key, "tremor_inf"); n = len(bS)
    curve["S"][lab] = []; curve["W"][lab] = []
    for i, wd in enumerate(widths):
        th = 1 - wd
        fs = max((bS >= th).sum(), 0.5) / n; fw = max((bW >= th).sum(), 0.5) / n
        curve["S"][lab].append(math.log2(max(curve["attack_S"][i], 1e-9) / fs))
        curve["W"][lab].append(math.log2(max(curve["attack_W"][i], 1e-9) / fw))
res["same_width"] = curve
# numbers at the calibrated width
i0 = int(np.argmin(np.abs(np.log(widths) - math.log(1 - RHO))))
at = {"width": 1 - RHO}
s = aS >= RHO; w = aW >= RHO
at["attack_S"] = float(s.mean()); at["attack_W"] = float(w.mean()); at["attack_W_given_S"] = float(w[s].mean())
for key, lab in BEN:
    bS = bstat(key, "vsim") >= RHO; bW = bstat(key, "tremor_inf") >= RHO; n = len(bS)
    at["S_" + lab] = float(bS.mean()); at["W_" + lab] = float(bW.mean())
    at["bitsS_" + lab] = math.log2(at["attack_S"] / max(bS.sum(), 0.5) * n)
    at["bitsW_" + lab] = math.log2(at["attack_W"] / max(bW.sum(), 0.5) * n)
res["at_rho"] = at

# ---------------------------------------------------------------- (2) under evasion
TESTS = [("bl", +1, "Pixel similarity", "#a0aec0", "--"), ("vsim", +1, "Victim similarity", "#4a5568", "--"),
         ("mar", -1, "Boundary proximity", "#dd6b20", "-."), ("tremor_inf", +1, "Label change", "#c53030", "-")]
EVA = [("hsja_plain", "plain"), ("hsja_coarse0.1", "noise 0.1"), ("hsja_coarse0.3", "noise 0.3"), ("hsja_coarse0.5", "noise 0.5")]
roc = {}
for what, d, lab, _, _ in TESTS:
    allb = [bstat(k, what) for k, _ in BEN]
    pool = np.concatenate(allb + [astat(["hsja_coarse0.3", "hsja_plain"], what)])
    if what == "bl":
        grid = np.arange(0, 52)
    else:
        grid = np.unique(np.quantile(pool, np.linspace(0, 1, 400)))
    rows = []
    A = {nm: astat([c], what) for c, nm in EVA}
    for t in grid:
        al = (lambda v: v >= t) if d > 0 else (lambda v: v <= t)
        fw = max(float(al(b).mean()) for b in allb)
        rows.append([float(t), fw] + [float(al(A[nm]).mean()) for _, nm in EVA])
    roc[lab] = rows
res["roc"] = {"cols": ["thr", "worst_benign"] + [nm for _, nm in EVA], "tests": roc}


def tpr_at(lab, nm, budget):
    rows = roc[lab]; j = res["roc"]["cols"].index(nm)
    ok = [r[j] for r in rows if r[1] <= budget]
    return max(ok) if ok else 0.0


res["tpr_at_1pct"] = {lab: {nm: tpr_at(lab, nm, 0.01) for _, nm in EVA} for _, _, lab, _, _ in TESTS}
res["tpr_at_5pct"] = {lab: {nm: tpr_at(lab, nm, 0.05) for _, nm in EVA} for _, _, lab, _, _ in TESTS}
json.dump(res, open(os.path.join(O, "pilot_curves.json"), "w"), indent=1)

# ---------------------------------------------------------------- figure
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.45), gridspec_kw={"width_ratios": [1.15, 1]})
ax = axes[0]
for _, lab in BEN:
    ax.plot(widths, curve["W"][lab], color=COL[lab], lw=1.2)
    ax.plot(widths, curve["S"][lab], color=COL[lab], lw=0.9, ls="--")
ax.axvline(1 - RHO, color="k", lw=0.6, ls=":")
ax.text(1 - RHO, 13.3, " calibrated\n width", fontsize=6, va="top")
ax.set_xscale("log"); ax.set_ylim(-0.5, 13.5)
ax.set_xlabel(r"neighborhood width $1-\rho$ in the victim sketch")
ax.set_ylabel("evidence per alarm (bits)")
ax.set_title("same neighborhood, plain attacks", fontsize=7.5)
ax = axes[1]
for what, d, lab, col, ls in TESTS:
    rows = np.array(roc[lab]); x = np.maximum(rows[:, 1], 1e-4); y = rows[:, res["roc"]["cols"].index("noise 0.3")]
    o = np.argsort(x); ax.plot(x[o], y[o], color=col, ls=ls, lw=1.2, label=lab, drawstyle="steps-post")
ax.set_xscale("log"); ax.set_xlim(1e-4, 1); ax.set_ylim(-0.02, 1.02)
ax.set_xlabel("worst benign firing rate"); ax.set_ylabel("firing rate on attack queries")
ax.set_title(r"attacker adds noise of $L_2$ norm 0.3", fontsize=7.5)
ax.legend(fontsize=5.8, frameon=False, loc="upper left")
from matplotlib.lines import Line2D
hs = [Line2D([], [], color=COL[lab], lw=1.4) for _, lab in BEN] + \
     [Line2D([], [], color="k", lw=1.2), Line2D([], [], color="k", lw=0.9, ls="--")]
ls_ = [lab.upper() for _, lab in BEN] + ["label change (solid)", "similarity (dashed)"]
fig.legend(hs, ls_, loc="lower left", ncol=7, fontsize=6, frameon=False, bbox_to_anchor=(0.06, -0.01))
fig.tight_layout(rect=(0, 0.07, 1, 1))
os.makedirs(os.path.join(PAPER, "figures"), exist_ok=True)
fig.savefig(os.path.join(PAPER, "figures", "fig_pilot_channels.pdf"))
fig.savefig(os.path.join(O, "fig_pilot_channels.png"), dpi=170)
print(json.dumps(res["at_rho"], indent=1))
print("TPR at worst benign 1%:", json.dumps(res["tpr_at_1pct"], indent=1))
print("TPR at worst benign 5%:", json.dumps(res["tpr_at_5pct"], indent=1))
print("attack W|S along widths:", [round(v, 3) for v in curve["attack_W_given_S"][::5]])
