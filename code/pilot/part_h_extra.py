"""Part H: two extra pilot items for the paper.
(1) Witness counts along attack runs versus benign streams (Figure fig_pilot_witness.pdf).
(2) Calibration on natural traffic only versus on look-alike traffic (Table tab_pilot_calib.tex)."""
import sys, os, pickle, json
sys.path.insert(0, ".")
import numpy as np
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
plt.rcParams.update({"font.size": 8, "pdf.fonttype": 42})
C = "./cache"; O = "./out"; FIG = "../_out/figures"; TAB = "../_out/tables"
ST = pickle.load(open(os.path.join(C, "stats_k32.pkl"), "rb"))
R = json.load(open(os.path.join(O, "toy_passive_results.json")))
rho = R["lookalike@0.005"]["TREMOR k=5"]["thr"]

# (1) witness counts per query
fig, axes = plt.subplots(1, 2, figsize=(7.0, 2.1), gridspec_kw={"width_ratios": [2.2, 1]})
ax = axes[0]
for name, col, lab in [("hsja_plain", "#c53030", "HSJA"), ("boundary_plain", "#dd6b20", "Boundary Attack")]:
    st = ST["attack"][(name, 0)]["tremor_inf"]
    w = (st >= rho).sum(1)[:400]
    ax.plot(np.arange(1, len(w) + 1), w, color=col, lw=0.8, label=lab)
ax.axhline(5, color="k", ls=":", lw=0.8)
ax.text(398, 5.6, "alarm at k = 5", ha="right", fontsize=6)
ax.set_xlabel("query index within the attack"); ax.set_ylabel("witnesses (capped at 32)")
ax.set_yscale("symlog", linthresh=1); ax.set_ylim(-0.2, 40); ax.legend(fontsize=6, frameon=False, loc="lower right")
ax = axes[1]
cats = [("B1_test", "NAT"), ("B2_test", "REUP"), ("B3_test", "VID"), ("B4_test", "FINE"), ("B5_test", "EXPL")]
vals = []
for k, n in cats:
    w = (ST["benign"][k]["tremor_inf"] >= rho).sum(1); vals.append((n, 100 * np.mean(w >= 1), 100 * np.mean(w >= 5)))
aw = np.concatenate([(ST["attack"][key]["tremor_inf"] >= rho).sum(1) for key in ST["attack"] if key[0] in ("hsja_plain", "boundary_plain")])
vals.append(("attacks", 100 * np.mean(aw >= 1), 100 * np.mean(aw >= 5)))
x = np.arange(len(vals))
ax.bar(x - 0.2, [v[1] for v in vals], 0.4, color="#a0aec0", label="at least 1")
ax.bar(x + 0.2, [v[2] for v in vals], 0.4, color="#2b6cb0", label="at least 5")
ax.set_xticks(x); ax.set_xticklabels([v[0] for v in vals], rotation=30, fontsize=6); ax.set_ylabel("queries (%)")
ax.set_yscale("symlog", linthresh=1); ax.set_ylim(0, 130); ax.legend(fontsize=6, frameon=False)
fig.tight_layout(); fig.savefig(os.path.join(FIG, "fig_pilot_witness.pdf"))
json.dump({"bars": vals, "rho": rho}, open(os.path.join(O, "pilot_witness.json"), "w"), indent=1)
print("witness bars", [(v[0], round(v[1], 2), round(v[2], 2)) for v in vals])

# (2) calibration traffic
DETS = [("Blacklight-style", "Blacklight-style"), ("pHash (PIHA-style)", "Perceptual hash"),
        ("Indep. encoder (SD/AdvQDet-style)", "Independent encoder"), ("Victim sim. only", "Victim similarity"),
        ("TREMOR k=5", r"\sys")]
rows = []
for k, n in DETS:
    cells = [n]
    for op in ["natural@0.005", "lookalike@0.005"]:
        d = R[op][k]
        cells += [f"{100*d['fpr']['B3_test']:.1f}", f"{100*d['fpr']['B4_test']:.1f}", f"{100*d['attacks']['hsja_coarse0.3']['det']:.0f}"]
    rows.append(" & ".join(cells) + r" \\")
body = r"""\begin{table}[t]
\caption{Pilot. Effect of the calibration traffic. Each detector is calibrated at 0.5\% either on natural uploads only or on look-alike traffic. We report false alarms on video frames and low-margin streams (\%) and detection of HSJA with noise of $L_2$ norm 0.3 (\%).}
\label{tab:pilot-calib}
\centering
\small
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{l rrr rrr}
\toprule
 & \multicolumn{3}{c}{Natural only} & \multicolumn{3}{c}{Look-alike} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Detector & \textsc{Vid} & \textsc{Fine} & N 0.3 & \textsc{Vid} & \textsc{Fine} & N 0.3 \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
open(os.path.join(TAB, "tab_pilot_calib.tex"), "w").write("% Pilot (sandbox) measurements, part_h_extra.py\n" + body)
print(body)
