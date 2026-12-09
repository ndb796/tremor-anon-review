"""Pilot appendix table and the numbers quoted in Section 3, from out/toy_passive_results.json."""
import json, math
import numpy as np

R = json.load(open("./out/toy_passive_results.json"))
OP = R["lookalike@0.005"]
DETS = [("Blacklight-style", "Blacklight-style"), ("pHash (PIHA-style)", "Perceptual hash"),
        ("Indep. encoder (SD/AdvQDet-style)", "Independent encoder"), ("Victim sim. only", "Victim similarity"),
        ("TREMOR k=1", r"\sys, $k=1$"), ("TREMOR k=3", r"\sys, $k=3$"), ("TREMOR k=5", r"\sys, $k=5$"),
        ("TREMOR k=8", r"\sys, $k=8$"), ("TREMOR k=12", r"\sys, $k=12$"), ("TREMOR k=5 mem50", r"\sys, $k=5$, selective memory")]
CATS = ["B1_test", "B2_test", "B3_test", "B4_test", "B5_test", "B6_test"]
ATT = [("hsja_plain", "HSJA"), ("boundary_plain", "Boundary"), ("hsja_coarse0.03", "N 0.03"), ("hsja_coarse0.1", "N 0.1"),
       ("hsja_coarse0.3", "N 0.3"), ("hsja_coarse0.5", "N 0.5"), ("hsja_coarse1.5", "N 1.5"), ("hsja_coarse3.0", "N 3.0"),
       ("hsja_rerender", "Re-r."), ("hsja_encblind0.1", "EB"), ("hsja_surblind0.1", "SB")]
ATT = [(a, n) for a, n in ATT if a in OP["TREMOR k=5"]["attacks"]]


def thr_s(det, t):
    if det.startswith("Blacklight"):
        return f"{int(t)}"
    if det.startswith("pHash"):
        return f"{int(t)}"
    if 1 - t < 1e-3:
        return f"$1-10^{{{int(round(math.log10(max(1 - t, 1e-12))))}}}$"
    return f"{t:.4f}"


top, bot = [], []
for k, name in DETS:
    if k not in OP:
        continue
    d = OP[k]
    top.append(name + " & " + thr_s(k, d["thr"]) + " & " + " & ".join(f"{100*d['fpr'][c]:.2f}" for c in CATS) + r" \\")
    bot.append(name + " & " + " & ".join(f"{100*d['attacks'][a]['det']:.0f}" for a, _ in ATT) + r" \\")
eff = OP["TREMOR k=5"]["attacks"]
effrow1 = r"Success at $L_2\le0.5$ (\%) & " + " & ".join(f"{100*eff[a]['succ05']:.0f}" for a, _ in ATT) + r" \\"
effrow2 = r"Median $L_2$ reached & " + " & ".join(("--" if not np.isfinite(eff[a]['final_med']) else f"{eff[a]['final_med']:.2f}") for a, _ in ATT) + r" \\"
nA = len(ATT)
body = r"""\begin{table*}[t]
\caption{Every pilot number. Top, the calibrated threshold and the false alarm rate (\%) on the test split of each benign category. Blacklight thresholds count matching windows, perceptual hash thresholds are Hamming distances, and the other thresholds are cosines. Bottom, the detection rate (\%) for each attack, and the outcome of the same attack without any defense. N $\sigma$ is HSJA with isotropic noise of $L_2$ norm $\sigma$ on every query, Re-r.\ is HSJA with re-rendering, and EB and SB are HSJA with encoder and surrogate blinding at $L_2$ 0.1. \sys rows without selective memory store every query.}
\label{tab:pilot-full}
\centering
\footnotesize
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{l r rrrrrr}
\toprule
Detector & Threshold & \textsc{Nat} & \textsc{Reup} & \textsc{Vid} & \textsc{Fine} & \textsc{Expl} & \textsc{Opt} \\
\midrule
""" + "\n".join(top) + r"""
\bottomrule
\end{tabular}

\vspace{4pt}
\begin{tabular}{l """ + "r" * nA + r"""}
\toprule
Detector & """ + " & ".join(n for _, n in ATT) + r""" \\
\midrule
""" + "\n".join(bot) + r"""
\midrule
""" + effrow1 + "\n" + effrow2 + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
open("../_out/tables/tab_pilot_full.tex", "w").write("% Pilot (sandbox) measurements, part_c_eval.py\n" + body)

# numbers for Section 3
def g(det, a, f):
    return OP[det]["attacks"][a][f]
nums = {
    "bl_vid": 100 * OP["Blacklight-style"]["fpr"]["B3_test"], "bl_opt": 100 * OP["Blacklight-style"]["fpr"]["B6_test"],
    "ph_vid": 100 * OP["pHash (PIHA-style)"]["fpr"]["B3_test"], "bl_thr": OP["Blacklight-style"]["thr"], "ph_thr": OP["pHash (PIHA-style)"]["thr"],
    "enc_thr": OP["Indep. encoder (SD/AdvQDet-style)"]["thr"], "vs_thr": OP["Victim sim. only"]["thr"], "tr_thr": OP["TREMOR k=5"]["thr"],
    "ratio": (1 - OP["TREMOR k=5"]["thr"]) / max(1e-12, 1 - OP["Victim sim. only"]["thr"]),
}
for det, tag in [("Indep. encoder (SD/AdvQDet-style)", "enc"), ("Victim sim. only", "vs"), ("Blacklight-style", "bl"),
                 ("pHash (PIHA-style)", "ph"), ("TREMOR k=5", "tr")]:
    for a, n in ATT:
        nums[f"{tag}_dr_{a}"] = 100 * g(det, a, "det")
for a, n in ATT:
    nums[f"succ05_{a}"] = 100 * eff[a]["succ05"]; nums[f"succ10_{a}"] = 100 * eff[a]["succ10"]; nums[f"med_{a}"] = eff[a]["final_med"]
    nums[f"q_{a}"] = OP["TREMOR k=5"]["attacks"][a]["q_med"]
for c, n in zip(CATS, ["nat", "reup", "vid", "fine", "expl", "opt"]):
    nums[f"tr_fpr_{n}"] = 100 * OP["TREMOR k=5"]["fpr"][c]
    nums[f"mem_fpr_{n}"] = 100 * OP["TREMOR k=5 mem50"]["fpr"][c]
json.dump(nums, open("./out/pilot_numbers.json", "w"), indent=1)
for k in sorted(nums):
    print(f"{k:32s} {nums[k]:.4f}" if isinstance(nums[k], float) else (k, nums[k]))
