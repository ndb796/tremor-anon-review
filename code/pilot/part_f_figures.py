"""Part F: pilot figures for the paper from the sandbox results (English text only)."""
import sys, os, pickle, json, glob
sys.path.insert(0, ".")
from common import *
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

FIG = "../_out/figures"
os.makedirs(FIG, exist_ok=True)
plt.rcParams.update({"font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8, "legend.fontsize": 6.5,
                     "xtick.labelsize": 7, "ytick.labelsize": 7, "pdf.fonttype": 42, "ps.fonttype": 42})
ST = pickle.load(open(os.path.join(CACHE, "stats_k32.pkl"), "rb"))
R = json.load(open(os.path.join(OUT, "toy_passive_results.json")))
TAG = "lookalike@0.005"
OP = R[TAG]

# ---------------------------------------------------------------- Fig: evidence separation (pilot)
look = ["B2_test", "B3_test", "B4_test"]
ben_sim = np.concatenate([ST["benign"][k]["vsim"][:, 0] for k in look])
ben_wit = np.concatenate([ST["benign"][k]["tremor_inf"][:, 4] for k in look])
atk_keys = [k for k in ST["attack"] if k[0] in ("hsja_plain", "boundary_plain")]
atk_sim = np.concatenate([ST["attack"][k]["vsim"][:, 0] for k in atk_keys])
atk_wit = np.concatenate([ST["attack"][k]["tremor_inf"][:, 4] for k in atk_keys])


def clipneg(v):
    v = v.copy(); v[v < -1] = -1.0
    return v


fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.45))
bins = np.linspace(0.5, 1.0, 41)
ax[0].hist(np.clip(ben_sim, 0.5, 1), bins=bins, density=True, alpha=0.6, color="#4C72B0", label="benign look-alike")
ax[0].hist(np.clip(atk_sim, 0.5, 1), bins=bins, density=True, alpha=0.6, color="#C44E52", label="attack")
ax[0].set_title("Similarity evidence")
ax[0].set_xlabel("max cosine to stored queries")
ax[0].set_yticks([])
bins2 = np.linspace(-1.0, 1.0, 41)
ax[1].hist(clipneg(ben_wit), bins=bins2, density=True, alpha=0.6, color="#4C72B0", label="benign look-alike")
ax[1].hist(clipneg(atk_wit), bins=bins2, density=True, alpha=0.6, color="#C44E52", label="attack")
ax[1].set_title("Witness evidence")
ax[1].set_xlabel("5th witness cosine (-1 = none)")
ax[1].set_yticks([])
ax[1].legend(loc="upper left", frameon=False)
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(FIG, "fig_pilot_evidence.pdf"))
plt.close()
log("pilot evidence figure: benign witness>=thr frac",
    float((ben_wit >= OP["TREMOR k=5"]["thr"]).mean()), "attack", float((atk_wit >= OP["TREMOR k=5"]["thr"]).mean()))

# ---------------------------------------------------------------- Fig: price of evasion (pilot)
levels = [("hsja_plain", 0.0), ("hsja_coarse0.03", 0.03), ("hsja_coarse0.1", 0.1), ("hsja_coarse0.3", 0.3),
          ("hsja_coarse0.5", 0.5), ("hsja_coarse1.5", 1.5), ("hsja_coarse3.0", 3.0)]
levels = [(a, c) for a, c in levels if a in OP["TREMOR k=5"]["attacks"]]
dets = [("Blacklight-style", "#8172B2", "s"), ("pHash (PIHA-style)", "#937860", "v"),
        ("Indep. encoder (SD/AdvQDet-style)", "#55A868", "^"), ("Victim sim. only", "#DD8452", "D"),
        ("TREMOR k=5", "#C44E52", "o")]
xs = [max(c, 0.01) for _, c in levels]
fig, ax = plt.subplots(1, 2, figsize=(3.4, 1.55))
for d, col, mk in dets:
    ys = [OP[d]["attacks"][a]["det"] for a, _ in levels]
    lab = d.replace(" (SD/AdvQDet-style)", "").replace(" (PIHA-style)", "").replace("TREMOR k=5", "TREMOR")
    ax[0].plot(xs, ys, marker=mk, ms=3, lw=1.1, color=col, label=lab)
ax[0].set_xscale("log"); ax[0].set_ylim(-0.03, 1.03)
ax[0].set_xlabel("evasion noise (L2)"); ax[0].set_ylabel("detection rate")
ax[0].set_xticks([0.01, 0.1, 1.0]); ax[0].set_xticklabels(["none", "0.1", "1"])
succ = [OP["TREMOR k=5"]["attacks"][a]["succ05"] for a, _ in levels]
tadv = [OP["TREMOR k=5"]["attacks"][a]["true_adv"] for a, _ in levels]
ax[1].plot(xs, tadv, marker="o", ms=3, lw=1.1, color="#4C72B0", label="truly adversarial")
ax[1].plot(xs, succ, marker="s", ms=3, lw=1.1, color="#222222", label="success at L2 0.5")
ax[1].set_xscale("log"); ax[1].set_ylim(-0.03, 1.03)
ax[1].set_xlabel("evasion noise (L2)"); ax[1].set_ylabel("attack outcome")
ax[1].set_xticks([0.01, 0.1, 1.0]); ax[1].set_xticklabels(["none", "0.1", "1"])
ax[0].legend(loc="lower left", frameon=False, fontsize=5.5)
ax[1].legend(loc="upper right", frameon=False, fontsize=5.5)
plt.tight_layout(pad=0.3)
plt.savefig(os.path.join(FIG, "fig_pilot_price.pdf"))
plt.close()
log("price-of-evasion figure written")

# ---------------------------------------------------------------- Fig: frontier (pilot)
fr_fn = os.path.join(OUT, "toy_frontier.json")
if os.path.exists(fr_fn):
    rows = json.load(open(fr_fn))
    fig, ax = plt.subplots(1, 1, figsize=(3.3, 1.7))
    for d, col, mk in dets:
        for basis, ls in [("iso", "-")]:
            pts = []
            for dl in sorted(set(r["delta"] for r in rows)):
                if dl > 4.0:
                    continue
                rr = [r for r in rows if r["basis"] == basis and r["delta"] == dl]
                if not rr:
                    continue
                key = d if d != "TREMOR k=5" else "TREMOR k=5"
                if key not in rr[0]:
                    continue
                pts.append((np.mean([r["cos"] for r in rr]), np.mean([r[key] for r in rr])))
            if pts:
                pts = np.array(pts)
                lab = d.replace(" (SD/AdvQDet-style)", "").replace(" (PIHA-style)", "").replace("TREMOR k=5", "TREMOR")
                ax.plot(pts[:, 0], pts[:, 1], ls, marker=mk, ms=3, lw=1.1, color=col, label=lab)
    ax.set_xlabel("boundary information left (cosine of normal estimate)")
    ax.set_ylabel("alarm probability")
    ax.set_ylim(-0.03, 1.03)
    ax.legend(loc="lower right", frameon=False, fontsize=5.5)
    plt.tight_layout(pad=0.3)
    plt.savefig(os.path.join(FIG, "fig_pilot_frontier.pdf"))
    plt.close()
    log("frontier figure written")
