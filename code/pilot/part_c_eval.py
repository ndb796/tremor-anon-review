"""Part C: passive evaluation. Calibrate every detector on benign traffic only, then measure
false alarms per benign category and detection of plain and evasive hard-label attacks."""
import sys, os, pickle, glob
sys.path.insert(0, ".")
from common import *
from detect import *

D = pickle.load(open(os.path.join(CACHE, "benign_sigs.pkl"), "rb"))
S = D["S"]
TR = os.path.join(CACHE, "traces")
traces = {}
for fn in sorted(glob.glob(os.path.join(TR, "*.pkl"))):
    r = pickle.load(open(fn, "rb"))
    traces.setdefault(r["name"], []).append(r)
log("trace configs:", {k: len(v) for k, v in traces.items()})

H = {k: S["B1_test"][k][:1500] for k in ["lab", "mar", "sv", "se", "bl", "ph"]}   # benign history
cal_m = S["B1_calib"]["mar"]
TAUS = {"inf": None, "q50": float(np.quantile(cal_m, 0.5)), "q25": float(np.quantile(cal_m, 0.25))}
log("margin gates:", {k: (None if v is None else round(v, 3)) for k, v in TAUS.items()})
K = 32


def stats_for(sig, start=0):
    out = {}
    out["bl"] = blacklight_maxmatch(sig["bl"], start=start)
    out["ph"] = phash_kmin(sig["ph"], k=K, start=start)
    out["enc"] = topk_earlier(sig["se"], k=K, start=start)
    out["vsim"] = topk_earlier(sig["sv"], k=K, start=start)
    for tn in ["inf", "q50"]:
        out["tremor_" + tn] = topk_earlier(sig["sv"], k=K, start=start, labels=sig["lab"], margins=sig["mar"], tau=TAUS[tn])
    return out


def concat(a, b):
    return {k: np.concatenate([a[k], b[k]]) for k in ["lab", "mar", "sv", "se", "bl", "ph"]}


cache_fn = os.path.join(CACHE, "stats_k32.pkl")
if os.path.exists(cache_fn):
    ST = pickle.load(open(cache_fn, "rb"))
else:
    ST = {"benign": {}, "attack": {}}
for k in S:
    if k not in ST["benign"]:
        ST["benign"][k] = stats_for(S[k])
        log("benign stats", k)
for name, lst in traces.items():
    for r in lst:
        key = (name, r["si"])
        if key in ST["attack"]:
            continue
        sig = concat(H, r["sig"])
        ST["attack"][key] = stats_for(sig, start=1500)
    log("attack stats", name)
pickle.dump(ST, open(cache_fn, "wb"))

# ----------------------------------------------------------------------------- operating points
DETS = {   # name: (stat key, kind, k, threshold grid, "higher threshold = stricter?")
    "Blacklight-style": ("bl", "bl", 1, list(range(1, 51))),
    "pHash (PIHA-style)": ("ph", "ph", 1, list(range(0, 33))),
    "Indep. encoder (SD/AdvQDet-style)": ("enc", "sim", 1, list(np.linspace(0.5, 0.99, 50)) + list(1 - np.logspace(-2, -6, 60))),
    "Victim sim. only": ("vsim", "sim", 1, list(np.linspace(0.5, 0.99, 50)) + list(1 - np.logspace(-2, -6, 60))),
    "TREMOR k=1": ("tremor_inf", "sim", 1, list(np.linspace(0.0, 0.9999, 200))),
    "TREMOR k=3": ("tremor_inf", "sim", 3, list(np.linspace(0.0, 0.9999, 200))),
    "TREMOR k=5": ("tremor_inf", "sim", 5, list(np.linspace(0.0, 0.9999, 200))),
    "TREMOR k=8": ("tremor_inf", "sim", 8, list(np.linspace(0.0, 0.9999, 200))),
    "TREMOR k=12": ("tremor_inf", "sim", 12, list(np.linspace(0.0, 0.9999, 200))),
    "TREMOR k=5 mem50": ("tremor_q50", "sim", 5, list(np.linspace(0.0, 0.9999, 200))),
}


def alarm_vec(stat, kind, k, thr):
    if kind == "bl":
        return stat >= thr
    if kind == "ph":
        return stat[:, k - 1] <= thr
    return stat[:, k - 1] >= thr


def strictness_order(kind, grid):
    # iterate from most sensitive to strictest
    if kind == "bl":
        return sorted(grid)              # higher match threshold = stricter
    if kind == "ph":
        return sorted(grid, reverse=True)  # lower hamming threshold = stricter
    return sorted(grid)                  # higher similarity = stricter


def fpr(det, thr, keys):
    sk, kind, k, _ = DETS[det]
    a = n = 0
    for key in keys:
        v = alarm_vec(ST["benign"][key][sk], kind, k, thr)
        a += int(v.sum()); n += len(v)
    return a / max(n, 1)


def calibrate(det, keys, alpha):
    sk, kind, k, grid = DETS[det]
    for thr in strictness_order(kind, grid):
        if fpr(det, thr, keys) <= alpha:
            return thr
    return strictness_order(kind, grid)[-1]


def attack_metrics(det, thr, name):
    sk, kind, k, _ = DETS[det]
    det_flags, qdet, d_at = [], [], []
    for r in traces[name]:
        v = alarm_vec(ST["attack"][(name, r["si"])][sk], kind, k, thr)
        hit = np.nonzero(v)[0]
        if len(hit):
            q = int(hit[0]) + 1
            det_flags.append(1); qdet.append(q)
            prior = [dd for (qq, dd) in r["trace"] if qq <= q]
            d_at.append(prior[-1] if prior else float("nan"))
        else:
            det_flags.append(0); qdet.append(np.nan); d_at.append(r["dist_final"])
    ta = [(r.get("true_adv") is None or r.get("true_adv")) for r in traces[name]]
    td = [(r.get("true_dist") if r.get("true_dist") is not None else r["dist_final"]) for r in traces[name]]
    tdd = [d if (a and d == d) else float("inf") for a, d in zip(ta, td)]
    ba = [r.get("best_adv", float("inf")) for r in traces[name]]
    tdd = [min(a, b) for a, b in zip(tdd, ba)]
    return dict(det=float(np.mean(det_flags)), q_med=float(np.nanmedian(qdet)) if np.any(det_flags) else float("nan"),
                d_at_med=float(np.nanmedian(d_at)), final_med=float(np.median(tdd)),
                succ05=float(np.mean([d <= 0.5 for d in tdd])), succ10=float(np.mean([d <= 1.0 for d in tdd])),
                true_adv=float(np.mean([d < float("inf") for d in tdd])))


CAL = {"natural": ["B1_calib"], "lookalike": ["B1_calib", "B2_calib", "B3_calib"]}
TEST = ["B1_test", "B2_test", "B3_test", "B4_test", "B5_test", "B6_test"]
results = {}
for calname, keys in CAL.items():
    for alpha in [0.005, 0.01]:
        tag = f"{calname}@{alpha}"
        results[tag] = {}
        for det in DETS:
            thr = calibrate(det, keys, alpha)
            row = {"thr": float(thr), "fpr": {t: fpr(det, thr, [t]) for t in TEST}, "attacks": {}}
            for name in traces:
                row["attacks"][name] = attack_metrics(det, thr, name)
            results[tag][det] = row
json.dump(results, open(os.path.join(OUT, "toy_passive_results.json"), "w"), indent=1)

# ----------------------------------------------------------------------------- print tables
ATK = [n for n in ["hsja_plain", "boundary_plain", "hsja_coarse0.03", "hsja_coarse0.1", "hsja_coarse0.3", "hsja_coarse0.5", "hsja_coarse1.5", "hsja_coarse3.0",
                   "hsja_rerender", "hsja_encblind0.1", "hsja_encblind", "hsja_surblind0.1", "hsja_surblind"] if n in traces]
for tag in results:
    log("=" * 30, "calibration", tag)
    hdr = "detector".ljust(36) + " ".join(t.split("_")[0].rjust(6) for t in TEST) + " | " + " ".join(a[:12].rjust(13) for a in ATK)
    log(hdr)
    for det, row in results[tag].items():
        s = det.ljust(36) + " ".join(f"{100*row['fpr'][t]:6.2f}" for t in TEST) + " | "
        s += " ".join(f"{row['attacks'][a]['det']:.2f}/{row['attacks'][a]['q_med'] if not np.isnan(row['attacks'][a]['q_med']) else -1:5.0f}".rjust(13) for a in ATK)
        log(s)
r0 = results[list(results)[0]][list(DETS)[0]]["attacks"]
for a in ATK:
    log(f"attack efficacy {a:18s} truly-adv {r0[a]['true_adv']:.2f} succ@0.5 {r0[a]['succ05']:.2f} succ@1.0 {r0[a]['succ10']:.2f} median true L2 {r0[a]['final_med']:.3f}")
