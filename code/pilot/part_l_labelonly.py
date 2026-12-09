"""Part L: isolate the label channel on the pilot (sandbox, CPU).

A label-only detector never looks at an input. For each account it keeps the labels of the last
32 queries and counts label changes between consecutive queries on the most frequent label pair.
It is calibrated like every other pilot detector, on benign calibration traffic at a query-level
false alarm target of 0.5%. We compare it with input-only detectors (pixel similarity and victim
similarity) and with input plus label (the TREMOR-style witness count), under plain attacks,
per-query noise (the OARS knob), interleaving inside one account with benign cover traffic, and
Sybil accounts. Writes out/pilot_isolate.json and tables/tab_isolate.tex in the given paper folder.
"""
import sys, os, glob, pickle, json
from collections import Counter, deque, defaultdict
sys.path.insert(0, ".")
from common import *
import benign as B

PAPER = sys.argv[1] if len(sys.argv) > 1 else "../_out"
WIN, ALPHA = 32, 0.005
D = pickle.load(open(os.path.join(CACHE, "benign_sigs.pkl"), "rb")); S = D["S"]
R = json.load(open(os.path.join(OUT, "toy_passive_results.json")))["lookalike@0.005"]

# ------------------------------------------------------------------ accounts of the pilot streams
x_u8, y = load_cifar_test()
rng = np.random.default_rng(2027); perm = rng.permutation(len(y))
calib_pool, test_pool = perm[:2500], perm[2500:5000]
victim = load_model("resnet20")


def label_of_batch(lst):
    return run_model(victim, to_t(np.stack(lst)))[0].argmax(1)


def nat_accounts(n, seed):
    r = np.random.default_rng(seed); out, k, a = [], 0, 0
    while k < n:
        m = min(n - k, 1 + int(r.geometric(0.25))); out += [a] * m; k += m; a += 1
    return np.array(out)


def reup_accounts(pool, n_img, seed):
    r = np.random.default_rng(seed); items, gid = [], []
    for g, i in enumerate(r.choice(pool, size=n_img, replace=False)):
        k = 1 + min(7, int(r.geometric(0.35)))
        items += [B.benign_edit(x_u8[i], r) for _ in range(k)]; gid += [g] * k
    order = r.permutation(len(items))
    return [items[j] for j in order], np.array([gid[j] for j in order])


def opt_accounts():
    r6 = np.random.default_rng(51); gid = []

    def lab(u8):
        with torch.no_grad():
            return int(victim(to_t(u8[None])).argmax(1)[0])
    for g, i in enumerate(r6.choice(test_pool, size=30, replace=False)):
        base = x_u8[i]; y0 = lab(base); n = 1
        lo, hi = 1, 95
        while hi - lo > 1:
            mid = (lo + hi) // 2; n += 1
            if lab(B.jpeg(base, mid)) == y0:
                hi = mid
            else:
                lo = mid
        n += 7; gid += [g] * n
    return np.array(gid)


ACC = {"B1_calib": nat_accounts(len(S["B1_calib"]["lab"]), 5), "B1_test": nat_accounts(len(S["B1_test"]["lab"]), 6)}
for key, pool, seed in [("B2_calib", calib_pool, 11), ("B2_test", test_pool, 21)]:
    items, gid = reup_accounts(pool, 200, seed)
    chk = label_of_batch(items)
    assert len(items) == len(S[key]["lab"]) and (chk == S[key]["lab"]).all(), f"replay mismatch in {key}"
    ACC[key] = gid
for key, per in [("B3_calib", 16), ("B3_test", 16), ("B4_test", 21), ("B5_test", 199)]:
    n = len(S[key]["lab"]); assert n % per == 0, key; ACC[key] = np.repeat(np.arange(n // per), per)
ACC["B6_test"] = opt_accounts(); assert len(ACC["B6_test"]) == len(S["B6_test"]["lab"])
log("pilot accounts rebuilt:", {k: int(len(np.unique(v))) for k, v in ACC.items()})


# ------------------------------------------------------------------ label-only statistic
def label_stat(labels, accts):
    """Per query: the largest number of label changes on one label pair among the last WIN labels
    of the query's account (current query included)."""
    hist = defaultdict(lambda: deque(maxlen=WIN)); out = np.zeros(len(labels), np.int32)
    for t, (l, a) in enumerate(zip(labels, accts)):
        h = hist[a]; h.append(int(l))
        if len(h) >= 2:
            c = Counter(frozenset((u, v)) for u, v in zip(list(h)[:-1], list(h)[1:]) if u != v)
            out[t] = max(c.values()) if c else 0
    return out


ST = {k: label_stat(S[k]["lab"], ACC[k]) for k in S}
cal = np.concatenate([ST[k] for k in ["B1_calib", "B2_calib", "B3_calib"]])
thr = next(t for t in range(1, WIN + 1) if (cal >= t).mean() <= ALPHA)
log("label-only threshold:", thr, "calibration FPR", round(100 * (cal >= thr).mean(), 3))
fpr = {k: float((ST[k] >= thr).mean()) for k in ["B1_test", "B2_test", "B3_test", "B4_test", "B5_test", "B6_test"]}
users = {k: float(np.mean([(ST[k][ACC[k] == a] >= thr).any() for a in np.unique(ACC[k])])) for k in fpr}

traces = defaultdict(list)
for fn in sorted(glob.glob(os.path.join(CACHE, "traces", "*.pkl"))):
    r = pickle.load(open(fn, "rb")); traces[r["name"]].append(r)


def first(al):
    h = np.nonzero(al)[0]; return int(h[0]) + 1 if len(h) else None


det = {}
for name, lst in traces.items():
    qs = [first(label_stat(r["sig"]["lab"], np.zeros(len(r["sig"]["lab"]))) >= thr) for r in lst]
    det[name] = dict(dr=float(np.mean([q is not None for q in qs])), q_med=(float(np.median([q for q in qs if q])) if any(qs) else None))

# interleaving eight attacks in one account, with and without one benign cover query between attack queries
nat_lab = S["B1_test"]["lab"]; rr = np.random.default_rng(9)


def interleaved(lst, cover):
    seqs = [r["sig"]["lab"] for r in lst]; L = min(len(s) for s in seqs); lab = []
    for t in range(L):
        for s in seqs:
            lab.append(int(s[t]))
            if cover:
                lab.append(int(nat_lab[rr.integers(0, len(nat_lab))]))
    lab = np.array(lab); return first(label_stat(lab, np.zeros(len(lab))) >= thr), len(lab)


groups = [traces["hsja_plain"][i:i + 8] for i in (0, 8, 16)] + [traces["boundary_plain"][0:8]] + \
         [traces["hsja_coarse0.3"][0:8], traces["hsja_coarse0.3"][7:15]]
inter = {"plain": [], "cover": []}
for g in groups:
    inter["plain"].append(interleaved(g, False)); inter["cover"].append(interleaved(g, True))
inter_dr = {k: float(np.mean([q is not None for q, _ in v])) for k, v in inter.items()}
log("interleaved groups:", inter)

res = dict(win=WIN, thr=thr, fpr=fpr, users=users, det=det, interleave=inter, interleave_dr=inter_dr,
           sybil_dr=0.0, note="Sybil accounts send one query each, so a per-account label window never holds two labels")
json.dump(res, open(os.path.join(OUT, "pilot_isolate.json"), "w"), indent=1)
print(json.dumps({k: res[k] for k in ["thr", "fpr", "users", "interleave_dr"]}, indent=1))
print({k: (round(100 * v["dr"]), v["q_med"]) for k, v in det.items()})

# ------------------------------------------------------------------ table: isolating the channels
def pct(v):
    return f"{100*v:.1f}"


def drp(v):
    return f"{100*v:.0f}"


def plain_dr(d):   # pooled over HSJA and Boundary runs
    n1, n2 = len(traces["hsja_plain"]), len(traces["boundary_plain"])
    return (d["hsja_plain"] * n1 + d["boundary_plain"] * n2) / (n1 + n2)


rows = []
for key, lab, glob_store in [("Blacklight-style", "Pixel similarity", True), ("Victim sim. only", "Victim similarity", True)]:
    d = R[key]; a = {k: v["det"] for k, v in d["attacks"].items()}
    p = plain_dr(a)
    rows.append((r"\quad " + lab, [pct(d["fpr"]["B3_test"]), pct(d["fpr"]["B4_test"]), pct(d["fpr"]["B5_test"]),
                 drp(p), drp(a["hsja_coarse0.3"]), drp(p), drp(p)]))
a = {k: v["dr"] for k, v in det.items()}; p = plain_dr(a)
rows.append((r"\quad Per account", [pct(fpr["B3_test"]), pct(fpr["B4_test"]), pct(fpr["B5_test"]),
             drp(p), drp(a["hsja_coarse0.3"]), drp(inter_dr["cover"]), "0"]))
d = R["TREMOR k=5"]; a = {k: v["det"] for k, v in d["attacks"].items()}; p = plain_dr(a)
rows.append((r"\quad Witnesses (\sys)", [pct(d["fpr"]["B3_test"]), pct(d["fpr"]["B4_test"]), pct(d["fpr"]["B5_test"]),
             drp(p), drp(a["hsja_coarse0.3"]), drp(p), drp(p)]))
body = r"""\begin{table}[t]
\caption{Pilot. Isolating the evidence. False alarms on look-alike traffic and detection of HSJA and Boundary Attack runs when the attacker adds noise of $L_2$ norm 0.3 to every query, interleaves eight attacks in one account with a benign cover query between attack queries, or sends every query from a fresh account. All detectors are calibrated at 0.5\%, or set to their strictest threshold when they cannot reach it. Stores that ignore accounts repeat their plain detection in the last two columns.}
\label{tab:isolate}
\centering
\small
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{l rrr rrrr}
\toprule
 & \multicolumn{3}{c}{False alarms (\%)} & \multicolumn{4}{c}{Detection (\%)} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-8}
Evidence & \textsc{Vid} & \textsc{Fine} & \textsc{Expl} & Plain & Noise & Interl. & Sybil \\
\midrule
\multicolumn{8}{l}{\emph{Inputs only}} \\
""" + "\n".join(" & ".join([r[0]] + r[1]) + r" \\" + ("\n\\multicolumn{8}{l}{\\emph{Labels only}} \\\\" if i == 1 else "") +
                ("\n\\multicolumn{8}{l}{\\emph{Inputs and labels}} \\\\" if i == 2 else "") for i, r in enumerate(rows)) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
os.makedirs(os.path.join(PAPER, "tables"), exist_ok=True)
open(os.path.join(PAPER, "tables", "tab_isolate.tex"), "w").write("% Pilot (sandbox) measurements, part_l_labelonly.py\n" + body)
print(body)
