"""TREMOR paper update from one results bundle (v27 notebook, or older bundles with fewer files).

usage: python3 paper_update_v4.py BUNDLE(.zip or folder) OUTDIR

Writes into OUTDIR
  bundle/                 the unpacked bundle (if a zip was given)
  numbers_extra.tex       extra \\R keys: counts, Wilson intervals, rates the prose needs
  claims_report.md        every result claim of the paper's prose (v3.4 and later), checked against the measured numbers
  cells_recomputed.json   every rate with k, n and its Wilson 95% interval, computed from the raw ledgers
  tab_surrogate.tex       distilled-surrogate stress test (S4b), if the bundle has it
Everything is computed from the raw files (ledgers, passive JSONs), never from the notebook's tables,
so a bundle can be checked even when a table writer changed. Failed runs (rows with "error") are left out.
"""
import json, math, os, sys, zipfile, statistics as st
from collections import defaultdict, Counter
from pathlib import Path

ADAPT = ["OARS-HSJA", "OARS-SignOPT", "OARS-Boundary", "OARS-RayS", "Sybil+interleave", "Cover traffic",
         "Feature blinding", "Continuous re-rendering", "Border replacement", "OARS+subspace"]
BASE_OF = {"OARS-HSJA": "HSJA", "OARS-SignOPT": "SignOPT", "OARS-Boundary": "Boundary", "OARS-RayS": "RayS",
           "Sybil+interleave": "HSJA", "Cover traffic": "HSJA", "Feature blinding": "HSJA",
           "Continuous re-rendering": "HSJA", "Border replacement": "HSJA", "OARS+subspace": "SubHSJA"}
NONE_RUN = {"Continuous re-rendering", "Border replacement"}
DEFS = ["None", "SD", "Blacklight", "PIHA", "AdvQDet-style", "GWAD-style", "Lee et al.", "Margin test", "Label-only", "TREMOR"]
DET_ORDER = ["SD", "Blacklight", "PIHA", "AdvQDet-style", "GWAD-style", "Lee et al.", "Margin test", "Label-only", "TREMOR"]
MAIN = {"c10": "resnet20", "in": "resnet50"}
VICTIMS = {"c10": ["resnet20", "resnet56", "vgg13_bn", "mobilenetv2_x1_0"], "in": ["resnet50", "vit_b_16"]}
EPS = {"c10": (0.5, 8 / 255), "in": (10.0, 4 / 255)}
N_ACTIVE = {"c10": 60, "in": 40}
N_ABL = {"c10": 50, "in": 30}
ABL = ["no label condition", "logits instead of phi", "early layer instead of phi", "pixels instead of phi",
       "public encoder instead of phi", "k=1", "k=3", "k=12", "store every query", "sketch d=16", "sketch d=256", "reject only"]
AKEY = {"OARS-HSJA": "oarshsja", "OARS-SignOPT": "oarssignopt", "OARS-Boundary": "oarsboundary", "OARS-RayS": "oarsrays",
        "Sybil+interleave": "sybil", "Cover traffic": "cover", "Feature blinding": "blind",
        "Continuous re-rendering": "rerender", "Border replacement": "border", "OARS+subspace": "subspace"}
DKEY = {"None": "none", "SD": "sd", "Blacklight": "bl", "PIHA": "piha", "AdvQDet-style": "advq", "GWAD-style": "gwad",
        "Lee et al.": "lee", "Margin test": "margin", "Label-only": "labels", "TREMOR": "tremor"}


def wilson(k, n, z=1.96):
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n; den = 1 + z * z / n; c = p + z * z / (2 * n)
    m = z * math.sqrt(max(0.0, p * (1 - p) / n + z * z / (4 * n * n)))
    return (max(0.0, (c - m) / den), min(1.0, (c + m) / den))


def cell(L):
    k, n = sum(bool(x) for x in L), len(L)
    lo, hi = wilson(k, n)
    return dict(k=k, n=n, rate=(100.0 * k / n if n else None), lo=(100 * lo if n else None), hi=(100 * hi if n else None))


def fmt_cell(c):
    if not c or not c["n"]:
        return "--"
    return f"{c['rate']:.0f}% ({c['k']}/{c['n']}, CI {c['lo']:.1f} to {c['hi']:.1f})"


class Bundle:
    def __init__(self, root):
        self.root = Path(root)

    def p(self, rel):
        return self.root / rel

    def json(self, rel):
        f = self.p(rel)
        return json.load(open(f)) if f.exists() else None

    def ledger(self, rel, good=True):
        rows = {}
        f = self.p(rel)
        if not f.exists():
            return {}
        for ln in open(f):
            ln = ln.strip()
            if not ln:
                continue
            try:
                r = json.loads(ln)
            except Exception:
                continue
            rows[r.get("key", len(rows))] = r
        return {k: r for k, r in rows.items() if not good or "error" not in r}

    def errors(self, rel):
        return {k: r for k, r in self.ledger(rel, good=False).items() if "error" in r}


def load(bundle):
    B = Bundle(bundle)
    D = dict(B=B, passive={}, traces=B.ledger("traces/ledger.jsonl"), active=B.ledger("active/ledger.jsonl"),
             abl=B.ledger("ablation/ledger.jsonl"), sur=B.ledger("surrogate/ledger.jsonl"),
             floor=B.ledger("coupling/floor_ledger.jsonl"), cost=B.json("cost.json"))
    for ds, vs in VICTIMS.items():
        for v in vs:
            P = B.json(f"passive_{ds}_{v}.json")
            if P is not None:
                D["passive"][(ds, v)] = P
    for ds in ("c10", "in"):
        D[f"chan_{ds}"] = B.json(f"channels_{ds}.json")
        D[f"bench_{ds}"] = B.json(f"bench_{ds}.json")
    return D


def adaptive(D, ds, defense, adapt, victim=None):
    victim = victim or MAIN[ds]
    if defense == "None" and adapt not in NONE_RUN:
        base = BASE_OF[adapt]; eps = EPS[ds][1] if base == "RayS" else EPS[ds][0]
        L = [r["best_adv"] <= eps for r in D["traces"].values()
             if r["ds"] == ds and r["victim"] == victim and r["attack"] == base and r["src"] < N_ACTIVE[ds]]
    else:
        L = [r["succ"] for r in D["active"].values()
             if r["ds"] == ds and r["victim"] == victim and r["defense"] == defense and r["adapt"] == adapt]
    return cell(L)


def passive_det(D, ds, det, victim=None):
    P = D["passive"].get((ds, victim or MAIN[ds]))
    if P is None or det not in P["dets"]:
        return None
    R = P["dets"][det]; runs = list(R["attacks"].values())
    n = sum(r["n"] for r in runs); k = sum(int(round(r["dr"] * r["n"] / 100.0)) for r in runs)
    qs = sorted(q for r in runs for q in r.get("qs", []))
    need = math.ceil(0.9 * n)
    out = dict(cell([1] * k + [0] * (n - k)), thr=R["thr"], fpr=R["fpr"], users=R.get("users", {}),
               q=(st.median(qs) if qs else None), q90=(qs[need - 1] if n and need <= len(qs) else None),
               per_attack={a: (round(r["dr"] * r["n"] / 100), r["n"]) for a, r in R["attacks"].items()})
    f = R["fpr"]; nt = P["n_test"]
    out["nr"] = (f["NAT_te"] * nt["NAT_te"] + f["REUP_te"] * nt["REUP_te"]) / max(1, nt["NAT_te"] + nt["REUP_te"])
    out["vidfine"] = (f["VID_te"] + f["FINE_te"]) / 2
    return out


def ablation(D, ds, var):
    if var == "TREMOR":
        L = [r["succ"] for r in D["active"].values() if r["ds"] == ds and r["victim"] == MAIN[ds] and r["defense"] == "TREMOR"
             and r["adapt"] == "OARS-HSJA" and r["src"] < N_ABL[ds]]
    else:
        L = [r["succ"] for r in D["abl"].values() if r["ds"] == ds and r["variant"] == var]
    return cell(L)


# ------------------------------------------------------------------ claims of the prose (v3.4 and later, numbers as printed)
def claims(D):
    """Each claim: (where, text, status, evidence). status is HOLDS, BREAKS or CHECK (needs reading)."""
    C = []

    def add(where, text, ok, ev):
        C.append((where, text, "HOLDS" if ok is True else ("BREAKS" if ok is False else "CHECK"), ev))

    have = [ds for ds in ("c10", "in") if (ds, MAIN[ds]) in D["passive"]]
    T = {ds: passive_det(D, ds, "TREMOR") for ds in have}
    # abstract / intro
    add("abstract, intro, RQ1", "TREMOR detects every standard attack",
        all(T[ds]["k"] == T[ds]["n"] for ds in have) if have else None,
        "; ".join(f"{ds}: {T[ds]['k']}/{T[ds]['n']} runs detected" for ds in have))
    rows_ok = []
    for ds in have:
        r = [a for a in ADAPT if (adaptive(D, ds, "TREMOR", a)["rate"] or 0) <= 10]
        rows_ok.append(f"{ds}: {len(r)}/10 rows at or below 10%")
    add("abstract, intro", "TREMOR stops most adaptive attacks", None, "; ".join(rows_ok))
    fmax = {ds: max(T[ds]["fpr"][c] for c in ["NAT_te", "REUP_te", "VID_te", "FINE_te", "EXPL_te"]) for ds in have}
    add("abstract, RQ1", "TREMOR raises few false alarms (max over look-alike categories)",
        all(v <= 2.5 for v in fmax.values()) if fmax else None, "; ".join(f"{ds}: max FPR {v:.2f}%" for ds, v in fmax.items()))
    # RQ1 details
    for ds in have:
        for d in ["Blacklight", "PIHA"]:
            s = passive_det(D, ds, d)
            add("RQ1", f"{d} detects every run ({ds})", s["k"] == s["n"], f"{s['k']}/{s['n']}, VID FPR {s['fpr']['VID_te']:.1f}%")
    if "c10" in have:
        s = {d: passive_det(D, "c10", d) for d in DET_ORDER}
        emb = max(s["SD"]["fpr"]["VID_te"], s["AdvQDet-style"]["fpr"]["VID_te"])
        hsh = min(s["Blacklight"]["fpr"]["VID_te"], s["PIHA"]["fpr"]["VID_te"])
        add("RQ1", "embedding detectors do better on video than the hash detectors (c10)", emb < hsh, f"embedding max {emb:.2f}% vs hash min {hsh:.2f}%")
        add("RQ1", "AdvQDet-style threshold is at near-exact duplicates (c10)", s["AdvQDet-style"]["thr"] >= 0.999, f"thr {s['AdvQDet-style']['thr']}")
        e = {d: s[d]["fpr"]["EXPL_te"] for d in DET_ORDER}
        add("RQ1", "Explanation clients: SD and label-only flag most (>50%), Blacklight more than a third (c10)",
            e["SD"] > 50 and e["Label-only"] > 50 and e["Blacklight"] > 33.3, f"SD {e['SD']:.1f}%, Label-only {e['Label-only']:.1f}%, Blacklight {e['Blacklight']:.1f}%")
        add("RQ1", "Explanation is the hardest category (c10)", None,
            "mean FPR per category over the baselines: " + ", ".join(f"{c.split('_')[0]} {st.mean(s[d]['fpr'][c] for d in DET_ORDER[:-1]):.1f}%" for c in ["NAT_te", "REUP_te", "VID_te", "FINE_te", "EXPL_te", "OPT_te"]))
        lo = s["Label-only"]["fpr"]
        add("RQ1", "label-only spares re-uploads and video (c10)", lo["REUP_te"] <= 1 and lo["VID_te"] <= 1.5, f"REUP {lo['REUP_te']:.2f}%, VID {lo['VID_te']:.2f}%, EXPL {lo['EXPL_te']:.1f}%")
        mg = s["Margin test"]
        cats = ["NAT_te", "REUP_te", "VID_te", "FINE_te", "EXPL_te"]
        mg_fpr = ", ".join(c.split("_")[0] + " " + format(mg["fpr"][c], ".1f") for c in cats)
        add("RQ1", "margin test keeps false alarms low and detects every run (c10)",
            mg["k"] == mg["n"] and max(mg["fpr"][c] for c in cats) <= 3, f"{mg['k']}/{mg['n']}, FPR {mg_fpr}")
    for ds in have:
        add("RQ1", f"TREMOR q90 exists ({ds})", T[ds]["q90"] is not None, f"q90 {T[ds]['q90']}, median {T[ds]['q']}")
    # RQ2 on CIFAR-10
    if "c10" in have:
        A = lambda d, a: adaptive(D, "c10", d, a)
        keep = {d: A(d, "OARS-HSJA") for d in ["Blacklight", "AdvQDet-style", "Lee et al.", "Margin test"]}
        add("RQ2", "OARS-HSJA keeps most of its success against Blacklight, AdvQDet, Lee, margin (>=50%)",
            all((c["rate"] or 0) >= 50 for c in keep.values()), "; ".join(f"{d} {fmt_cell(c)}" for d, c in keep.items()))
        stop = {d: A(d, "OARS-HSJA") for d in ["SD", "PIHA", "GWAD-style"]}
        add("RQ2", "SD, PIHA and GWAD stop OARS-HSJA (<=10%)", all((c["rate"] or 0) <= 10 for c in stop.values()),
            "; ".join(f"{d} {fmt_cell(c)}" for d, c in stop.items()))
        add("RQ2", "Against TREMOR OARS-HSJA success falls to X%", None, fmt_cell(A("TREMOR", "OARS-HSJA")))
        syb = {d: A(d, "Sybil+interleave") for d in ["SD", "GWAD-style", "Lee et al.", "Label-only", "TREMOR"]}
        add("RQ2", "Sybil defeats per-account defenses (SD, GWAD, Lee, Label-only >=50%) and not TREMOR (<=10%)",
            all((syb[d]["rate"] or 0) >= 50 for d in ["SD", "GWAD-style", "Label-only"]) and (syb["TREMOR"]["rate"] or 0) <= 10,
            "; ".join(f"{d} {fmt_cell(c)}" for d, c in syb.items()))
        cov = {d: A(d, "Cover traffic") for d in ["GWAD-style", "Lee et al.", "TREMOR"]}
        add("RQ2", "Cover traffic defeats GWAD and Lee (>=50%) but not TREMOR (<=10%)",
            (cov["GWAD-style"]["rate"] or 0) >= 50 and (cov["Lee et al."]["rate"] or 0) >= 50 and (cov["TREMOR"]["rate"] or 0) <= 10,
            "; ".join(f"{d} {fmt_cell(c)}" for d, c in cov.items()))
        fb = {d: A(d, "Feature blinding") for d in DEFS[1:]}
        nb_ = A("None", "Feature blinding")
        add("RQ2", "Feature blinding succeeds in 97% of runs without a defense and in at most 15% against any defense (CIFAR-10)",
            round(nb_["rate"] or -1) == 97 and max(round(c["rate"] or 0) for c in fb.values() if c["n"]) == 15,
            "; ".join(f"{d} {c['rate']:.0f}% (n={c['n']})" for d, c in fb.items() if c["n"]) + f"; no defense {fmt_cell(A('None', 'Feature blinding'))}")
        nd = {a: A("None", a) for a in ["OARS-SignOPT", "OARS-Boundary", "Continuous re-rendering"]}
        add("RQ2", "Sign-OPT, Boundary and continuous re-rendering reach eps without a defense in 9%, 3% and 3% of runs",
            [round(c["rate"] or -1) for c in nd.values()] == [9, 3, 3], "; ".join(f"{a} {fmt_cell(c)}" for a, c in nd.items()))
        lab = {a: A("Label-only", a) for a in ADAPT}
        add("RQ2", "label-only stops most input-only evasions (rows other than Sybil at or below 10%)", None,
            "; ".join(f"{a} {c['rate']:.0f}%" for a, c in lab.items() if c["n"]))
        add("RQ2", "margin test falls to OARS-HSJA", None, fmt_cell(A("Margin test", "OARS-HSJA")))
        tr = {a: A("TREMOR", a) for a in ADAPT}
        nz = [a for a, c in tr.items() if (c["rate"] or 0) > 10]
        add("RQ2", "TREMOR stays at or near zero (<=10%) in every row but one (border replacement)",
            nz == ["Border replacement"] if nz else None, "rows above 10%: " + (", ".join(f"{a} {tr[a]['rate']:.0f}%" for a in nz) or "none"))
        br = {d: A(d, "Border replacement") for d in DEFS}
        add("RQ2, discussion", "Border replacement: no defense stops it, it succeeds without a defense, only SD lowers it", None,
            "; ".join(f"{d} {fmt_cell(c)}" for d, c in br.items()))
        low_fpr = [d for d in DET_ORDER if d != "TREMOR" and max(passive_det(D, "c10", d)["fpr"][c] for c in ["NAT_te", "REUP_te", "VID_te", "FINE_te", "EXPL_te"]) <= 5]
        add("RQ2", "Among low-FPR defenses only TREMOR stays near zero in all rows but one", None,
            "low-FPR baselines (max FPR <= 5% outside OPT): " + ", ".join(low_fpr) + "; their rows above 10%: " +
            "; ".join(f"{d}: {sum(1 for a in ADAPT if (A(d, a)['rate'] or 0) > 10)}" for d in low_fpr))
    if "in" in have:
        Ai = lambda d, a: adaptive(D, "in", d, a)
        tri = {a: Ai("TREMOR", a) for a in ADAPT}
        add("RQ2 ImageNet", "TREMOR stays at or below 5% in every ImageNet row but border replacement",
            all((c["rate"] or 0) <= 5 for a, c in tri.items() if c["n"] and a != "Border replacement") if any(c["n"] for c in tri.values()) else None,
            "; ".join(f"{a} {c['rate']:.0f}% (n={c['n']})" for a, c in tri.items() if c["n"]))
        if "c10" in have:
            same = []
            for d in DEFS[1:-1]:
                fc = {a for a in ADAPT if (adaptive(D, "c10", d, a)["rate"] or 0) >= 50}
                fi = {a for a in ADAPT if (Ai(d, a)["rate"] or 0) >= 50 and Ai(d, a)["n"]}
                same.append(f"{d}: c10 falls {len(fc)}, in falls {len(fi)}, shared {len(fc & fi)}")
            add("RQ2 ImageNet", "the defenses that fall on CIFAR-10 fall in the same rows on ImageNet", None, "; ".join(same))
    # generality
    for ds in have:
        for v in VICTIMS[ds]:
            if v == MAIN[ds] or (ds, v) not in D["passive"]:
                continue
            s = passive_det(D, ds, "TREMOR", v); c = adaptive(D, ds, "TREMOR", "OARS-HSJA", v)
            dr_ok = (s["k"], s["n"]) == (80, 84) if v == "resnet56" else s["k"] == s["n"]
            add("RQ2 other victims", f"{ds}/{v}: " + ("detects 80 of 84 standard runs" if v == "resnet56" else "detects every standard run")
                + " and OARS-HSJA never succeeds",
                dr_ok and c["n"] > 0 and c["k"] == 0, f"DR {s['k']}/{s['n']}, OARS-HSJA {fmt_cell(c)}, FPR vid+fine {s['vidfine']:.2f}%")
    # floor and surrogate
    if D["floor"]:
        W = sorted({r["width"] for r in D["floor"].values()})
        med = {w: st.median(r["best"] for r in D["floor"].values() if r["width"] == w) for w in W}
        add("RQ3", "precision floor grows with the width", all(med[a] <= med[b] for a, b in zip(W, W[1:])),
            ", ".join(f"1-rho={w:g}: median {med[w]:.2f} (n={sum(1 for r in D['floor'].values() if r['width'] == w)})" for w in W))
    if D["sur"]:
        g = defaultdict(list)
        for r in D["sur"].values():
            p = r["key"].split("|"); g[(p[2], p[3])].append(r["succ"])
        add("discussion", "a distilled surrogate may transfer better (S4b: steered vs isotropic OARS)", None,
            "; ".join(f"{d}/{m} {fmt_cell(cell(L))}" for (d, m), L in sorted(g.items())))
    # ablations (appendix_moved.tex, Ablations paragraph)
    for ds in have:
        dflt = passive_det(D, ds, "TREMOR"); a0 = ablation(D, ds, "TREMOR")
        def var(v):
            return passive_det(D, ds, "TREMOR" if v == "reject only" else v), ablation(D, ds, v)
        s_, c_ = var("no label condition")
        add("appendix ablation", f"{ds}: no label condition, OARS-HSJA succeeds again (prose c10 70%, in 80%)", None,
            f"ASR {fmt_cell(c_)}; thr {s_['thr'] if s_ else '--'}; default ASR {fmt_cell(a0)}")
        spaces = ["logits instead of phi", "early layer instead of phi", "pixels instead of phi", "public encoder instead of phi"]
        sp = {v: var(v) for v in spaces}
        add("appendix ablation", f"{ds}: other spaces keep OARS-HSJA at or below 10%" + (" and raise false alarms above the default" if ds == "c10" else ""),
            all((c["rate"] or 0) <= 10 for _, c in sp.values()) and (ds != "c10" or all(s["vidfine"] > dflt["vidfine"] for s, _ in sp.values())),
            f"default FPR {dflt['vidfine']:.1f}%; " + "; ".join(f"{v.split(' ')[0]} FPR {s['vidfine']:.1f}% ASR {c['rate'] if c['n'] else '--'}" for v, (s, c) in sp.items()))
        ks = {v: var(v) for v in ["k=1", "k=3", "k=12"]}
        add("appendix ablation", f"{ds}: every attack detected for k 1 to 12; FPR range; ASR at most X",
            all(s["k"] == s["n"] for s, _ in ks.values()),
            "; ".join(f"{v} DR {s['k']}/{s['n']} FPR {s['vidfine']:.1f}% ASR {c['rate'] if c['n'] else '--'}" for v, (s, c) in ks.items()))
        s_, c_ = var("store every query")
        add("appendix ablation", f"{ds}: storing every query changes nothing measurable", None,
            f"FPR {s_['vidfine']:.2f}% vs {dflt['vidfine']:.2f}%, DR {s_['k']}/{s_['n']} vs {dflt['k']}/{dflt['n']}, ASR {fmt_cell(c_)} vs {fmt_cell(a0)}")
        sk = {v: var(v) for v in ["sketch d=16", "sketch d=256"]}
        add("appendix ablation", f"{ds}: sketch d 16 to 256 detect every attack; FPR range",
            all(s["k"] == s["n"] for s, _ in sk.values()),
            "; ".join(f"{v} DR {s['k']}/{s['n']} FPR {s['vidfine']:.1f}% ASR {c['rate'] if c['n'] else '--'}" for v, (s, c) in sk.items()))
        _, c_ = var("reject only")
        add("appendix ablation", f"{ds}: without quarantine rejection alone lets X% succeed, quarantine removes them", None,
            f"reject only {fmt_cell(c_)}; with quarantine {fmt_cell(a0)}")
    # errors
    errs = {rel: len(D["B"].errors(rel)) for rel in ["active/ledger.jsonl", "ablation/ledger.jsonl", "surrogate/ledger.jsonl", "coupling/floor_ledger.jsonl"]}
    add("all tables", "no failed run left in the ledgers", all(v == 0 for v in errs.values()), str(errs))
    return C


def extra_numbers(D):
    N = {}
    for ds in ("c10", "in"):
        if (ds, MAIN[ds]) not in D["passive"]:
            continue
        for d in DET_ORDER:
            s = passive_det(D, ds, d)
            if s is None:
                continue
            N[f"{ds}.{DKEY[d]}.dr.k"] = str(s["k"]); N[f"{ds}.{DKEY[d]}.dr.n"] = str(s["n"])
            N[f"{ds}.{DKEY[d]}.dr.lo"] = f"{s['lo']:.1f}"
        per = Counter((r["attack"]) for r in D["traces"].values() if r["ds"] == ds and r["victim"] == MAIN[ds])
        if per:
            N[f"{ds}.nsrc.min"] = str(min(per.values())); N[f"{ds}.nsrc.max"] = str(max(per.values()))
            N[f"{ds}.nruns.std"] = f"{sum(per.values()):,}"
        for a in ADAPT:
            for d in DEFS:
                c = adaptive(D, ds, d, a)
                if c["n"]:
                    base = f"{ds}.{AKEY[a]}.{DKEY[d]}"
                    N[base + ".asr"] = f"{c['rate']:.0f}"; N[base + ".k"] = str(c["k"]); N[base + ".n"] = str(c["n"])
                    N[base + ".lo"] = f"{c['lo']:.1f}"; N[base + ".hi"] = f"{c['hi']:.1f}"
        for var in ["TREMOR"] + ABL:
            c = ablation(D, ds, var)
            if c["n"]:
                k = f"{ds}.abl.{var.replace(' ', '').replace('=', '')}"
                N[k + ".asr"] = f"{c['rate']:.0f}"; N[k + ".n"] = str(c["n"]); N[k + ".hi"] = f"{c['hi']:.1f}"
    return N


def surrogate_table(D):
    if not D["sur"]:
        return None
    g = defaultdict(list)
    for r in D["sur"].values():
        p = r["key"].split("|"); g[(p[2], p[3])].append(r)
    agree = next(iter(D["sur"].values())).get("agree")
    rows = []
    for d in ["None", "Blacklight", "TREMOR"]:
        cells = []
        for m in ["iso", "surrogate"]:
            rr = g.get((d, m), [])
            c = cell([r["succ"] for r in rr])
            md = st.median(r["best"] for r in rr) if rr else float("nan")
            sg = st.median(r.get("sigma_mean", float("nan")) for r in rr) if rr else float("nan")
            cells += [f"{c['rate']:.0f}" if c["n"] else "--", f"{md:.2f}" if rr else "--", f"{sg:.2f}" if rr else "--"]
        name = {"None": "None", "Blacklight": "Blacklight", "TREMOR": r"\sys"}[d]
        rows.append(name + " & " + " & ".join(cells) + r" \\")
    n = min(len(v) for v in g.values())
    body = (r"""\begin{table}[t]
\caption{Distilled surrogate on CIFAR-10. The attacker trains a surrogate on """ + f"{100 * agree:.1f}" + r"""\% label agreement with the victim and steers its OARS noise into the surrogate's margin-null subspace, against isotropic OARS with the same budget. ASR (\%), median $L_2$ distance reached and median noise norm over """ + str(n) + r""" sources.}
\label{tab:surrogate}
\centering
\small
\setlength{\tabcolsep}{3.2pt}
\begin{tabular}{l rrr rrr}
\toprule
 & \multicolumn{3}{c}{isotropic OARS} & \multicolumn{3}{c}{surrogate-steered OARS} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Defense & ASR & $L_2$ & noise & ASR & $L_2$ & noise \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    return body


def main(argv):
    src, out = Path(argv[1]), Path(argv[2])
    out.mkdir(parents=True, exist_ok=True)
    if src.suffix == ".zip":
        root = out / "bundle"
        if not root.exists():
            with zipfile.ZipFile(src) as z:
                for m in z.namelist():                 # members are relative paths written by the notebook
                    if m.startswith("/") or ".." in Path(m).parts:
                        raise SystemExit(f"unsafe member {m}")
                z.extractall(root)
    else:
        root = src
    D = load(root)
    C = claims(D)
    N = extra_numbers(D)
    (out / "numbers_extra.tex").write_text("% Extra keys computed by paper_update_v4.py from the raw ledgers.\n" + "\n".join(
        r"\expandafter\def\csname gpu@" + k + r"\endcsname{" + v + "}" for k, v in sorted(N.items())) + "\n")
    rec = {"adaptive": [], "passive": [], "ablation": []}
    for ds in ("c10", "in"):
        for a in ADAPT:
            for d in DEFS:
                c = adaptive(D, ds, d, a)
                if c["n"]:
                    rec["adaptive"].append(dict(ds=ds, adapt=a, defense=d, **c))
        for d in DET_ORDER:
            s = passive_det(D, ds, d)
            if s:
                rec["passive"].append(dict(ds=ds, detector=d, **{k: v for k, v in s.items() if k != "per_attack"}))
        for var in ["TREMOR"] + ABL:
            c = ablation(D, ds, var)
            rec["ablation"].append(dict(ds=ds, variant=var, **c))
    json.dump(rec, open(out / "cells_recomputed.json", "w"), indent=1, default=float)
    t = surrogate_table(D)
    if t:
        (out / "tab_surrogate.tex").write_text(t)
    lines = ["# Claim check of the paper's prose against this result folder", "",
             f"result folder: {Path(root).name}", "", "| where | claim | status | evidence |", "|---|---|---|---|"]
    for w, txt, s, ev in C:
        lines.append(f"| {w} | {txt} | **{s}** | {ev} |")
    cnt = Counter(s for _, _, s, _ in C)
    lines += ["", f"HOLDS {cnt['HOLDS']}, BREAKS {cnt['BREAKS']}, CHECK {cnt['CHECK']}"]
    (out / "claims_report.md").write_text("\n".join(lines) + "\n")
    print(f"claims: {dict(cnt)}  extra keys: {len(N)}  surrogate table: {'yes' if t else 'no'}  -> {out}")
    for w, txt, s, ev in C:
        print(f"[{s:6s}] {txt}\n          {ev}")


if __name__ == "__main__":
    main(sys.argv)
