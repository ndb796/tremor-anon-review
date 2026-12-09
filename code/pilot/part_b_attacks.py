"""Part B: run hard-label attacks (plain and evasive) against the undefended victim and log every
query for passive detector evaluation. Resumable: one pickle per (config, source)."""
import sys, os, pickle
sys.path.insert(0, ".")
from common import *
import attacks as A

x_u8, y = load_cifar_test()
D = pickle.load(open(os.path.join(CACHE, "benign_sigs.pkl"), "rb"))
src, sk_v, sk_e = D["src"], D["sk_v"], D["sk_e"]
victim = load_model("resnet20")
enc = load_model("vgg13_bn")
sur = load_model("resnet56")
TR = os.path.join(CACHE, "traces"); os.makedirs(TR, exist_ok=True)
BUDGET = int(os.environ.get("TOY_BUDGET", "1000"))

CONFIGS = [
    # name, attack, n_src, kwargs, transform factory
    ("hsja_plain", "hsja", 30, {}, None),
    ("boundary_plain", "boundary", 15, {}, None),
    ("hsja_coarse0.03", "hsja", 15, dict(delta_e=0.03, blind=0.03), None),
    ("hsja_coarse0.1", "hsja", 15, dict(delta_e=0.1, blind=0.1), None),
    ("hsja_coarse0.3", "hsja", 15, dict(delta_e=0.3, blind=0.3), None),
    ("hsja_coarse0.5", "hsja", 15, dict(delta_e=0.5, blind=0.5), None),
    ("hsja_coarse1.5", "hsja", 15, dict(delta_e=1.5, blind=1.5), None),
    ("hsja_coarse3.0", "hsja", 15, dict(delta_e=3.0, blind=3.0), None),
    ("hsja_rerender", "hsja", 15, {}, lambda s: A.rerender(0.5, 0.01, torch.Generator().manual_seed(100 + s))),
    ("hsja_encblind", "hsja", 8, {}, lambda s: A.feature_blind(enc, 0.5, 3, 0.0, torch.Generator().manual_seed(200 + s))),
    ("hsja_surblind", "hsja", 8, {}, lambda s: A.feature_blind(sur, 0.5, 3, 1.0, torch.Generator().manual_seed(300 + s))),
    ("hsja_encblind0.1", "hsja", 8, {}, lambda s: A.feature_blind(enc, 0.1, 3, 0.0, torch.Generator().manual_seed(400 + s))),
    ("hsja_surblind0.1", "hsja", 8, {}, lambda s: A.feature_blind(sur, 0.1, 3, 1.0, torch.Generator().manual_seed(500 + s))),
]


def signatures(X):
    Lv, Hv = run_model(victim, X)
    Le, He = run_model(enc, X)
    return dict(lab=Lv.argmax(1).astype(np.int64), mar=margins_of(Lv).astype(np.float32),
                sv=sk_v(Hv), se=sk_e(He), bl=blacklight_sig(X), ph=phash_sig(X), n=X.shape[0])


only = sys.argv[1:] if len(sys.argv) > 1 else None
for name, att, nsrc, kw, tf in CONFIGS:
    if only and name not in only:
        continue
    for si in range(nsrc):
        fn = os.path.join(TR, f"{name}__{si:03d}.pkl")
        if os.path.exists(fn):
            continue
        t0 = time.time()
        idx = src[si]
        x0 = to_t(x_u8[idx][None])[0]
        y0 = int(y[idx])
        orc = A.Oracle(victim, y0, BUDGET, transform=None if tf is None else tf(si), x0=x0)
        trace = []; st = {}
        g = torch.Generator().manual_seed(1000 + si)
        try:
            if att == "hsja":
                xb = A.hsja(orc, x0, rng=g, trace=trace, state=st, **kw)
            else:
                xb = A.boundary_attack(orc, x0, rng=g, trace=trace)
        except A.Budget:
            pass
        true_adv, true_dist = None, None
        if "xb" in st:
            with torch.no_grad():
                true_adv = bool(int(victim(st["xb"][None]).argmax(1)[0]) != y0)
            true_dist = float((st["xb"] - x0).norm())
        Q = orc.queries()
        sig = signatures(Q)
        # final adversarial check without budget (what the attacker ends with)
        dist_final = trace[-1][1] if trace else float("nan")
        res = dict(name=name, si=si, idx=idx, y0=y0, trace=trace, sig=sig, n=orc.n, dist_final=dist_final,
                   true_adv=true_adv, true_dist=true_dist, best_adv=orc.best_adv, secs=time.time() - t0)
        pickle.dump(res, open(fn, "wb"))
        log(f"{name} src{si:02d} q={orc.n} final_L2={dist_final:.3f} true_adv={true_adv} best_adv={orc.best_adv:.3f} t={time.time()-t0:.1f}s "
            f"labelflip_rate={(np.diff(sig['lab'])!=0).mean():.2f}")
log("part B done")
