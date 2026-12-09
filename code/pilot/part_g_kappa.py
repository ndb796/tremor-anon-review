"""Part G: what does each evasion transform cost in decision noise, and which detectors does it
escape? At HSJA boundary points we apply attacker-side transforms and measure (a) the margin
noise they inject (logit units), (b) the decision fraction kappa of the feature displacement, and
(c) whether each detector would still match the transformed query to the original."""
import sys, os, pickle, json
sys.path.insert(0, ".")
from common import *
import attacks as A

x_u8, y = load_cifar_test()
D = pickle.load(open(os.path.join(CACHE, "benign_sigs.pkl"), "rb"))
src, sk_v, sk_e = D["src"], D["sk_v"], D["sk_e"]
R = json.load(open(os.path.join(OUT, "toy_passive_results.json")))
OP = R["lookalike@0.005"]
victim = load_model("resnet20"); enc = load_model("vgg13_bn"); sur = load_model("resnet56")
NB, M = 16, 24
W = victim.core.fc.weight.detach().numpy()


def T_noise(s):
    return lambda x, g: (x + s * A._unit(torch.randn(x.shape, generator=g))).clamp(0, 1)


def T_jpeg(q):
    import benign as B
    def f(x, g):
        u8 = (x.permute(0, 2, 3, 1).numpy() * 255).round().clip(0, 255).astype(np.uint8)
        return to_t(np.stack([B.jpeg(a, q) for a in u8]))
    return f


def T_quantflip(qstep=50):
    """Blacklight-targeted: move one pixel per 20-value window across its quantisation bin edge."""
    def f(x, g):
        xs = x.clone()
        flat = xs.permute(0, 2, 3, 1).reshape(xs.shape[0], -1)
        for i in range(flat.shape[0]):
            for st in range(0, flat.shape[1], 20):
                j = st + int(torch.randint(0, 20, (1,), generator=g))
                if j >= flat.shape[1]:
                    continue
                v = float(flat[i, j]) * 255
                lo = (v // qstep) * qstep
                tgt = lo - 0.5 if (v - lo) < qstep / 2 else lo + qstep + 0.5
                flat[i, j] = float(np.clip(tgt, 0, 255)) / 255
        return flat.view(xs.shape[0], 32, 32, 3).permute(0, 3, 1, 2).contiguous()
    return f


def T_rerender(px):
    def f(x, g):
        return A.rerender(px, 0.01, g)(x)
    return f


def T_blind(model, eps, keep):
    def f(x, g):
        return A.feature_blind(model, eps, 3, keep, g)(x)
    return f


TRANS = [("noise L2 0.03", T_noise(0.03)), ("noise L2 0.1", T_noise(0.1)), ("noise L2 0.3", T_noise(0.3)),
         ("JPEG q90", T_jpeg(90)), ("quant-bin flips", T_quantflip()), ("re-render 0.25px", T_rerender(0.25)),
         ("re-render 0.5px", T_rerender(0.5)), ("encoder blinding 0.1", T_blind(enc, 0.1, 0.0)),
         ("surrogate blinding 0.1", T_blind(sur, 0.1, 1.0))]

rows = []
for bi in range(NB):
    idx = src[40 + bi]
    x0 = to_t(x_u8[idx][None])[0]; y0 = int(y[idx])
    orc = A.Oracle(victim, y0, 10**9, keep=False)
    xb = A.hsja(orc, x0, rng=torch.Generator().manual_seed(7000 + bi), max_iter=4)
    if xb is None:
        continue
    # step slightly to the adversarial side so the reference label is the adversarial one
    X0 = xb[None].repeat(M, 1, 1, 1)
    L0, H0 = run_model(victim, X0[:1]); m0 = margins_of(L0)[0]; y_ref = int(L0.argmax(1)[0])
    s_ref = np.sort(L0[0]);
    ia, ib = np.argsort(L0[0])[-1], np.argsort(L0[0])[-2]
    w = W[ia] - W[ib]
    Le0, He0 = run_model(enc, X0[:1])
    sv0 = sk_v(H0)[0]; se0 = sk_e(He0)[0]
    bl0 = set(blacklight_sig(X0[:1])[0].tolist()); ph0 = phash_sig(X0[:1])[0]
    for tname, T in TRANS:
        g = torch.Generator().manual_seed(bi * 31 + len(tname))
        Xt = T(X0, g)
        Lt, Ht = run_model(victim, Xt); Let, Het = run_model(enc, Xt)
        dm = (Lt[:, ia] - Lt[:, ib]) - (L0[0, ia] - L0[0, ib])
        dphi = Ht - H0
        kappa2 = float(np.mean((dphi @ w) ** 2) / (np.dot(w, w) * np.mean(np.sum(dphi ** 2, 1)) + 1e-12))
        svt = sk_v(Ht); set_ = sk_e(Het)
        blt = blacklight_sig(Xt); pht = phash_sig(Xt)
        esc = {
            "Blacklight-style": float(np.mean([len(bl0.intersection(b.tolist())) < OP["Blacklight-style"]["thr"] for b in blt])),
            "pHash (PIHA-style)": float(np.mean([int(np.bitwise_count(np.bitwise_xor(ph0, p))) > OP["pHash (PIHA-style)"]["thr"] for p in pht])),
            "Indep. encoder (SD/AdvQDet-style)": float(np.mean(set_ @ se0 < OP["Indep. encoder (SD/AdvQDet-style)"]["thr"])),
            "Victim sim. only": float(np.mean(svt @ sv0 < OP["Victim sim. only"]["thr"])),
            "TREMOR k=5": float(np.mean(svt @ sv0 < OP["TREMOR k=5"]["thr"])),
        }
        l2 = float((Xt - X0).flatten(1).norm(dim=1).mean())
        rows.append(dict(bi=bi, t=tname, l2=l2, sigma_m=float(np.std(dm)), mean_abs_dm=float(np.mean(np.abs(dm))),
                         kappa2=kappa2, flip=float(np.mean(Lt.argmax(1) != y_ref)), **{"esc_" + k: v for k, v in esc.items()}))
    log(f"kappa point {bi} done")
json.dump(rows, open(os.path.join(OUT, "toy_kappa.json"), "w"))
log("transform | L2 | margin-noise std | kappa^2 | label flips | escape: BL pHash Enc VSim TREMOR")
for tname, _ in TRANS:
    rr = [r for r in rows if r["t"] == tname]
    log(f"{tname:24s} {np.mean([r['l2'] for r in rr]):.3f} {np.mean([r['sigma_m'] for r in rr]):.3f} "
        f"{np.mean([r['kappa2'] for r in rr]):.3f} {np.mean([r['flip'] for r in rr]):.2f} | "
        + " ".join(f"{np.mean([r['esc_' + k] for r in rr]):.2f}" for k in ["Blacklight-style", "pHash (PIHA-style)", "Indep. encoder (SD/AdvQDet-style)", "Victim sim. only", "TREMOR k=5"]))
