"""Part D: the evasion-information frontier. At HSJA boundary points, sweep the probe radius and
measure (i) how much boundary information a probe batch still carries (cosine between the
estimated and the true boundary normal) and (ii) whether each detector, at its benign-calibrated
threshold, would still raise an alarm on the batch."""
import sys, os, pickle, json
sys.path.insert(0, ".")
from common import *
from detect import NEG
import attacks as A

x_u8, y = load_cifar_test()
D = pickle.load(open(os.path.join(CACHE, "benign_sigs.pkl"), "rb"))
src, sk_v, sk_e = D["src"], D["sk_v"], D["sk_e"]
R = json.load(open(os.path.join(OUT, "toy_passive_results.json")))
OP = R[os.environ.get("OP_TAG", "lookalike@0.005")]
victim = load_model("resnet20"); enc = load_model("vgg13_bn")
cal_m = D["S"]["B1_calib"]["mar"]; TAU50 = float(np.quantile(cal_m, 0.5))

NB = int(os.environ.get("FR_NB", "16"))
M = 48
DELTAS = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 2.0, 4.0, 8.0]

def boundary_point(x0, y0, seed, budget=600):
    """Run HSJA for a fixed number of iterations that fits the budget and return its boundary point."""
    orc = A.Oracle(victim, y0, 10**9, keep=False)
    xb = A.hsja(orc, x0, rng=torch.Generator().manual_seed(seed), max_iter=4)
    return xb


def margin_grad(x, y0, yadv):
    x = x.clone().requires_grad_(True)
    l = victim(x[None])[0]
    m = l[y0] - l[yadv]
    g, = torch.autograd.grad(m, x)
    return g


def dct_basis_lowfreq(k=8):
    from scipy.fft import idctn
    B = []
    for c in range(3):
        for i in range(k):
            for j in range(k):
                Z = np.zeros((3, 32, 32), np.float32); Z[c, i, j] = 1.0
                B.append(idctn(Z, axes=(1, 2), norm="ortho"))
    B = np.stack(B).reshape(len(B), -1)
    return torch.from_numpy(B)


LF = dct_basis_lowfreq(8)  # 192 x 3072 orthonormal rows


def pairs_alarm(stat_pairs, k):
    """stat_pairs: boolean [M,M] evidence (i<j). Sequential processing: probe j alarms if it has >= k
    evidence partners among earlier probes. Returns 1 if any probe alarms."""
    ev = np.triu(stat_pairs, 1)
    cnt = ev.sum(0)
    return float((cnt >= k).any())


rows = []
from detect import blacklight_maxmatch
for bi in range(NB):
    idx = src[40 + bi]
    x0 = to_t(x_u8[idx][None])[0]; y0 = int(y[idx])
    try:
        xb = boundary_point(x0, y0, 7000 + bi)
    except Exception:
        xb = None
    if xb is None:
        continue
    with torch.no_grad():
        lb = victim(xb[None])[0]
    yadv = int(torch.topk(lb, 2).indices[0]) if int(lb.argmax()) != y0 else int(torch.topk(lb, 2).indices[1])
    nvec = margin_grad(xb, y0, yadv).flatten()
    nvec = nvec / nvec.norm()
    for basis in ["iso", "lowfreq"]:
        for dl in DELTAS:
            g = torch.Generator().manual_seed(bi * 100 + int(dl * 1000))
            if basis == "iso":
                u = torch.randn((M, 3072), generator=g)
            else:
                u = torch.randn((M, LF.shape[0]), generator=g) @ LF
            u = u / u.norm(dim=1, keepdim=True)
            P = (xb.flatten()[None] + dl * u).clamp(0, 1)
            uu = (P - xb.flatten()[None]) / dl
            X = P.view(M, 3, 32, 32)
            Lv, Hv = run_model(victim, X); Le, He = run_model(enc, X)
            lab = Lv.argmax(1); mar = margins_of(Lv)
            s = np.where(lab != y0, 1.0, -1.0)
            if abs(s.mean()) < 1:
                ghat = ((s - s.mean())[:, None] * uu.numpy()).mean(0)
            else:
                ghat = s.mean() * uu.numpy().mean(0)
            # sign convention: adversarial direction is -grad of (logit_y0 - logit_adv)
            cosv = float(np.dot(ghat, -nvec.numpy()) / (np.linalg.norm(ghat) + 1e-12))
            sv = sk_v(Hv); se = sk_e(He)
            Cv = sv @ sv.T; Ce = se @ se.T
            bl = blacklight_sig(X); ph = phash_sig(X)
            BLm = np.zeros((M, M), np.int32)
            for i in range(M):
                si_ = set(bl[i].tolist())
                for j in range(i + 1, M):
                    BLm[i, j] = len(si_.intersection(bl[j].tolist()))
            PHm = np.bitwise_count(np.bitwise_xor(ph[:, None], ph[None, :])).astype(np.int32)
            diff = lab[:, None] != lab[None, :]
            gate = (mar[:, None] <= TAU50) & (mar[None, :] <= TAU50)
            ev = {
                "Blacklight-style": BLm >= OP["Blacklight-style"]["thr"],
                "pHash (PIHA-style)": PHm <= OP["pHash (PIHA-style)"]["thr"],
                "Indep. encoder (SD/AdvQDet-style)": Ce >= OP["Indep. encoder (SD/AdvQDet-style)"]["thr"],
                "Victim sim. only": Cv >= OP["Victim sim. only"]["thr"],
                "TREMOR k=5": (Cv >= OP["TREMOR k=5"]["thr"]) & diff,
                "TREMOR k=5 mem50": (Cv >= OP["TREMOR k=5 mem50"]["thr"]) & diff & gate,
            }
            kk = {"TREMOR k=5": 5, "TREMOR k=5 mem50": 5}
            row = dict(bi=bi, basis=basis, delta=dl, cos=cosv, frac_adv=float((lab != y0).mean()))
            for name, E in ev.items():
                row[name] = pairs_alarm(E, kk.get(name, 1))
                row[name + "_pairfrac"] = float(np.triu(E, 1).sum() / (M * (M - 1) / 2))
            rows.append(row)
    log(f"frontier point {bi}: done")
json.dump(rows, open(os.path.join(OUT, "toy_frontier.json"), "w"))
# summary table
import collections
for basis in ["iso", "lowfreq"]:
    log("---- basis", basis)
    for dl in DELTAS:
        rr = [r for r in rows if r["basis"] == basis and r["delta"] == dl]
        if not rr:
            continue
        s = f"delta={dl:<6} cos={np.mean([r['cos'] for r in rr]):+.3f} adv={np.mean([r['frac_adv'] for r in rr]):.2f} | "
        for name in ["Blacklight-style", "pHash (PIHA-style)", "Indep. encoder (SD/AdvQDet-style)", "Victim sim. only", "TREMOR k=5", "TREMOR k=5 mem50"]:
            s += f"{name.split()[0][:9]}:{np.mean([r[name] for r in rr]):.2f} "
        log(s)
