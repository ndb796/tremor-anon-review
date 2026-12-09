"""Part E: online defences with a reject action against an OARS-style adaptive HSJA.
The adaptive attacker resamples every rejected query with more isotropic noise (doubling the
noise norm after a rejection, decaying it after acceptances), as OARS does, and keeps going."""
import sys, os, pickle, json
sys.path.insert(0, ".")
from common import *
import attacks as A

x_u8, y = load_cifar_test()
D = pickle.load(open(os.path.join(CACHE, "benign_sigs.pkl"), "rb"))
src, sk_v, sk_e = D["src"], D["sk_v"], D["sk_e"]
R = json.load(open(os.path.join(OUT, "toy_passive_results.json")))
OP = R[os.environ.get("OP_TAG", "lookalike@0.005")]
victim = load_model("resnet20"); enc = load_model("vgg13_bn")
HB = D["S"]["B1_test"]
NS = int(os.environ.get("ACT_NS", "10")); BUD = int(os.environ.get("ACT_BUDGET", "2000"))


class OnlineTremor:
    def __init__(self, rho, k, tau=None, cap=400000, quarantine=False):
        self.rho, self.k, self.tau, self.quarantine = rho, k, tau, quarantine
        self.alarmed = []
        d = HB["sv"].shape[1]
        self.V = np.zeros((cap, d), np.float32); self.L = np.zeros(cap, np.int64); self.M = np.zeros(cap, np.float32)
        n = 1500
        self.V[:n] = HB["sv"][:n]; self.L[:n] = HB["lab"][:n]; self.M[:n] = HB["mar"][:n]; self.n = n

    def observe(self, xs, logits, h):
        lab = logits.argmax(1).numpy(); s = torch.sort(logits, 1).values
        mar = (s[:, -1] - s[:, -2]).numpy(); v = sk_v(h.numpy())
        ok = np.ones(len(lab), bool)
        for i in range(len(lab)):
            sims = self.V[:self.n] @ v[i]
            m = (sims >= self.rho) & (self.L[:self.n] != lab[i])
            if self.tau is not None:
                m &= (self.M[:self.n] <= self.tau) & (mar[i] <= self.tau)
            if int(m.sum()) >= self.k:
                ok[i] = False
                if self.quarantine:
                    self.alarmed.append(v[i])
            elif self.quarantine and self.alarmed:
                if float((np.stack(self.alarmed[-2000:]) @ v[i]).max()) >= self.rho:
                    ok[i] = False
            self.V[self.n] = v[i]; self.L[self.n] = lab[i]; self.M[self.n] = mar[i]; self.n += 1
        return ok


class OnlineSim:
    """Similarity-only global detector in a given sketch space (encoder or victim)."""

    def __init__(self, space, thr, cap=400000):
        self.space, self.thr = space, thr
        base = HB["se"] if space == "enc" else HB["sv"]
        self.V = np.zeros((cap, base.shape[1]), np.float32); n = 1500
        self.V[:n] = base[:n]; self.n = n

    def observe(self, xs, logits, h):
        if self.space == "enc":
            with torch.no_grad():
                _, he = enc.forward_all(xs)
            v = sk_e(he.numpy())
        else:
            v = sk_v(h.numpy())
        ok = np.ones(v.shape[0], bool)
        for i in range(v.shape[0]):
            if self.n and float((self.V[:self.n] @ v[i]).max()) >= self.thr:
                ok[i] = False
            self.V[self.n] = v[i]; self.n += 1
        return ok


class OnlineBlacklight:
    def __init__(self, thr):
        self.thr = thr; self.table = {}; self.n = 0
        for row in HB["bl"][:1500]:
            self._add(row)

    def _add(self, row):
        for hsh in set(int(v) for v in row):
            self.table.setdefault(hsh, []).append(self.n)
        self.n += 1

    def observe(self, xs, logits, h):
        sig = blacklight_sig(xs)
        ok = np.ones(sig.shape[0], bool)
        from collections import Counter
        for i in range(sig.shape[0]):
            c = Counter()
            for hsh in sig[i]:
                lst = self.table.get(int(hsh))
                if lst:
                    c.update(lst[-400:])
            if c and max(c.values()) >= self.thr:
                ok[i] = False
            self._add(sig[i])
        return ok


class AdaptiveOracle:
    """OARS-style wrapper. Phase 1 probes the defence with the clean source and noisy copies of it
    to find the smallest noise norm that is not flagged. Phase 2 adds that noise to every query,
    resamples a rejected query with 1.5x more noise (capped), and decays back towards the
    phase-1 level after accepted batches."""

    def __init__(self, base, gen, x0, tries=4, cap=2.0):
        self.base, self.g, self.tries, self.cap = base, gen, tries, cap
        self.sigma0 = self._phase1(x0)
        self.sigma = self.sigma0
        self.sig_sum, self.sig_n, self.sig_max = 0.0, 0, self.sigma0

    @property
    def n(self):
        return self.base.n

    def _phase1(self, x0):
        self.base.ask(x0[None])
        s = 0.005
        while s < self.cap:
            xq = (x0[None] + s * A._unit(torch.randn((1,) + tuple(x0.shape), generator=self.g))).clamp(0, 1)
            a, ok = self.base.ask(xq)
            if ok is None or bool(ok[0]):
                return s * 1.2
            s *= 1.6
        return self.cap

    def ask(self, x):
        B = x.shape[0]
        out = torch.zeros(B, dtype=torch.bool)
        pend = torch.arange(B)
        sig = self.sigma
        for _ in range(self.tries):
            if len(pend) == 0:
                break
            xq = (x[pend] + sig * A._unit(torch.randn(x[pend].shape, generator=self.g))).clamp(0, 1)
            adv, ok = self.base.ask(xq)
            self.sig_sum += sig * adv.shape[0]; self.sig_n += adv.shape[0]; self.sig_max = max(self.sig_max, sig)
            n_eff = adv.shape[0]
            pend = pend[:n_eff]
            if ok is None:
                out[pend] = adv; pend = pend[:0]; break
            out[pend[ok]] = adv[ok]
            rej = ~ok
            pend = pend[rej]
            if rej.any():
                sig = min(sig * 1.5, self.cap)
        if len(pend):   # still rejected: no information, the attacker guesses
            out[pend] = torch.rand(len(pend), generator=self.g) < 0.5
            self.sigma = min(sig, self.cap)
        else:
            self.sigma = max(self.sigma0, 0.9 * sig)
        return out, None


class SmartOARS(AdaptiveOracle):
    """OARS that tunes the attack instead of adding blind noise on top of it: HSJA spreads its probes at
    radius sigma and adds noise sigma to its other queries (passed in as callables). The wrapper only
    calibrates sigma, raises it on rejections, decays it after accepted batches and resamples rejected
    queries with extra noise."""

    def ask(self, x):
        B = x.shape[0]; out = torch.zeros(B, dtype=torch.bool); pend = torch.arange(B); sig = self.sigma; first = True
        for _ in range(self.tries):
            if len(pend) == 0:
                break
            xq = x[pend] if first else (x[pend] + sig * A._unit(torch.randn(x[pend].shape, generator=self.g))).clamp(0, 1)
            adv, ok = self.base.ask(xq)
            self.sig_sum += sig * adv.shape[0]; self.sig_n += adv.shape[0]; self.sig_max = max(self.sig_max, sig)
            pend = pend[:adv.shape[0]]
            if ok is None:
                out[pend] = adv; pend = pend[:0]; break
            out[pend[ok]] = adv[ok]; rej = ~ok; pend = pend[rej]; first = False
            if rej.any():
                sig = min(sig * 1.5, self.cap)
        if len(pend):
            out[pend] = torch.rand(len(pend), generator=self.g) < 0.5
            self.sigma = min(sig, self.cap)
        else:
            self.sigma = max(self.sigma0, 0.9 * sig) if not first else max(self.sigma0, 0.97 * self.sigma)
        return out, None


def true_check(xb, y0):
    with torch.no_grad():
        return int(victim(xb[None]).argmax(1)[0]) != y0


SETUPS = {
    "none+HSJA": (None, False),
    "Blacklight+OARS-HSJA": ("bl", True),
    "IndepEnc+OARS-HSJA": ("enc", True),
    "TREMOR+HSJA": ("tremor", False),
    "TREMOR+OARS-HSJA": ("tremor", True),
    "TREMORq+OARS-HSJA": ("tremorq", True),
    "Blacklight+SOARS-HSJA": ("bl", "smart"),
    "IndepEnc+SOARS-HSJA": ("enc", "smart"),
    "TREMORq+SOARS-HSJA": ("tremorq", "smart"),
    "none+SOARS-HSJA": (None, "smart"),
}
res_fn = os.path.join(OUT, os.environ.get("ACT_OUT", "toy_active_v3.json"))
for _w in [0.001, 0.003, 0.01, 0.03, 0.1]:
    SETUPS[f"TREMORq_w{_w}+OARS-HSJA"] = (f"tremorq_w{_w}", True)
    SETUPS[f"TREMORq_w{_w}+SOARS-HSJA"] = (f"tremorq_w{_w}", "smart")
_sel = os.environ.get("ACT_SETUPS")
if _sel:
    SETUPS = {k: v for k, v in SETUPS.items() if k in _sel.split(",")}
RES = json.load(open(res_fn)) if os.path.exists(res_fn) else {}
for setup, (dname, adaptive) in SETUPS.items():
    RES.setdefault(setup, {})
    for si in range(NS):
        if str(si) in RES[setup]:
            continue
        idx = src[60 + si]; x0 = to_t(x_u8[idx][None])[0]; y0 = int(y[idx])
        if dname == "bl":
            dfn = OnlineBlacklight(OP["Blacklight-style"]["thr"])
        elif dname == "enc":
            dfn = OnlineSim("enc", OP["Indep. encoder (SD/AdvQDet-style)"]["thr"])
        elif dname == "tremor":
            dfn = OnlineTremor(OP["TREMOR k=5"]["thr"], 5)
        elif dname == "tremorq":
            dfn = OnlineTremor(OP["TREMOR k=5"]["thr"], 5, quarantine=True)
        elif dname is not None and dname.startswith("tremorq_w"):
            dfn = OnlineTremor(1.0 - float(dname[len("tremorq_w"):]), 5, quarantine=True)
        else:
            dfn = None
        base = A.Oracle(victim, y0, BUD, defense=dfn, keep=False, x0=x0)
        if adaptive == "smart":
            orc = SmartOARS(base, torch.Generator().manual_seed(900 + si), x0)
        else:
            orc = AdaptiveOracle(base, torch.Generator().manual_seed(900 + si), x0) if adaptive else base
        tr = []; st = {}
        t0 = time.time()
        kw = dict(delta_e=(lambda: orc.sigma), blind=(lambda: orc.sigma)) if adaptive == "smart" else {}
        try:
            A.hsja(orc, x0, rng=torch.Generator().manual_seed(800 + si), trace=tr, state=st, **kw)
        except A.Budget:
            pass
        dist = tr[-1][1] if tr else float("nan")
        really_adv = bool(true_check(st["xb"], y0)) if "xb" in st else False
        RES[setup][str(si)] = dict(dist=dist, adv=really_adv, best_adv=base.best_adv, rejected=int(base.rejected), queries=int(base.n),
                                   sigma=(orc.sigma if adaptive else 0.0), sigma_mean=(orc.sig_sum / max(1, orc.sig_n) if adaptive else 0.0), sigma_max=(orc.sig_max if adaptive else 0.0), secs=time.time() - t0)
        json.dump(RES, open(res_fn, "w"), indent=1)
        log(f"{setup} src{si} final_L2={dist:.3f} rejected={base.rejected} sigma={RES[setup][str(si)]['sigma']:.3f}")
for setup in RES:
    d = [min(v["dist"] if v.get("adv", True) else float("inf"), v.get("best_adv", float("inf"))) for v in RES[setup].values()]
    rj = [v["rejected"] for v in RES[setup].values()]
    log(f"{setup:24s} median final L2 (inf if not adversarial) {np.median(d):.3f} | succ@0.5 {np.mean([x<=0.5 for x in d]):.2f} | "
        f"succ@1.0 {np.mean([x<=1.0 for x in d]):.2f} | succ@2.0 {np.mean([x<=2.0 for x in d]):.2f} | median rejected {np.median(rj):.0f}")
