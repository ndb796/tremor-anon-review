"""Hard-label attacks (HSJA, Boundary) with query logging and evasion options (sandbox versions)."""
import math
import numpy as np
import torch
import torch.nn.functional as F


class Budget(Exception):
    pass


class Oracle:
    """Hard-label oracle over the victim. Logs every query that reaches the service (after the
    attacker's own evasion transform). Optionally consults an online defence (reject action)."""

    def __init__(self, victim, y0, budget, transform=None, defense=None, keep=True, x0=None):
        self.victim, self.y0, self.budget = victim, int(y0), int(budget)
        self.transform, self.defense, self.keep = transform, defense, keep
        self.x0 = x0
        self.best_adv = float("inf")     # closest submitted query that was answered adversarial
        self.n = 0
        self.logged = []          # float16 query tensors (what the service saw)
        self.rejected = 0

    def ask(self, x):
        """x: [B,3,32,32] -> bool tensor adversarial (label != y0). Rejected queries return None
        entries (only with an online defence)."""
        B = x.shape[0]
        if self.n + B > self.budget:
            B = self.budget - self.n
            if B <= 0:
                raise Budget()
            x = x[:B]
        xs = x if self.transform is None else self.transform(x)
        xs = xs.clamp(0, 1)
        with torch.no_grad():
            logits, h = self.victim.forward_all(xs)
        self.n += B
        if self.keep:
            self.logged.append(xs.detach().to(torch.float16))
        lab = logits.argmax(1)
        adv = lab != self.y0
        okt = None
        if self.defense is not None:
            ok = self.defense.observe(xs, logits, h)       # bool array, False = rejected
            self.rejected += int((~ok).sum())
            okt = torch.from_numpy(ok)
        if self.x0 is not None:
            good = adv if okt is None else (adv & okt)
            if bool(good.any()):
                dd = (xs[good] - self.x0[None]).flatten(1).norm(dim=1)
                self.best_adv = min(self.best_adv, float(dd.min()))
        return adv, okt

    def queries(self):
        return torch.cat(self.logged).float() if self.logged else torch.zeros(0, 3, 32, 32)


def _unit(v):
    n = v.flatten(1).norm(dim=1).clamp_min(1e-12)
    return v / n.view(-1, *([1] * (v.dim() - 1)))


def hsja(oracle, x0, max_iter=10**9, gamma=1.0, init_evals=100, max_evals=1000,
         delta_e=None, blind=0.0, rng=None, trace=None, state=None):
    """HopSkipJump (L2, untargeted) with two evasion knobs used by OARS-style attackers:
    delta_e fixes the probe radius (instead of the tiny default), blind adds isotropic noise of L2
    norm `blind` to every non-probe query (binary search, step search)."""
    g = rng or torch.Generator().manual_seed(0)
    d = x0.numel()
    theta = gamma / (d ** 1.5)
    shp = x0.shape

    _v = lambda z: z() if callable(z) else z

    def blind_noise(x):
        if _v(blind) <= 0:
            return x
        return (x + _v(blind) * _unit(torch.randn(x.shape, generator=g))).clamp(0, 1)

    def is_adv1(x):
        a, ok = oracle.ask(blind_noise(x[None]))
        return bool(a[0])

    # initialisation: uniform noise until adversarial
    x_init = None
    for _ in range(200):
        r = torch.rand(shp, generator=g)
        if is_adv1(r):
            x_init = r
            break
    if x_init is None:
        return None
    lo, hi = 0.0, 1.0
    while hi - lo > 0.01:
        mid = (lo + hi) / 2
        if is_adv1((1 - mid) * x0 + mid * x_init):
            hi = mid
        else:
            lo = mid
    x_adv = (1 - hi) * x0 + hi * x_init

    def bsearch(xa):
        lo, hi = 0.0, 1.0
        tol = max(theta, 1e-4 if _v(blind) > 0 else theta)
        while hi - lo > tol:
            mid = (lo + hi) / 2
            if is_adv1((1 - mid) * x0 + mid * xa):
                hi = mid
            else:
                lo = mid
        return (1 - hi) * x0 + hi * xa

    xb = bsearch(x_adv)
    dist = float((xb - x0).norm())
    if trace is not None:
        trace.append((oracle.n, dist))
    if state is not None:
        state["xb"] = xb.clone()
    t = 0
    while t < max_iter:
        t += 1
        if not (dist == dist) or dist < 1e-6:
            # degenerate state (the boundary point collapsed onto x0): restart from fresh noise
            x_init = None
            for _ in range(50):
                r = torch.rand(shp, generator=g)
                if is_adv1(r):
                    x_init = r
                    break
            if x_init is None:
                return xb
            xb = bsearch(x_init)
            dist = float((xb - x0).norm())
            if not (dist == dist) or dist < 1e-6:
                return xb
        delta = (math.sqrt(d) * theta * dist) if delta_e is None else max(float(_v(delta_e)), math.sqrt(d) * theta * dist)
        nev = int(min(init_evals * math.sqrt(t), max_evals))
        u = _unit(torch.randn((nev,) + tuple(shp), generator=g))
        probes = (xb[None] + delta * u).clamp(0, 1)
        u = (probes - xb[None]) / delta
        a, ok = oracle.ask(probes)
        n_eff = a.shape[0]
        u = u[:n_eff]
        s = a.float() * 2 - 1
        if ok is not None:
            s = s * ok.float()          # rejected probes carry no sign
        if abs(float(s.mean())) == 1.0:
            gr = s.mean() * u.mean(0)
        else:
            gr = ((s - s.mean()).view(-1, 1, 1, 1) * u).mean(0)
        gr = gr / gr.norm().clamp_min(1e-12)
        eps = dist / math.sqrt(t)
        found = False
        while True:
            xn = (xb + eps * gr).clamp(0, 1)
            if is_adv1(xn):
                found = True
                break
            eps /= 2.0
            if eps < 1e-6:
                break
        if found:
            xb = bsearch(xn)
        dist = float((xb - x0).norm())
        if trace is not None:
            trace.append((oracle.n, dist))
        if state is not None:
            state["xb"] = xb.clone()
    return xb


def boundary_attack(oracle, x0, max_steps=10**9, sph=0.05, src=0.05, rng=None, trace=None):
    """Brendel et al. Boundary Attack (L2), compact version with step adaptation."""
    g = rng or torch.Generator().manual_seed(0)
    shp = x0.shape

    def is_adv(xb):
        a, ok = oracle.ask(xb)
        return a

    x = None
    for _ in range(200):
        r = torch.rand(shp, generator=g)
        if bool(is_adv(r[None])[0]):
            x = r
            break
    if x is None:
        return None
    lo, hi = 0.0, 1.0
    while hi - lo > 0.01:
        mid = (lo + hi) / 2
        if bool(is_adv(((1 - mid) * x0 + mid * x)[None])[0]):
            hi = mid
        else:
            lo = mid
    x = (1 - hi) * x0 + hi * x
    succ_hist = []
    step = 0
    if trace is not None:
        trace.append((oracle.n, float((x - x0).norm())))
    while step < max_steps:
        step += 1
        diff = x0 - x
        dist = diff.norm()
        dh = diff / dist
        eta = torch.randn(shp, generator=g)
        eta = eta - (eta * dh).sum() * dh
        eta = eta / eta.norm() * sph * dist
        cand = x + eta
        cand = x0 + (cand - x0) * (dist / (cand - x0).norm())
        cand = cand + src * (x0 - cand)
        cand = cand.clamp(0, 1)
        ok = bool(is_adv(cand[None])[0])
        succ_hist.append(ok)
        if ok:
            x = cand
        if len(succ_hist) >= 10:
            r = np.mean(succ_hist[-10:])
            if r > 0.5:
                sph *= 1.3; src *= 1.3
            elif r < 0.2:
                sph /= 1.3; src /= 1.3
            succ_hist = []
        if trace is not None and step % 10 == 0:
            trace.append((oracle.n, float((x - x0).norm())))
    return x


# ----------------------------------------------------------------------------- evasion transforms
def rerender(max_shift=0.5, scale=0.01, gen=None):
    """Continuous re-rendering on a jittered grid: each query is resampled at a random sub-pixel
    offset and scale (bilinear interpolant as the continuous image representation)."""
    g = gen or torch.Generator().manual_seed(1)

    def T(x):
        B = x.shape[0]
        sh = (torch.rand(B, 2, generator=g) * 2 - 1) * max_shift * (2.0 / 32)
        sc = 1.0 + (torch.rand(B, generator=g) * 2 - 1) * scale
        th = torch.zeros(B, 2, 3)
        th[:, 0, 0] = sc; th[:, 1, 1] = sc
        th[:, :, 2] = sh
        grid = F.affine_grid(th, x.shape, align_corners=False)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border", align_corners=False)
    return T


def feature_blind(encoder, eps, steps=3, margin_keep=0.0, gen=None):
    """Per-query blinding: small L2 perturbation that pushes `encoder` features away from the
    clean query (white-box on the encoder). With margin_keep>0 it also penalises any change of
    the encoder's own top-2 logit margin (used with a surrogate of the victim)."""
    g = gen or torch.Generator().manual_seed(2)

    def T(x):
        x = x.detach()
        with torch.no_grad():
            l0, h0 = encoder.forward_all(x)
            s = torch.sort(l0, 1).values
            m0 = s[:, -1] - s[:, -2]
        eta = _unit(torch.randn(x.shape, generator=g)) * eps * 0.5
        for _ in range(steps):
            eta.requires_grad_(True)
            l, h = encoder.forward_all((x + eta).clamp(0, 1))
            obj = ((h - h0) ** 2).sum(1)
            if margin_keep > 0:
                s = torch.sort(l, 1).values
                obj = obj - margin_keep * ((s[:, -1] - s[:, -2]) - m0) ** 2
            gr, = torch.autograd.grad(obj.sum(), eta)
            with torch.no_grad():
                eta = eta + 0.5 * eps * _unit(gr)
                n = eta.flatten(1).norm(dim=1).clamp_min(1e-12)
                eta = eta * torch.clamp(eps / n, max=1.0).view(-1, 1, 1, 1)
        return (x + eta.detach()).clamp(0, 1)
    return T
