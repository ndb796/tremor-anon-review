"""Additional hard-label attacks in compact, batched form: Sign-OPT, GeoDA, SurFree, RayS, and a
DCT-subspace HSJA (QEBA-style). All use oracle.ask(x) -> (adv_bool, ok_or_None)."""
import math
import numpy as np
import torch
import torch.nn.functional as F


def _unit(v):
    n = v.flatten(1).norm(dim=1).clamp_min(1e-12)
    return v / n.view(-1, *([1] * (v.dim() - 1)))


def _adv1(oracle, x):
    a, ok = oracle.ask(x[None])
    return bool(a[0])


def dct_basis(h, w, k, c=3, device="cpu"):
    """Orthonormal low-frequency 2D-DCT basis (k x k per channel) as a [c*k*k, c*h*w] matrix."""
    def dct_mat(n):
        i = torch.arange(n, dtype=torch.float64)
        M = torch.cos(math.pi * (2 * i[None, :] + 1) * i[:, None] / (2 * n))
        M[0] *= 1 / math.sqrt(2)
        return (M * math.sqrt(2 / n)).float()
    Dh, Dw = dct_mat(h)[:k], dct_mat(w)[:k]                 # k x h, k x w
    B2 = torch.einsum("ai,bj->abij", Dh, Dw).reshape(k * k, h * w)
    out = torch.zeros(c * k * k, c * h * w)
    for ch in range(c):
        out[ch * k * k:(ch + 1) * k * k, ch * h * w:(ch + 1) * h * w] = B2
    return out.to(device)


# ----------------------------------------------------------------------------- Sign-OPT (L2)
def sign_opt(oracle, x0, y0=None, K=200, alpha=0.2, beta=0.001, n_init=100, rng=None, trace=None, state=None,
             max_iter=10**9):
    g = rng or torch.Generator().manual_seed(0)
    shp = x0.shape

    def g_fine(theta, init_lbd, tol=1e-3):
        """distance to the boundary along unit direction theta (None if not adversarial within 50)."""
        lbd = init_lbd
        if not _adv1(oracle, (x0 + lbd * theta).clamp(0, 1)):
            hi = lbd * 1.05
            while not _adv1(oracle, (x0 + hi * theta).clamp(0, 1)):
                hi *= 1.05
                if hi > 50:
                    return None
            lo = hi / 1.05
        else:
            hi = lbd
            lo = lbd * 0.99
            while _adv1(oracle, (x0 + lo * theta).clamp(0, 1)):
                lo *= 0.99
                if lo < 1e-4:
                    break
        while hi - lo > tol:
            mid = (lo + hi) / 2
            if _adv1(oracle, (x0 + mid * theta).clamp(0, 1)):
                hi = mid
            else:
                lo = mid
        return hi

    best_th, best_g = None, float("inf")
    for _ in range(n_init):
        th = torch.randn(shp, generator=g)
        if _adv1(oracle, (x0 + th).clamp(0, 1)):
            nrm = float(th.norm()); th = th / nrm
            lbd = g_fine(th, nrm)
            if lbd is not None and lbd < best_g:
                best_th, best_g = th, lbd
    if best_th is None:
        return None
    theta, gth = best_th, best_g
    if trace is not None:
        trace.append((oracle.n, gth))
    if state is not None:
        state["xb"] = (x0 + gth * theta).clamp(0, 1)
    it = 0
    while it < max_iter:
        it += 1
        U = torch.randn((K,) + tuple(shp), generator=g)
        new = theta[None] + beta * U
        new = _unit(new)
        a, ok = oracle.ask((x0[None] + gth * new).clamp(0, 1))
        s = torch.where(a, -1.0, 1.0)[: U.shape[0]]
        if ok is not None:
            s = s * ok.float()
        ghat = (s.view(-1, 1, 1, 1) * U[: s.shape[0]]).mean(0)
        moved = False
        lr = alpha
        for _ in range(8):
            cand = theta - lr * ghat
            cand = cand / cand.norm()
            if _adv1(oracle, (x0 + gth * cand).clamp(0, 1)):
                newg = g_fine(cand, gth)
                if newg is not None and newg < gth:
                    theta, gth, moved = cand, newg, True
                    break
            lr /= 2
        if not moved:
            beta *= 0.5
            if beta < 1e-6:
                beta = 1e-3
        if trace is not None:
            trace.append((oracle.n, gth))
        if state is not None:
            state["xb"] = (x0 + gth * theta).clamp(0, 1)
    return (x0 + gth * theta).clamp(0, 1)


# ----------------------------------------------------------------------------- GeoDA (L2)
def geoda(oracle, x0, n0=60, grow=1.2, sub_k=None, rng=None, trace=None, state=None, max_iter=10**9):
    """Estimate the boundary normal at the current boundary point with low-frequency probes, then
    jump from x0 along the normal and binary-search the new boundary point (Rahmati et al.)."""
    g = rng or torch.Generator().manual_seed(0)
    shp = x0.shape
    C, H, W = shp
    k = sub_k or max(4, H // 4)
    Bm = dct_basis(H, W, k, C)
    x_init = None
    for _ in range(200):
        r = torch.rand(shp, generator=g)
        if _adv1(oracle, r):
            x_init = r; break
    if x_init is None:
        return None

    def bsearch(a, b, tol=1e-3):   # a clean, b adversarial (points)
        lo, hi = 0.0, 1.0
        while hi - lo > tol:
            mid = (lo + hi) / 2
            if _adv1(oracle, ((1 - mid) * a + mid * b).clamp(0, 1)):
                hi = mid
            else:
                lo = mid
        return ((1 - hi) * a + hi * b).clamp(0, 1)

    xb = bsearch(x0, x_init)
    best = xb; bd = float((xb - x0).norm())
    if trace is not None:
        trace.append((oracle.n, bd))
    if state is not None:
        state["xb"] = best.clone()
    normal = torch.zeros(shp)
    n = n0
    it = 0
    while it < max_iter:
        it += 1
        delta = 0.02 * max(bd, 1e-3)
        Z = torch.randn((int(n), Bm.shape[0]), generator=g) @ Bm
        U = _unit(Z.view(int(n), *shp))
        a, ok = oracle.ask((xb[None] + delta * U).clamp(0, 1))
        s = torch.where(a, 1.0, -1.0)[: U.shape[0]]
        if ok is not None:
            s = s * ok.float()
        normal = normal + (s.view(-1, 1, 1, 1) * U[: s.shape[0]]).sum(0)
        nd = normal / normal.norm().clamp_min(1e-12)
        # jump from x0 along the normal until adversarial, then binary search back to x0
        r = bd
        found = None
        for _ in range(12):
            cand = (x0 + r * nd).clamp(0, 1)
            if _adv1(oracle, cand):
                found = cand; break
            r *= 1.5
        if found is not None:
            xb_new = bsearch(x0, found)
            dn = float((xb_new - x0).norm())
            xb = xb_new
            if dn < bd:
                best, bd = xb_new, dn
        n *= grow
        if trace is not None:
            trace.append((oracle.n, bd))
        if state is not None:
            state["xb"] = best.clone()
    return best


# ----------------------------------------------------------------------------- SurFree (L2)
def surfree(oracle, x0, sub_k=None, n_theta=4, rng=None, trace=None, state=None, max_iter=10**9):
    """Geometric search on circles through x0 and the current adversarial point, in random
    low-frequency directions orthogonal to the current direction (Maho et al.)."""
    g = rng or torch.Generator().manual_seed(0)
    shp = x0.shape
    C, H, W = shp
    k = sub_k or max(4, H // 2)
    Bm = dct_basis(H, W, k, C)
    x_init = None
    for _ in range(200):
        r = torch.rand(shp, generator=g)
        if _adv1(oracle, r):
            x_init = r; break
    if x_init is None:
        return None
    lo, hi = 0.0, 1.0
    while hi - lo > 1e-3:
        mid = (lo + hi) / 2
        if _adv1(oracle, ((1 - mid) * x0 + mid * x_init).clamp(0, 1)):
            hi = mid
        else:
            lo = mid
    xa = ((1 - hi) * x0 + hi * x_init).clamp(0, 1)
    eps = float((xa - x0).norm())
    if trace is not None:
        trace.append((oracle.n, eps))
    if state is not None:
        state["xb"] = xa.clone()
    used = []
    it = 0
    while it < max_iter:
        it += 1
        u = (xa - x0).flatten(); u = u / u.norm()
        v = (torch.randn(Bm.shape[0], generator=g) @ Bm)
        v = v - (v @ u) * u
        for w in used[-10:]:
            v = v - (v @ w) * w
        v = v / v.norm().clamp_min(1e-12)
        used.append(v)

        def z(th):
            return (x0.flatten() + eps * math.cos(th) * (math.cos(th) * u + math.sin(th) * v)).view(shp).clamp(0, 1)
        thetas = []
        for i in range(n_theta, 0, -1):
            t = (math.pi / 2) * i / (n_theta + 1)
            thetas += [t, -t]
        th_star = None
        for t in sorted(thetas, key=lambda q: -abs(q)):
            if _adv1(oracle, z(t)):
                th_star = t; break
        if th_star is not None:
            lo_t, hi_t = abs(th_star), min(abs(th_star) + (math.pi / 2) / (n_theta + 1), math.pi / 2 - 1e-3)
            sgn = 1 if th_star > 0 else -1
            for _ in range(6):
                mid = (lo_t + hi_t) / 2
                if _adv1(oracle, z(sgn * mid)):
                    lo_t = mid
                else:
                    hi_t = mid
            xa = z(sgn * lo_t)
            eps = float((xa - x0).norm())
        if trace is not None:
            trace.append((oracle.n, eps))
        if state is not None:
            state["xb"] = xa.clone()
    return xa


# ----------------------------------------------------------------------------- RayS (Linf)
def rays(oracle, x0, rng=None, trace=None, state=None, max_iter=10**9):
    """Hierarchical sign-block search for the Linf ray with the smallest boundary radius."""
    g = rng or torch.Generator().manual_seed(0)
    shp = x0.shape
    n = x0.numel()
    d = torch.ones(n)

    def is_adv_r(dvec, r):
        return _adv1(oracle, (x0 + r * dvec.view(shp)).clamp(0, 1))

    def search(dvec, r_hi):
        if not is_adv_r(dvec, r_hi):
            return None
        lo, hi = 0.0, r_hi
        while hi - lo > 1e-3:
            mid = (lo + hi) / 2
            if is_adv_r(dvec, mid):
                hi = mid
            else:
                lo = mid
        return hi

    r_best = search(d, 1.0)
    if r_best is None:
        d = torch.where(torch.rand(n, generator=g) < 0.5, -1.0, 1.0)
        r_best = search(d, 1.0) or 1.0
    if trace is not None:
        trace.append((oracle.n, r_best))
    if state is not None:
        state["xb"] = (x0 + r_best * d.view(shp)).clamp(0, 1)
    s, blk = 0, 0
    it = 0
    while it < max_iter:
        it += 1
        nb = 2 ** s
        bl = max(1, n // nb)
        a, b = blk * bl, min(n, (blk + 1) * bl)
        cand = d.clone(); cand[a:b] *= -1
        if is_adv_r(cand, r_best):
            nr = search(cand, r_best)
            if nr is not None and nr < r_best:
                d, r_best = cand, nr
        blk += 1
        if blk >= nb:
            blk = 0
            s = min(s + 1, int(math.log2(n)))
        if trace is not None:
            trace.append((oracle.n, r_best))
        if state is not None:
            state["xb"] = (x0 + r_best * d.view(shp)).clamp(0, 1)
    return (x0 + r_best * d.view(shp)).clamp(0, 1)
