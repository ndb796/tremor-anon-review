"""Passive detector statistics over a query stream (each row only sees earlier rows)."""
from collections import defaultdict, Counter
import numpy as np
import torch

NEG = -1e9


def topk_earlier(V, k=8, start=0, labels=None, margins=None, tau=None, block=1024):
    """For rows i >= start: the k largest cosine similarities to earlier rows j < i.
    If labels is given, only label-disagreeing pairs count (witnesses). If tau is given, both
    margins must be <= tau. Returns float32 [N-start, k] sorted descending (NEG padded)."""
    N = V.shape[0]
    out = np.full((N - start, k), NEG, np.float32)
    Vt = torch.from_numpy(np.ascontiguousarray(V, dtype=np.float32))
    Lt = torch.from_numpy(labels) if labels is not None else None
    Mt = torch.from_numpy(margins.astype(np.float32)) if margins is not None else None
    for a in range(start, N, block):
        b = min(N, a + block)
        S = Vt[a:b] @ Vt[:b].T
        ii = torch.arange(a, b)[:, None]
        jj = torch.arange(0, b)[None, :]
        allow = jj < ii
        if Lt is not None:
            allow &= Lt[a:b, None] != Lt[None, :b]
        if tau is not None:
            allow &= (Mt[a:b, None] <= tau) & (Mt[None, :b] <= tau)
        S = S.masked_fill(~allow, NEG)
        kk = min(k, b)
        tv = torch.topk(S, k=kk, dim=1).values.numpy()
        out[a - start:b - start, :kk] = tv
    return out


def blacklight_maxmatch(sigs, start=0, cap=400):
    """For rows i >= start: max number of shared fingerprint hashes with any single earlier row."""
    N = sigs.shape[0]
    table = defaultdict(list)
    out = np.zeros(N - start, np.int32)
    for i in range(N):
        row = sigs[i]
        if i >= start:
            cnt = Counter()
            for h in row:
                lst = table.get(int(h))
                if lst:
                    cnt.update(lst[-cap:])
            out[i - start] = max(cnt.values()) if cnt else 0
        for h in set(int(v) for v in row):
            table[h].append(i)
    return out


def phash_kmin(H, k=8, start=0, block=2048):
    """For rows i >= start: the k smallest Hamming distances to earlier rows."""
    N = H.shape[0]
    out = np.full((N - start, k), 99, np.int32)
    for a in range(start, N, block):
        b = min(N, a + block)
        X = np.bitwise_xor(H[a:b, None], H[None, :b])
        D = np.bitwise_count(X).astype(np.int32)
        ii = np.arange(a, b)[:, None]; jj = np.arange(0, b)[None, :]
        D[jj >= ii] = 99
        kk = min(k, b)
        part = np.sort(np.partition(D, kk - 1, axis=1)[:, :kk], axis=1)
        out[a - start:b - start, :kk] = part
    return out


# ----------------------------------------------------------------------------- operating points
def alarms(det, stat, thr, k=1):
    """Boolean alarm per row for a detector statistic.
    det in {'bl'}: stat = max matches, alarm if >= thr.
    det in {'ph'}: stat = k smallest Hamming, alarm if stat[:, k-1] <= thr.
    otherwise: stat = k largest sims, alarm if stat[:, k-1] >= thr."""
    if det == "bl":
        return stat >= thr
    if det == "ph":
        return stat[:, k - 1] <= thr
    return stat[:, k - 1] >= thr
