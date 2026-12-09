"""Distilled-surrogate evasion core. Validated standalone, then ported into the gpu2 notebook.

Idea: the attacker queries the victim for hard labels, trains a surrogate, and steers its evasion
noise into the surrogate's margin-null subspace (directions the surrogate says keep the label). If
the surrogate transfers, these directions keep the victim's label too, so the attacker hopes to move
the victim's representation (escape the TREMOR sketch) without paying decision noise. This file only
holds the reusable pieces: a small surrogate, hard-label distillation, and the steering projection."""
import torch, torch.nn as nn, torch.nn.functional as F


class SmallCNN(nn.Module):
    """A compact surrogate of a different shape than any victim in the zoo."""
    def __init__(self, nc=10, ch=3):
        super().__init__()
        def blk(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))
        self.body = nn.Sequential(blk(ch, 48), blk(48, 96), blk(96, 192))
        self.head = nn.Linear(192, nc)

    def forward(self, x):
        h = self.body(x).mean(dim=(2, 3))
        return self.head(h)


def distill_surrogate(victim_logits, pool_u8, to_t, dev="cpu", budget=8000, epochs=6, bs=256,
                      nc=10, log=print, seed=0):
    """Train a surrogate on the victim's hard labels over up to `budget` images of pool_u8 (uint8 NHWC).
    victim_logits(x) returns logits for a float tensor x in [0,1]. Returns the trained surrogate (eval)."""
    g = torch.Generator().manual_seed(seed)
    n = min(budget, len(pool_u8))
    idx = torch.randperm(len(pool_u8), generator=g)[:n]
    X = to_t(pool_u8[idx.numpy()]).to(dev)
    with torch.no_grad():
        Y = torch.cat([victim_logits(X[i:i + 500]).argmax(1) for i in range(0, len(X), 500)]).to(dev)
    sur = SmallCNN(nc=nc, ch=X.shape[1]).to(dev)
    opt = torch.optim.Adam(sur.parameters(), lr=2e-3, weight_decay=5e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        sur.train(); perm = torch.randperm(len(X), generator=g)
        tot = cor = 0
        for i in range(0, len(X), bs):
            b = perm[i:i + bs]; xb = X[b]
            # light augmentation so the surrogate generalizes past the queried points
            if torch.rand(1, generator=g).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad(); out = sur(xb); loss = F.cross_entropy(out, Y[b]); loss.backward(); opt.step()
            cor += (out.argmax(1) == Y[b]).sum().item(); tot += len(b)
        sched.step(); log(f"    distill epoch {ep+1}/{epochs}: surrogate fits victim labels {100*cor/tot:.1f}%")
    sur.eval()
    with torch.no_grad():
        agree = (sur(X).argmax(1) == Y).float().mean().item()
    log(f"    surrogate-victim agreement on queried pool: {100*agree:.1f}%")
    return sur, agree


def margin_grad(sur, x):
    """Gradient of the surrogate top-two logit margin w.r.t. the input, per sample."""
    x = x.clone().detach().requires_grad_(True)
    z = sur(x); t2 = z.topk(2, dim=1).values
    (t2[:, 0] - t2[:, 1]).sum().backward()
    return x.grad.detach()


def steer_noise(sur, pts, raw):
    """Project raw noise orthogonal to the surrogate margin direction at each point, so the move keeps
    the surrogate's label. pts, raw: (B,C,H,W). Returns steered noise of the same shape."""
    g = margin_grad(sur, pts)
    gf = g.flatten(1); rf = raw.flatten(1)
    gn = gf / (gf.norm(dim=1, keepdim=True) + 1e-12)
    rf = rf - (rf * gn).sum(1, keepdim=True) * gn
    return rf.view_as(raw)
