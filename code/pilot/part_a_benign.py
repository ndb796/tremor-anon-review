"""Part A: build benign streams (calibration and test) and compute every detector signature."""
import sys, os, pickle
sys.path.insert(0, ".")
from common import *
import benign as B

t0 = time.time()
x_u8, y = load_cifar_test()
victim = load_model("resnet20")
enc = load_model("vgg13_bn")
rng = np.random.default_rng(2027)
perm = rng.permutation(len(y))
calib_pool, test_pool, rest = perm[:2500], perm[2500:5000], perm[5000:]

Lall, Hall = run_model(victim, to_t(x_u8))
pred_all = Lall.argmax(1); mar_all = margins_of(Lall)
log("victim acc (all 10k JPEG mirror):", round((pred_all == y).mean(), 4))

# attack sources: correctly classified, from the rest pool
src = [int(i) for i in rest if pred_all[i] == y[i]][:80]


def sigs(u8_list):
    X = to_t(np.stack(u8_list))
    Lv, Hv = run_model(victim, X)
    Le, He = run_model(enc, X)
    return dict(lab=Lv.argmax(1).astype(np.int64), mar=margins_of(Lv).astype(np.float32),
                hv=Hv.astype(np.float32), he=He.astype(np.float32),
                bl=blacklight_sig(X), ph=phash_sig(X), n=X.shape[0])


streams = {}
# B1 natural i.i.d.
streams["B1_calib"] = [x_u8[i] for i in calib_pool]
streams["B1_test"] = [x_u8[i] for i in test_pool]


def reuploads(pool, n_img, seed):
    r = np.random.default_rng(seed)
    items = []
    for i in r.choice(pool, size=n_img, replace=False):
        k = 1 + min(7, int(r.geometric(0.35)))
        items += [B.benign_edit(x_u8[i], r) for _ in range(k)]
    order = r.permutation(len(items))
    return [items[j] for j in order]


def videos(pool, n_img, seed):
    r = np.random.default_rng(seed)
    out = []
    for i in r.choice(pool, size=n_img, replace=False):
        out += B.video_burst(x_u8[i], r)
    return out


streams["B2_calib"] = reuploads(calib_pool, 200, 11)
streams["B3_calib"] = videos(calib_pool, 60, 12)
streams["B2_test"] = reuploads(test_pool, 200, 21)
streams["B3_test"] = videos(test_pool, 60, 22)

# B4: hardest benign, the lowest-margin natural images, re-uploaded and filmed
low = test_pool[np.argsort(mar_all[test_pool])[:70]]
r4 = np.random.default_rng(31)
b4 = []
for i in low:
    b4 += [B.benign_edit(x_u8[i], r4) for _ in range(5)]
    b4 += B.video_burst(x_u8[i], r4)
streams["B4_test"] = b4

# B5: explanation clients (occlusion and LIME-style masking)
r5 = np.random.default_rng(41)
b5 = []
for i in r5.choice(test_pool, size=15, replace=False):
    b5 += B.occlusion_client(x_u8[i])
    b5 += B.lime_client(x_u8[i], r5)
streams["B5_test"] = b5

# B6: benign optimiser with the service in the loop: lowest JPEG quality and lowest brightness
# that keep the original label (binary searches, i.e. benign boundary search)
r6 = np.random.default_rng(51)
b6 = []


def label_of(u8):
    with torch.no_grad():
        return int(victim(to_t(u8[None])).argmax(1)[0])


for i in r6.choice(test_pool, size=30, replace=False):
    base = x_u8[i]; y0 = label_of(base); b6.append(base)
    lo, hi = 1, 95
    while hi - lo > 1:
        mid = (lo + hi) // 2
        q = B.jpeg(base, mid); b6.append(q)
        if label_of(q) == y0:
            hi = mid
        else:
            lo = mid
    lo, hi = 0.05, 1.0
    for _ in range(7):
        mid = (lo + hi) / 2
        q = B.brightness(base, mid); b6.append(q)
        if label_of(q) == y0:
            hi = mid
        else:
            lo = mid
streams["B6_test"] = b6

S = {}
for k, v in streams.items():
    S[k] = sigs(v)
    log(f"stream {k}: {S[k]['n']} queries, label-changes-in-stream {(np.diff(S[k]['lab'])!=0).mean():.3f}, "
        f"median margin {np.median(S[k]['mar']):.2f}")

calib_feats = S["B1_calib"]["hv"]
sk_v = Sketch(calib_feats)            # victim sketch (keyed)
sk_e = Sketch(S["B1_calib"]["he"])    # independent encoder sketch
for k in S:
    S[k]["sv"] = sk_v(S[k]["hv"]); S[k]["se"] = sk_e(S[k]["he"])

with open(os.path.join(CACHE, "benign_sigs.pkl"), "wb") as f:
    pickle.dump(dict(S=S, sk_v=sk_v, sk_e=sk_e, src=src, test_pool=test_pool, calib_pool=calib_pool,
                     mar_all=mar_all, pred_all=pred_all), f)
log("part A done in", round(time.time() - t0, 1), "s")
