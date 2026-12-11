# %% [md]
# # TREMOR v28 보충 실험 (12-10 체크리스트 대응)
#
# v27 노트북의 정의 셀(모델, 데이터, 공격, 방어, 보정)을 그대로 가져오고, 그 뒤에 보충 실험만 붙인 노트북입니다.
# `build_v28.py` 가 `tremor_v27_oneshot.ipynb` 에서 자동으로 만듭니다. 직접 고치지 말고 `v28_cells.py` 를 고친 뒤 다시 빌드하세요.
#
# v27 과 달라지는 점
# - **Sign-OPT 초기화 수정** (v18.4 의 `SIGNOPT_FIX` 와 같은 코드). 예전 초기화는 `SignOPTold` 로 남겨 질의 소모량을 비교합니다.
# - **None 열 직접 실행.** 모든 적응형 행을 방어 없이 직접 돌립니다 (Feature blinding 포함). S2 기록을 재사용하지 않습니다.
# - **촘촘한 rho 격자 (0.001 간격)** 로 TREMOR 와 변형을 다시 보정하고, v27 격자(0.01) 값과 나란히 저장합니다.
# - **key 교체 실험**, **D.5 입력값(GPU)**, **큰 저장소 오탐(본 실행의 rho)**, **kappa / frontier 재측정**.
# - 워커 여러 개가 한 폴더를 나눠 쓰는 shard 실행 (`runpod/run_v28.sh`).
#
# 실행: RunPod 에서 `bash runpod/run_v28.sh cifar 6` 또는 `bash runpod/run_v28.sh imagenet 2`. Jupyter 에서는 Run All.

# %% [config]
# === v28 설정. 환경변수로 바꿉니다 (run_v28.sh 머리말 참고). 이 셀이 v27 의 첫 설정 셀을 대신합니다. ===
import os, time, json
V28_QUICK = os.environ.get("V28_QUICK", "0") == "1"          # 소스 2개, 질의 1,000개짜리 끝까지 도는 점검 실행
_WORKROOT = os.environ.get("TREMOR_WORK") or ("/workspace/tremor" if os.path.isdir("/workspace") else os.path.expanduser("~/work"))
os.makedirs(_WORKROOT, exist_ok=True)
_SEL0 = os.environ.setdefault("TREMOR_DATASETS", "cifar").strip().lower()
_TAG0 = {"cifar": "c10", "c10": "c10", "imagenet": "in", "in": "in"}.get(_SEL0, "both")
os.environ.setdefault("TREMOR_OUT", os.path.join(_WORKROOT, f"tremor_runs_v28_{_TAG0}" + ("_quick" if V28_QUICK else "")))
os.environ.setdefault("TREMOR_DATA", os.path.join(_WORKROOT, "tremor_data_v1"))
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
os.environ["TREMOR_IMPORT"] = ""
os.makedirs(os.environ["TREMOR_OUT"], exist_ok=True)
# 마감 시각은 실행 폴더에 한 번 적어 두고 모든 프로세스(워커 포함)가 같이 씁니다. 다시 정하려면 V28_RESET_CLOCK=1.
_dlf = os.path.join(os.environ["TREMOR_OUT"], "v28_deadline.json")
if os.environ.get("V28_RESET_CLOCK", "0") == "1" or not os.path.exists(_dlf):
    _bh = float(os.environ.get("V28_BUDGET_H", "2" if V28_QUICK else "24"))
    json.dump({"deadline": time.time() + _bh * 3600.0, "budget_h": _bh, "set": time.strftime("%Y-%m-%d %H:%M:%S")}, open(_dlf + ".tmp", "w"))
    os.replace(_dlf + ".tmp", _dlf)
_left_h = (json.load(open(_dlf))["deadline"] - time.time()) / 3600.0
if _left_h < 0.05:
    print(f"[v28] 마감이 지났습니다 ({_left_h:.2f} h). V28_RESET_CLOCK=1 V28_BUDGET_H=<시간> 으로 다시 정하세요. 보고서 단계만 돕니다.")
os.environ["TREMOR_BUDGET_H"] = f"{max(0.05, _left_h):.3f}"
print(f"TREMOR v28 supplement | dataset={_SEL0} | OUT={os.environ['TREMOR_OUT']} | DATA={os.environ['TREMOR_DATA']} | "
      f"time left {_left_h:.2f} h | quick={V28_QUICK}")

# %% [code]
# ==============================================================================================
# v28-1. Overrides of the v27 definitions: time budget, datasets, shard-aware ledger, Sign-OPT fix,
# adaptive_run with a direct None column, key rotation.
# ==============================================================================================
RUN_NAME = "tremor_v28_supp"
_sh = os.environ.get("TREMOR_SHARD", "").strip()
SHARD_I, SHARD_N = (int(_sh.split("/")[0]), int(_sh.split("/")[1])) if _sh else (0, 1)
assert 0 <= SHARD_I < SHARD_N, f"bad TREMOR_SHARD={_sh!r}"
SHARDED = SHARD_N > 1
SHARD_TAG = f".s{SHARD_I}of{SHARD_N}" if SHARDED else ""
PHASES = [s.strip() for s in os.environ.get("V28_PHASES", "").split(",") if s.strip()]   # empty = all
MAX_TIER = int(os.environ.get("V28_MAX_TIER", "99"))
if SHARDED:
    LOGF = open(OUT / "logs" / f"run_log{SHARD_TAG}.txt", "a", buffering=1)


def mine(j):
    return int(j) % SHARD_N == SHARD_I


def status(stage, **kw):
    """v28: one status file per worker. In v27 every process wrote status.json.tmp, so two workers could rename the
    same file at the same moment and one of them stopped its phase with 'No such file or directory' (12-09 run).
    A failure to write the status never stops a run."""
    st = {"stage": stage, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_h": round((time.time() - T0) / 3600, 3),
          "left_total_h": round(time_left() / 3600, 3)}
    st.update(kw)
    try:
        tmp = OUT / f"status{SHARD_TAG}.json.tmp{os.getpid()}"
        json.dump(st, open(tmp, "w"), indent=1)
        os.replace(tmp, OUT / f"status{SHARD_TAG}.json")
    except Exception as e:
        print(f"status file not written: {e}", flush=True)


# no per-stage shares in v28: the job order (tiers) sets the priority, one deadline for everything
for _k in list(STAGE_DEADLINE) + ["V28"]:
    STAGE_DEADLINE[_k] = DEADLINE

# one dataset per run folder; only the main victim gets LOOKALIKE signatures
_keep = {"cifar": ["c10"], "c10": ["c10"], "imagenet": ["in"], "in": ["in"]}.get(_SEL0, ["c10", "in"])
for _d in list(PLAN):
    if _d not in _keep:
        del PLAN[_d]
    else:
        PLAN[_d]["victims"] = [PLAN[_d]["main"]]
DS_LIST = list(PLAN)


def _envi(name, default):
    return int(os.environ.get(name, default))


N_S2 = {"c10": _envi("V28_N_S2", 60), "in": _envi("V28_N_S2_IN", 40)}            # standard attacks (traces with signatures)
N_OLD = {"c10": 20, "in": 10}                                                      # v27 Sign-OPT initialization, for the query count only
N_ACT = {"c10": _envi("V28_N_ACT", 60), "in": _envi("V28_N_ACT_IN", 40)}          # None and TREMOR cells
N_OTH = {"c10": _envi("V28_N_OTH", 60), "in": _envi("V28_N_OTH_IN", 10)}          # the eight baseline columns
N_ROT = {"c10": _envi("V28_N_ROT", 60), "in": _envi("V28_N_ROT_IN", 20)}          # key rotation
N_ABLF = {"c10": _envi("V28_N_ABL", 50), "in": _envi("V28_N_ABL_IN", 30)}         # ablation rows
ROT_PERIODS = {"c10": [250, 1000, 2500], "in": [1000, 5000]}
ENC_EPOCHS = _envi("TREMOR_ENC_EPOCHS", 30)
KAPPA_PTS = {"c10": 24, "in": 12}
FRONT_PTS = {"c10": 16, "in": 8}
SCALE_N = {"c10": 200000, "in": 20000}
if V28_QUICK:
    N_S2 = {k: 2 for k in N_S2}; N_OLD = {k: 1 for k in N_OLD}; N_ACT = {k: 2 for k in N_ACT}; N_OTH = {k: 1 for k in N_OTH}
    N_ROT = {k: 1 for k in N_ROT}; N_ABLF = {k: 1 for k in N_ABLF}; ENC_EPOCHS = 1
    KAPPA_PTS = {k: 2 for k in KAPPA_PTS}; FRONT_PTS = {k: 2 for k in FRONT_PTS}; SCALE_N = {k: 6000 for k in SCALE_N}
    BENIGN_SIZES = {"c10": dict(nat_cal=1200, reup_cal=120, vid_cal=40, nat_te=1200, reup_te=120, vid_te=40, fine_te=40, expl_te=4, opt_te=10),
                    "in": dict(nat_cal=500, reup_cal=60, vid_cal=20, nat_te=500, reup_te=60, vid_te=20, fine_te=20, expl_te=2, opt_te=6)}
    HIST_N = 400
    for _d in PLAN:
        PLAN[_d]["budget"] = 1000
for _d in PLAN:
    PLAN[_d]["nsrc"] = max(PLAN[_d]["nsrc"], N_S2[_d], N_ACT[_d], N_OTH[_d], N_ROT[_d], N_ABLF[_d])

# thresholds of the v27 run of 12-09 (results/run_20261209/passive_*.json). Only used to report whether this pod
# reproduces the calibration of the paper. Encoder-based baselines are retrained here, so theirs may differ.
V27_THR = {
    "c10": {"tau_mem": 10.484375, "SD": 0.88, "Blacklight": 50, "PIHA": 0, "AdvQDet-style": 0.9999999, "GWAD-style": 0.2,
            "Lee et al.": 0.1, "Margin test": 0.0925641789, "Label-only": 5, "TREMOR": 0.98, "no label condition": 0.999993979,
            "logits instead of phi": 0.98, "early layer instead of phi": 0.995418402, "pixels instead of phi": 0.98,
            "public encoder instead of phi": 0.996230609, "k=1": 0.994431186, "k=3": 0.99, "k=12": 0.95,
            "store every query": 0.98, "sketch d=16": 0.98, "sketch d=256": 0.97},
    "in": {"tau_mem": 3.1748046875, "SD": 0.5, "Blacklight": 47, "PIHA": 0, "AdvQDet-style": 0.999907509, "GWAD-style": 0.82,
           "Lee et al.": 0.096, "Margin test": 0.0166523876, "Label-only": 5, "TREMOR": 0.93, "no label condition": 0.998273017,
           "logits instead of phi": 0.94, "early layer instead of phi": 0.99, "pixels instead of phi": 0.95,
           "public encoder instead of phi": 0.92, "k=1": 0.98, "k=3": 0.95, "k=12": 0.74, "store every query": 0.93,
           "sketch d=16": 0.95, "sketch d=256": 0.93},
}


class Ledger:
    """v28: shard-aware. Reads every <stem>*.jsonl in the folder, writes only its own shard file."""

    def __init__(self, path):
        self.path = Path(path)
        stem = self.path.stem
        self.wpath = self.path.with_name(f"{stem}{SHARD_TAG}.jsonl")
        self.done = {}
        self.reload()

    def reload(self):
        stem = self.path.stem
        files = sorted(f for f in self.path.parent.glob(f"{stem}*.jsonl") if f.name == f"{stem}.jsonl" or f.name.startswith(f"{stem}.s"))
        rows = []
        for f in files:
            for line in open(f):
                line = line.strip()
                if not line:
                    continue
                try:
                    rows.append(json.loads(line))
                except Exception:
                    pass
        rows.sort(key=lambda r: r.get("t", 0.0))        # the latest record of a key wins
        for r in rows:
            self.done[r["key"]] = r

    def has(self, key):
        return key in self.done

    def ok(self, key):
        r = self.done.get(key)
        return r is not None and "error" not in r

    def good(self):
        return {k: r for k, r in self.done.items() if "error" not in r}

    def errors(self):
        return {k: r for k, r in self.done.items() if "error" in r}

    def add(self, key, **rec):
        rec["key"] = key
        rec["t"] = time.time()
        with open(self.wpath, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush(); os.fsync(f.fileno())
        self.done[key] = rec


def wilson(k, n, z=1.96):
    if n <= 0:
        return None, None
    p = k / n; den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return 100 * max(0.0, c - h), 100 * min(1.0, c + h)


# ---------------------------------------------------------------- Sign-OPT with the reference initialization
sign_opt_v27 = sign_opt      # kept as "SignOPTold": every adversarial direction walks down from |theta| ~ sqrt(d) in 1% steps


def sign_opt(o, x0, gen, trace, K=200, alpha=0.2, beta=0.001, n_init=100):
    """Same descent as v27. Initialization as in v18.4 (SIGNOPT_FIX) and the reference code: a direction is refined
    only if it is adversarial at the best radius found so far, and by a plain binary search."""
    x0 = x0.to(DEV); shp = tuple(x0.shape)

    def g_fine(th, lbd, tol=1e-3):
        if not _adv1(o, (x0 + lbd * th).clamp(0, 1)):
            hi = lbd * 1.05
            while not _adv1(o, (x0 + hi * th).clamp(0, 1)):
                hi *= 1.05
                if hi > 100:
                    return None
            lo = hi / 1.05
        else:
            hi, lo = lbd, lbd * 0.99
            while _adv1(o, (x0 + lo * th).clamp(0, 1)):
                lo *= 0.99
                if lo < 1e-4:
                    break
        while hi - lo > tol:
            mid = (lo + hi) / 2
            if _adv1(o, (x0 + mid * th).clamp(0, 1)):
                hi = mid
            else:
                lo = mid
        return hi

    best, bg = None, float("inf")
    for _ in range(n_init):
        th = _randn(shp, gen)
        nr = float(th.norm()); th = th / nr; r = min(nr, bg)
        if not _adv1(o, (x0 + r * th).clamp(0, 1)):
            continue
        lo, hi = 0.0, r
        while hi - lo > max(1e-3, 0.01 * hi):
            mid = (lo + hi) / 2
            if _adv1(o, (x0 + mid * th).clamp(0, 1)):
                hi = mid
            else:
                lo = mid
        if hi < bg:
            best, bg = th, hi
    if best is None:
        return
    th, g = best, bg; trace.append((o.n, g))
    while True:
        U = _randn((K,) + shp, gen); new = _unit(th[None] + beta * U)
        a, ok = o.ask((x0[None] + g * new).clamp(0, 1))
        s = torch.where(a.to(DEV), -1.0, 1.0)
        if ok is not None:
            s = s * ok.float().to(DEV)
        gh = (s.view(-1, 1, 1, 1) * U[:s.shape[0]]).mean(0)
        moved, lr = False, alpha
        for _ in range(8):
            c = th - lr * gh; c = c / c.norm()
            if _adv1(o, (x0 + g * c).clamp(0, 1)):
                ng = g_fine(c, g)
                if ng is not None and ng < g:
                    th, g, moved = c, ng, True; break
            lr /= 2
        if not moved:
            beta = beta * 0.5 if beta > 1e-6 else 1e-3
        trace.append((o.n, g))


ATTACKS["SignOPT"] = sign_opt
ATTACKS["SignOPTold"] = sign_opt_v27
ATTACK_NORM["SignOPTold"] = "l2"


# ---------------------------------------------------------------- GPU memory with several workers on one card
# Lesson of the 12-02 run (v18.4): a CIFAR-10 worker that sends 1,000 probes through the network at once takes 2 to 3 GiB,
# and 8 to 12 workers ran out of memory. v27 only chunks ImageNet batches. Here every forward pass is chunked.
# The labels do not change: the networks are in eval mode, so each image is processed on its own.
FWD_CHUNK = _envi("TREMOR_FWD_CHUNK", 256)


def _parts_big(net, X, bs=None):
    bs = bs or (FWD_CHUNK if X.shape[-1] <= 64 else min(FWD_CHUNK, 256))
    if X.shape[0] <= bs:
        return net.parts(X)
    outs = [net.parts(X[i:i + bs]) for i in range(0, X.shape[0], bs)]
    return tuple(torch.cat([o[k] for o in outs]) for k in range(len(outs[0])))


@torch.no_grad()
def _enc_forward(self, x):
    x = x.to(DEV).float()
    if x.shape[0] > FWD_CHUNK:
        return torch.cat([self.f(x[i:i + FWD_CHUNK]).float() for i in range(0, x.shape[0], FWD_CHUNK)])
    return self.f(x).float()


EncWrap.forward = _enc_forward


def feature_blind(feat_fn, eps, steps=3, margin_model=None, keep=1.0, seed=0):
    """v27 feature_blind. Only the chunk size differs: CIFAR-10 batches are also split (FWD_CHUNK), ImageNet stays at 32.
    The noise is drawn for the whole batch first and every image has its own gradient, so the result is the same."""
    g = torch.Generator().manual_seed(seed)

    def _one(x, eta):
        with torch.no_grad():
            f0 = feat_fn(x).detach()
            if margin_model is not None:
                l0 = margin_model.parts(x)[0]; s0 = torch.topk(l0, 2, 1).values; m0 = s0[:, 0] - s0[:, 1]
        for _ in range(steps):
            eta.requires_grad_(True)
            with torch.enable_grad():
                xx = (x + eta).clamp(0, 1)
                obj = ((feat_fn(xx) - f0) ** 2).sum(1)
                if margin_model is not None:
                    l = margin_model.parts(xx)[0]; s = torch.topk(l, 2, 1).values
                    obj = obj - keep * ((s[:, 0] - s[:, 1]) - m0) ** 2
                gr, = torch.autograd.grad(obj.sum(), eta)
            with torch.no_grad():
                eta = eta + 0.5 * eps * _unit(gr)
                nr = eta.flatten(1).norm(dim=1).clamp_min(1e-12)
                eta = eta * torch.clamp(eps / nr, max=1.0).view(-1, 1, 1, 1)
        return (x + eta.detach()).clamp(0, 1)

    def T(x):
        x = x.detach()
        eta0 = _unit(_randn(tuple(x.shape), g)) * eps * 0.5
        cs = FWD_CHUNK if x.shape[-1] <= 64 else 32
        return torch.cat([_one(x[i:i + cs], eta0[i:i + cs].clone()) for i in range(0, x.shape[0], cs)])
    return T


def get_encoders(ds):       # v28: the number of epochs comes from TREMOR_ENC_EPOCHS (30 as in v27)
    if ds == "c10":
        cif = get_cifar()
        sd = train_cifar_encoder("sd", cif["train_x"], ENC_EPOCHS, budget_s=max(60, 0.25 * time_left()))
        adv = train_cifar_encoder("adv", cif["train_x"], ENC_EPOCHS, budget_s=max(60, 0.4 * time_left()))
        for p in list(sd.parameters()) + list(adv.parameters()):
            p.requires_grad_(False)
        return EncWrap(sd), EncWrap(adv), adv
    clip = load_clip_encoder()
    return clip, clip, None


# ---------------------------------------------------------------- key rotation
class RotatingTremor(OnlineTremor):
    """A key change. The store holds sketches only, so a new key empties the store and the quarantine list.
    The attacker keeps its iterate. rotate=R: a change every R queries. once=Q: one change after Q queries."""
    rotate, once, n_rot, _epoch, _did = None, None, 0, 0, False

    def _reset(self):
        self.V = self.V[:0]; self.L = self.L[:0]; self.E = self.E[:0]; self.E_t = []; self.n_rot += 1

    @torch.no_grad()
    def observe(self, xs, out, accts):
        if self.rotate:
            ep = self.t // int(self.rotate)
            if ep != self._epoch:
                self._epoch = ep; self._reset()
        if self.once and not self._did and self.t >= int(self.once):
            self._did = True; self._reset()
        return super().observe(xs, out, accts)


def adaptive_run(ds, vname, dname, adapt, j, seed, cfg=None, quarantine=True, rho=None, blind=None, rotate=None, once=None):
    """v27 adaptive_run plus: blind = 'sur' | 'sd' | 'adv' picks the feature space of feature blinding (None keeps the
    v27 rule), rotate / once change the TREMOR key during the attack, and the record keeps the trace end points."""
    P = passive_of(ds, vname); hist = slice_sig(benign_sig(ds, vname, "NAT_te"), HIST_N)
    lr = gwad_lr_of(ds, vname) if dname == "GWAD-style" else None
    if dname == "TREMOR" and (rotate or once):
        c = cfg or ABLATIONS["TREMOR"]
        dfn = RotatingTremor(ds, vname, rho if rho is not None else P["dets"]["TREMOR"]["thr"], k=c["k"], tau=P["tau_mem"],
                             quarantine=quarantine, cfg=cfg, hist=hist)
        dfn.rotate, dfn.once = rotate, once
    else:
        dfn = make_defense(dname, ds, vname, P, hist, lr=lr, cfg=cfg, quarantine=quarantine, rho=rho)
    src = attack_sources(ds, vname, PLAN[ds]["nsrc"]); x0, y0 = source_tensor(ds, src, j)
    v = victim_of(ds, vname); transform, sybil, cover = None, False, None
    if adapt == "Feature blinding":
        eps = 0.1 if ds == "c10" else 1.0
        enc_sd, enc_adv, adv_net = encoders_of(ds)
        mode = blind or ("sd" if dname == "SD" else ("adv" if dname == "AdvQDet-style" else "sur"))
        if mode == "sd":
            transform = feature_blind(enc_sd.f, eps, seed=seed)
        elif mode == "adv":
            transform = feature_blind(adv_net if adv_net is not None else enc_adv.f, eps, seed=seed)
        else:
            sur = victim_of(ds, PLAN[ds]["surrogate"][vname])
            transform = feature_blind(lambda x: sur.parts(x)[1], eps, margin_model=sur, seed=seed)
    elif adapt == "Continuous re-rendering":
        transform, _ = continuous_rerender(x0, seed)
    elif adapt == "Border replacement":
        transform = border_replace(nat_pool_u8(ds), seed)
        C, H, W = x0.shape; b = max(1, int(round(0.125 * H)))
        cmask = torch.zeros(1, H, W, device=DEV); cmask[:, b:H - b, b:W - b] = 1.0
    elif adapt == "Sybil+interleave":
        sybil = True
    elif adapt == "Cover traffic":
        cover = CoverTraffic(nat_pool_u8(ds), seed) if dfn is not None else None
    base = Oracle(v, y0, PLAN[ds]["budget"], x0, defense=dfn, transform=transform, sybil=sybil, cover=cover)
    if adapt == "Border replacement":
        base.dist_mask = cmask
    g = torch.Generator().manual_seed(seed)
    o = AdaptiveOracle(base, x0, g, cap=4 * PLAN[ds]["eps_l2"], smart=BASE_OF[adapt] in ("HSJA", "SubHSJA")) \
        if adapt.startswith("OARS") else base
    a = BASE_OF[adapt]
    if ATTACK_NORM[a] == "linf":
        base.linf = True
    t0 = time.time(); trace = run_attack(a, o, x0, seed)
    eps = PLAN[ds]["eps_linf"] if ATTACK_NORM[a] == "linf" else PLAN[ds]["eps_l2"]
    sm = (o.sig_sum / max(1, o.sig_n)) if adapt.startswith("OARS") else 0.0
    return dict(best=base.best_adv, succ=bool(base.best_adv <= eps), rejected=base.rejected, n=base.n,
                sigma=getattr(o, "sigma", 0.0), sigma_mean=sm, sigma_max=getattr(o, "sig_max", 0.0), secs=time.time() - t0,
                init_n=(int(trace[0][0]) if trace else None), iters=len(trace), n_rot=int(getattr(dfn, "n_rot", 0)))


def phase_on(name):
    return (not PHASES) or (name in PHASES)


def v28_done(name):
    return (OUT / f"DONE_v28_{name}").exists()


def v28_mark(name, **info):
    if not SHARDED:
        atomic_save_json(dict(info, t=time.time()), OUT / f"DONE_v28_{name}")
    log(f"v28 phase {name} finished", info)


def run_jobs(stage, led, jobs, runner, every=25):
    """jobs: dicts with key, tier, j. Order: tier, then source. Each worker takes the sources j with j % n == i.
    A failed job is written with an error field, is retried once in the next session and never enters a table."""
    jobs = sorted([q for q in jobs if q["tier"] <= MAX_TIER and mine(q["j"])], key=lambda q: (q["tier"], q["j"]))
    todo = [q for q in jobs if not led.ok(q["key"]) and led.done.get(q["key"], {}).get("attempt", 0) < 2]
    log(f"{stage}: {len(jobs)} jobs for this process, {len(jobs) - len(todo)} done or given up, tiers "
        + ", ".join(f"{t}:{sum(1 for q in todo if q['tier'] == t)}" for t in sorted({q['tier'] for q in todo})))
    t_start, n_new = time.time(), 0
    for q in todo:
        if time_left() < 0:
            log(f"{stage}: time budget used up at tier {q['tier']}; the report uses what is finished", level="WARN"); break
        prev = led.done.get(q["key"])
        if DEV.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        r = None
        for _try in range(3):
            try:
                r = runner(q); break
            except Exception as e:
                oom = "out of memory" in str(e).lower()
                if DEV.type == "cuda":
                    gc.collect(); torch.cuda.empty_cache()
                if oom and _try < 2:      # another worker held the memory; the same seed gives the same run
                    log(f"{stage} job {q['key']}: GPU memory error, retry {_try + 1} after a pause", level="WARN")
                    time.sleep(20 + 10 * SHARD_I); continue
                log(f"{stage} job {q['key']} failed: {e}\n{traceback.format_exc()}", level="ERROR")
                r = dict(error=str(e)[:500]); break
        r["tier"] = q["tier"]; r["attempt"] = (prev.get("attempt", 1) + 1) if prev is not None else 1
        if DEV.type == "cuda" and q.get("ds") == "in":
            torch.cuda.empty_cache()
        led.add(q["key"], **{k: v for k, v in q.items() if k not in ("key", "tier") and not callable(v)}, **r)
        n_new += 1
        if n_new % every == 0 or n_new == 1:
            left = len(todo) - n_new; per = (time.time() - t_start) / n_new
            log(f"{stage} +{n_new} ({per:.1f}s each, about {_fmt_h(left * per)} for the {left} left)  last {q['key']}: "
                f"{ {k: (round(v, 4) if isinstance(v, float) else v) for k, v in r.items() if k in ('succ', 'best', 'rejected', 'n', 'init_n', 'error')} }  "
                f"{_gpu_mem()}  time left {_fmt_h(max(0.0, time_left()))}")
            status(stage, done=n_new, todo=len(todo), tier=q["tier"], last=q["key"])
    return led


print(f"[v28] datasets {DS_LIST} | shard {SHARD_I}/{SHARD_N} | phases {PHASES or 'all'} | max tier {MAX_TIER} | "
      f"N_S2 {N_S2} N_ACT {N_ACT} N_OTH {N_OTH} N_ROT {N_ROT} N_ABL {N_ABLF}")

# %% [code]
# ==============================================================================================
# v28-2. Phases prep, s2, s3.
#   prep: data, models, encoders, LOOKALIKE signatures of the main victim, attack sources (one process)
#   s2:   standard attacks with signatures (sharded). Tier 0: corrected Sign-OPT on the main victim and HSJA on the
#         held-out victim (the GWAD classifier needs it). Tier 1: v27 Sign-OPT initialization, query count only.
#         Tier 2: the other six attacks, so that Table 2 has the same number of sources in every row.
#   s3:   calibration and passive evaluation as in v27, then the fine rho grid (one process)
# ==============================================================================================
def phase_prep():
    if v28_done("prep"):
        return
    for ds in DS_LIST:
        status("v28_prep", ds=ds)
        main = PLAN[ds]["main"]; held = PLAN[ds]["gwad_heldout"][main]; sur = PLAN[ds]["surrogate"][main]
        if ds == "c10":
            get_cifar()
        else:
            items = get_imnet_subset()["items"]
            va = [it for it in items if it["split"] == "val" and it["set"] == "nette"]
            nval = sum("ILSVRC2012_val" in os.path.basename(it["path"]) for it in va)
            log(f"Imagenette val folder: {len(va)} files, {nval} named ILSVRC2012_val_* (ImageNet validation images); "
                f"the other {len(va) - nval} come from the ImageNet training set, which the victims were trained on")
            atomic_save_json(dict(val_files=len(va), from_imagenet_val=nval), OUT / "imagenette_val_origin.json")
        for vn in (main, held, sur):
            net = victim_of(ds, vn); log(f"model ready {ds}/{vn}  params {sum(p.numel() for p in net.parameters())/1e6:.1f}M")
        encoders_of(ds)
        pools = benign_pools(ds); which, pool = pools["te"]
        X = u8_to_t(fetch_images(ds, which, pool[:1000]))
        y = get_cifar()["test_y"][pool[:X.shape[0]]] if ds == "c10" else \
            np.array([get_imnet_subset()["items"][i]["y"] for i in pool[:X.shape[0]]])
        L, _, _ = run_parts(victim_of(ds, main), X)
        log(f"accuracy {ds}/{main}: {(L.argmax(1).numpy() == y).mean():.4f} on {X.shape[0]} held-out images")
        for vn in (main, held):
            # 40 spare sources at the end of the list: the boundary points of the kappa table and the frontier take
            # the last ones, so they never overlap with an attack source (in v27 the list had exactly 60 entries)
            spaces_of(ds, vn); attack_sources(ds, vn, PLAN[ds]["nsrc"] + 40)
        log(f"attack sources {ds}/{main}: {len(attack_sources(ds, main, PLAN[ds]['nsrc'])['idx'])} available, {PLAN[ds]['nsrc']} needed")
    stage_S1()        # v27 code; builds the LOOKALIKE streams and their signatures for PLAN victims (the main victim)
    v28_mark("prep")


def _s2_jobs():
    jobs = []
    for ds in DS_LIST:
        main = PLAN[ds]["main"]; held = PLAN[ds]["gwad_heldout"][main]
        for j in range(min(10, PLAN[ds]["nsrc"])):
            jobs.append(dict(key=f"{ds}|{held}|HSJA|{j}", tier=0, ds=ds, victim=held, attack="HSJA", j=j))
        for j in range(N_S2[ds]):
            jobs.append(dict(key=f"{ds}|{main}|SignOPT|{j}", tier=0, ds=ds, victim=main, attack="SignOPT", j=j))
            for a in ATTACK_LIST:
                # ImageNet: the other six attacks cost about 4 GPU hours and v27 already has 32 to 33 sources of each
                if a != "SignOPT" and (ds == "c10" or os.environ.get("V28_S2_ALL_IN", "0") == "1"):
                    jobs.append(dict(key=f"{ds}|{main}|{a}|{j}", tier=2, ds=ds, victim=main, attack=a, j=j))
        for j in range(N_OLD[ds]):
            jobs.append(dict(key=f"{ds}|{main}|SignOPTold|{j}", tier=1, ds=ds, victim=main, attack="SignOPTold", j=j))
    return jobs


def _s2_run(q):
    ds, vname, a, j = q["ds"], q["victim"], q["attack"], q["j"]
    src = attack_sources(ds, vname, PLAN[ds]["nsrc"]); x0, y0 = source_tensor(ds, src, j)
    keep = a != "SignOPTold"        # the old initialization is measured without signatures and never enters S3
    o = Oracle(victim_of(ds, vname), y0, PLAN[ds]["budget"], x0, sigmaker=(sigmaker_of(ds, vname) if keep else None))
    t0 = time.time(); trace = run_attack(a, o, x0, seed=stable_seed(q["key"].replace("SignOPTold", "SignOPT")))
    tr = np.array(trace, dtype=np.float64).reshape(-1, 2)
    if keep:
        save_sigs(OUT / "traces" / f"{ds}_{vname}_{a}_{j:03d}.npz", cat_sigs(o.sigs), trace=tr, best_adv=o.best_adv, y0=y0)
    eps = PLAN[ds]["eps_linf"] if ATTACK_NORM[a] == "linf" else PLAN[ds]["eps_l2"]
    return dict(n=o.n, best=o.best_adv, succ=bool(o.best_adv <= eps), final=(float(tr[-1, 1]) if len(tr) else float("nan")),
                init_n=(int(tr[0, 0]) if len(tr) else None), iters=int(len(tr)), secs=time.time() - t0)


def phase_s2():
    if v28_done("s2"):
        return
    led = run_jobs("v28_s2", Ledger(OUT / "traces" / "ledger.jsonl"), _s2_jobs(), _s2_run, every=10)
    if not SHARDED:
        led.reload()
        if all(led.has(q["key"]) for q in _s2_jobs() if q["tier"] <= MAX_TIER) or time_left() < 0:
            v28_mark("s2", runs=len(led.good()))


FINE_STEP_LO = 0.50


def thr_grid_fine():
    """v27 grid plus steps of 0.001 from 0.50 to 0.99 (v18.4 used 0.90 to 0.99, the same values where they overlap)."""
    return np.unique(np.concatenate([np.linspace(-1, 0.99, 200), np.linspace(FINE_STEP_LO, 0.99, int(round((0.99 - FINE_STEP_LO) * 1000)) + 1),
                                     1 - np.logspace(-2, -7, 60)]))


def _pooled_rate(stats, thr, k):
    a = n = 0
    for st in stats:
        al = alarm_of("TREMOR", st, thr, k); a += int(al.sum()); n += len(al)
    return a / max(n, 1)


def phase_s3():
    if not v28_done("s3"):
        stage_S3()        # v27 code and v27 grid: thresholds comparable with the paper
        for ds in DS_LIST:
            vname = PLAN[ds]["main"]; P = passive_of(ds, vname)
            ref = V27_THR[ds]; rows = []
            for name, d in P["dets"].items():
                if name in ref:
                    same = abs(float(d["thr"]) - float(ref[name])) <= 1e-6 * max(1.0, abs(float(ref[name])))
                    rows.append((name, d["thr"], ref[name], same))
            log(f"anchor {ds}: tau_mem {P['tau_mem']:.6g} (v27 {ref['tau_mem']:.6g}); thresholds that differ from v27: "
                + (", ".join(f"{n} {a:.6g} vs {b:.6g}" for n, a, b, s in rows if not s) or "none"))
            atomic_save_json(dict(tau_mem=P["tau_mem"], tau_mem_v27=ref["tau_mem"],
                                  rows=[dict(det=n, thr=a, thr_v27=b, same=s) for n, a, b, s in rows]), OUT / f"anchor_{ds}.json")
        v28_mark("s3")
    for ds in DS_LIST:
        outf = OUT / f"passive_fine_{ds}.json"
        if outf.exists():
            continue
        vname = PLAN[ds]["main"]; P = passive_of(ds, vname); tau = P["tau_mem"]
        cal = {c: benign_sig(ds, vname, c) for c in CAL_CATS}; te = {c: benign_sig(ds, vname, c) for c in TEST_CATS}
        grid = sorted(thr_grid_fine()); res = {"tau_mem": tau, "variants": {}}
        hist = slice_sig(te["NAT_te"], HIST_N)
        trace_files = sorted(f for f in glob.glob(str(OUT / "traces" / f"{ds}_{vname}_*.npz")) if ".tmp" not in f)
        for name, cfg in ABLATIONS.items():
            k = cfg["k"]
            cst = [stat_for("TREMOR", cal[c], 0, ds, tau, cfg) for c in CAL_CATS]
            tst = {c: stat_for("TREMOR", te[c], 0, ds, tau, cfg) for c in TEST_CATS}
            thr_c = float(P["dets"][name]["thr"])
            thr_f = next((float(t) for t in grid if _pooled_rate(cst, t, k) <= ALPHA), float(grid[-1]))
            hard = ["NAT_te", "REUP_te", "VID_te", "FINE_te", "EXPL_te"]
            thr_s = next((float(t) for t in grid if all(float(alarm_of("TREMOR", tst[c], t, k).mean()) <= ALPHA for c in hard)), float(grid[-1]))

            def at(thr):
                d = dict(thr=thr, width=1 - thr, cal_pooled=100 * _pooled_rate(cst, thr, k),
                         test_pooled_calcats=100 * _pooled_rate([tst[c] for c in ("NAT_te", "REUP_te", "VID_te")], thr, k),
                         fpr={c: float(alarm_of("TREMOR", tst[c], thr, k).mean() * 100) for c in TEST_CATS})
                d["users"] = {c: 100.0 * len(set(te[c]["acct"][alarm_of("TREMOR", tst[c], thr, k)].tolist())) / max(1, len(set(te[c]["acct"].tolist())))
                              for c in TEST_CATS}
                return d
            r = dict(k=k, coarse=at(thr_c), fine=at(thr_f), strict=at(thr_s))
            if name == "TREMOR":
                r["curve"] = [dict(thr=float(t), cal_pooled=100 * _pooled_rate(cst, float(t), k),
                                   vid=float(alarm_of("TREMOR", tst["VID_te"], float(t), k).mean() * 100),
                                   fine=float(alarm_of("TREMOR", tst["FINE_te"], float(t), k).mean() * 100))
                              for t in grid if 0.5 <= t <= 0.9995]
                tags = (("coarse", thr_c), ("fine", thr_f), ("strict", thr_s))
                per = {tag: defaultdict(list) for tag, _ in tags}
                for f in trace_files:
                    a = Path(f).stem.split("_")[-2]; s = load_sigs(f)
                    st = stat_for("TREMOR", concat_sig(hist, s), HIST_N, ds, tau, cfg)
                    for tag, thr in tags:
                        per[tag][a].append(first_alarm(alarm_of("TREMOR", st, thr, k)))
                r["detection"] = {tag: {a: dict(n=len(v), detected=sum(q is not None for q in v),
                                                q_med=(float(np.median([q for q in v if q is not None])) if any(q is not None for q in v) else None))
                                        for a, v in per[tag].items()} for tag, _ in tags}
            res["variants"][name] = r
            log(f"fine grid {ds} {name:30s} 1-rho coarse {1-thr_c:.4f} fine {1-thr_f:.4f} strict {1-thr_s:.4f} | "
                f"Vid/Fine FPR coarse {r['coarse']['fpr']['VID_te']:.2f}/{r['coarse']['fpr']['FINE_te']:.2f} "
                f"fine {r['fine']['fpr']['VID_te']:.2f}/{r['fine']['fpr']['FINE_te']:.2f}")
        atomic_save_json(res, outf)


def fine_of(ds):
    f = OUT / f"passive_fine_{ds}.json"
    return json.load(open(f))["variants"] if f.exists() else {}

# %% [code]
# ==============================================================================================
# v28-3. Phase active (sharded): adaptive runs. Keys are "<ds>|<victim>|<column>|<row>|<source>".
# Columns: None (run directly, no reuse of S2), the eight baselines, TREMOR (v27 grid), TREMOR@fine (fine grid),
# TREMOR@strict (every look-alike category below 0.5% on the test split, a diagnostic), TREMOR@rotR / @onceQ
# (key changes), None[sd] / None[adv] (feature blinding through the other two feature spaces, no defense).
# Variants of the TREMOR column use the seed of the default TREMOR cell, so they are paired with it.
# ==============================================================================================
def _act_jobs():
    jobs = []

    def add(tier, ds, col, row, n):
        vn = PLAN[ds]["main"]
        for j in range(n):
            jobs.append(dict(key=f"{ds}|{vn}|{col}|{row}|{j}", tier=tier, ds=ds, victim=vn, defense=col, adapt=row, j=j))
    for ds in DS_LIST:
        fine = fine_of(ds).get("TREMOR", {})
        diff_f = bool(fine) and abs(fine["fine"]["thr"] - fine["coarse"]["thr"]) > 1e-9
        diff_s = bool(fine) and abs(fine["strict"]["thr"] - fine["coarse"]["thr"]) > 1e-9 and abs(fine["strict"]["thr"] - fine["fine"]["thr"]) > 1e-9
        others = [a for a in ADAPT if a != "OARS-SignOPT"]
        base8 = [d for d in DEFS if d not in ("None", "TREMOR")]
        if ds == "c10":
            for d in ["None", "TREMOR"]:
                add(0, ds, d, "OARS-SignOPT", N_ACT[ds])
            for d in base8:
                add(0, ds, d, "OARS-SignOPT", N_OTH[ds])
            for a in others:
                add(1, ds, "None", a, N_ACT[ds])
            add(1, ds, "None[sd]", "Feature blinding", N_ACT[ds]); add(1, ds, "None[adv]", "Feature blinding", N_ACT[ds])
            add(2, ds, "TREMOR", "OARS-HSJA", N_ACT[ds])
            for R in ROT_PERIODS[ds]:
                add(2, ds, f"TREMOR@rot{R}", "OARS-HSJA", N_ROT[ds])
            add(2, ds, f"TREMOR@once{PLAN[ds]['budget'] // 2}", "OARS-HSJA", N_ROT[ds])
            if diff_f:
                for a in ADAPT:
                    add(3, ds, "TREMOR@fine", a, N_ACT[ds])
            if diff_s:
                add(4, ds, "TREMOR@strict", "OARS-HSJA", N_ACT[ds])
            for a in others:
                if a != "OARS-HSJA":
                    add(5, ds, "TREMOR", a, N_ACT[ds])       # reproduces the TREMOR column of Table 3 on this pod
        else:
            for d in ["None", "TREMOR"]:
                add(0, ds, d, "OARS-SignOPT", N_ACT[ds])
            add(1, ds, "None", "Feature blinding", N_ACT[ds])
            add(1, ds, "None", "OARS-HSJA", N_ACT[ds])
            for d in base8:
                add(2, ds, d, "OARS-SignOPT", N_OTH[ds])
            add(3, ds, "TREMOR", "OARS-HSJA", N_ROT[ds])
            for R in ROT_PERIODS[ds]:
                add(3, ds, f"TREMOR@rot{R}", "OARS-HSJA", N_ROT[ds])
            for a in others:
                if a not in ("Feature blinding", "OARS-HSJA"):
                    add(4, ds, "None", a, N_ACT[ds])
            if diff_f:
                for a in ADAPT:
                    add(6, ds, "TREMOR@fine", a, N_ACT[ds])
    return jobs


def _act_run(q):
    ds, vn, col, row, j = q["ds"], q["victim"], q["defense"], q["adapt"], q["j"]
    kw = {}; dname = col
    if col.startswith("TREMOR@"):
        mode = col.split("@")[1]; dname = "TREMOR"; fine = fine_of(ds)["TREMOR"]
        if mode == "fine":
            kw["rho"] = fine["fine"]["thr"]
        elif mode == "strict":
            kw["rho"] = fine["strict"]["thr"]
        elif mode.startswith("rot"):
            kw["rotate"] = int(mode[3:])
        elif mode.startswith("once"):
            kw["once"] = int(mode[4:])
        seed = stable_seed(f"{ds}|{vn}|TREMOR|{row}|{j}")
    elif col.startswith("None["):
        dname = "None"; kw["blind"] = col[5:-1]; seed = stable_seed(f"{ds}|{vn}|None|{row}|{j}")
    else:
        seed = stable_seed(q["key"])
    r = adaptive_run(ds, vn, dname, row, j, seed=seed, **kw)
    if "rho" in kw:
        r["rho"] = kw["rho"]
    return r


ABL_FINE = [v for v in ABLATIONS if v != "TREMOR"]


def _abl_jobs():
    """Ablation rows. '@fine' rows use the fine-grid threshold of the variant (only where it differs from the v27 grid).
    On ImageNet the v27 rows are also run, since the 12-09 snapshot holds only about 6 sources per row."""
    jobs = []
    for ds in DS_LIST:
        fine = fine_of(ds); vn = PLAN[ds]["main"]
        tier = 4 if ds == "c10" else 5
        for j in range(N_ABLF[ds]):
            for var in ABL_FINE:
                fv = fine.get(var)
                if fv and abs(fv["fine"]["thr"] - fv["coarse"]["thr"]) > 1e-9:
                    jobs.append(dict(key=f"{ds}|{var}@fine|{j}", tier=tier + (0 if ds == "c10" else 2), ds=ds, victim=vn, variant=var, grid="fine", j=j))
                if True:      # every variant at its v27-grid threshold: the 12-09 ledger holds 10 (CIFAR-10) and 6 (ImageNet) sources per row
                    jobs.append(dict(key=f"{ds}|{var}|{j}", tier=tier, ds=ds, victim=vn, variant=var, grid="coarse", j=j))
            jobs.append(dict(key=f"{ds}|reject only|{j}", tier=tier, ds=ds, victim=vn, variant="reject only", grid="coarse", j=j))
            fd = fine.get("TREMOR")
            if fd and abs(fd["fine"]["thr"] - fd["coarse"]["thr"]) > 1e-9 and ds == "c10":
                jobs.append(dict(key=f"{ds}|reject only@fine|{j}", tier=tier, ds=ds, victim=vn, variant="reject only", grid="fine", j=j))
    return jobs


def _abl_run(q):
    ds, vn, var, j = q["ds"], q["victim"], q["variant"], q["j"]
    P = passive_of(ds, vn); fine = fine_of(ds)
    base = "TREMOR" if var == "reject only" else var
    rho = fine[base]["fine"]["thr"] if q["grid"] == "fine" else P["dets"][base]["thr"]
    seed = stable_seed(f"{ds}|{vn}|TREMOR|OARS-HSJA|{j}")
    r = adaptive_run(ds, vn, "TREMOR", "OARS-HSJA", j, seed=seed, cfg=ABLATIONS[base], quarantine=(var != "reject only"), rho=rho)
    r["rho"] = rho
    return r


def phase_active():
    if v28_done("active"):
        return
    if not all((OUT / f"passive_{ds}_{PLAN[ds]['main']}.json").exists() for ds in DS_LIST):
        log("phase active needs phase s3 first", level="ERROR"); return
    every = 5 if DS_LIST == ["in"] else 25
    led_a = Ledger(OUT / "active" / "ledger.jsonl"); led_b = Ledger(OUT / "ablation" / "ledger.jsonl")
    # one merged order over both lists, so that a tier of the ablations does not wait for the last tier of the table
    for t in sorted({q["tier"] for q in _act_jobs() + _abl_jobs()}):
        if t > MAX_TIER:
            break
        run_jobs(f"v28_active_t{t}", led_a, [q for q in _act_jobs() if q["tier"] == t], _act_run, every=every)
        run_jobs(f"v28_ablation_t{t}", led_b, [q for q in _abl_jobs() if q["tier"] == t], _abl_run, every=every)
    if not SHARDED:
        led_a.reload(); led_b.reload()
        if (all(led_a.has(q["key"]) for q in _act_jobs() if q["tier"] <= MAX_TIER)
                and all(led_b.has(q["key"]) for q in _abl_jobs() if q["tier"] <= MAX_TIER)):
            v28_mark("active", runs=len(led_a.good()) + len(led_b.good()))

# %% [code]
# ==============================================================================================
# v28-4. Phases coupling and scale (one process).
#   coupling: kappa table and frontier with the v27 functions, and the inputs of the worked example of
#             Appendix D.5 measured on the GPU victim (the median of |w| |phi - mu| over the 200 test images with
#             the smallest margins, the decision fraction kappa^2, tau, the widths), then sigma_rho and the bits.
#   scale:    false alarms of TREMOR when the store already holds N queries of other users (Table 15), at the
#             width of this run (v27 grid), at the fine-grid width and at 0.973 (the width of the 12-08 run).
#             The file also says how many of the N background queries pass the margin filter and are stored.
# ==============================================================================================
def _bits(tau, sigma):
    p = 0.5 + math.atan(tau / max(sigma, 1e-12)) / math.pi
    h = -(p * math.log2(p) + (1 - p) * math.log2(1 - p)) if 0 < p < 1 else 0.0
    return p, 1 - h


def d5_inputs(ds, vname, n_low=200):
    v = victim_of(ds, vname); mu = spaces_of(ds, vname)["phi"].mu[0]
    pools = benign_pools(ds); which, pool = pools["te"]
    idx = pool[:5000 if ds == "c10" else 2500]
    if V28_QUICK:
        idx = idx[:400]; n_low = 40
    mar = []
    bs = 1000 if ds == "c10" else 100
    for i in range(0, len(idx), bs):
        L, _, _ = run_parts(v, u8_to_t(fetch_images(ds, which, idx[i:i + bs])))
        mar.append(margins_t(L).numpy())
    mar = np.concatenate(mar); sel = np.argsort(mar)[:n_low]
    A, wn, dn = [], [], []
    for i in sel:
        x = u8_to_t(fetch_images(ds, which, idx[i:i + 1]))[0].to(DEV)
        with torch.no_grad():
            l, h, _ = v.parts(x[None])
        ia, ib = torch.topk(l[0], 2).indices.tolist()
        w = head_direction(v, x, ia, ib)
        a = float(w.norm()); b = float((h[0].float() - mu).norm())
        A.append(a * b); wn.append(a); dn.append(b)
    return dict(n=int(len(sel)), margin_max=float(mar[sel].max()), A_median=float(np.median(A)), A_q25=float(np.quantile(A, 0.25)),
                A_q75=float(np.quantile(A, 0.75)), w_norm_median=float(np.median(wn)), phi_dist_median=float(np.median(dn)))


def big_noise_rows(ds, vname, P, fine):
    """Noise at the sizes that OARS really uses against TREMOR (0.5, 1.0, 1.5 at CIFAR-10 scale; Table 5 stops at 0.3).
    Per size: margin change, label flips and the share of copies that leave the TREMOR neighborhood of the point."""
    v = victim_of(ds, vname); sc = _dim_scale(ds); sp = spaces_of(ds, vname); d = PLAN[ds]["d"]
    thrs = {"v27 grid": P["dets"]["TREMOR"]["thr"]}
    if fine:
        thrs["fine grid"] = fine["fine"]["thr"]
    acc = defaultdict(list)
    for bi, (x0, y0, xb) in enumerate(boundary_points(ds, vname, KAPPA_PTS[ds], 9500)):
        with torch.no_grad():
            o0 = v.parts(xb[None])
        ia, ib = torch.topk(o0[0][0], 2).indices.tolist()
        s0 = F.normalize(sp["phi"](o0[1])[:, :d].float(), dim=1)
        for sg in (0.3, 0.5, 1.0, 1.5):
            g = torch.Generator().manual_seed(bi * 131 + int(sg * 10))
            Xt = (xb[None] + sg * sc * _unit(_randn((24,) + tuple(xb.shape), g))).clamp(0, 1)
            with torch.no_grad():
                ot = v.parts(Xt)
            dm = ((ot[0][:, ia] - ot[0][:, ib]) - (o0[0][0, ia] - o0[0][0, ib])).float()
            st = F.normalize(sp["phi"](ot[1])[:, :d].float(), dim=1)
            r = dict(mean_abs_dm=float(dm.abs().mean()), sigma_m=float(dm.std()), flip=float((ot[0].argmax(1) != o0[0].argmax(1)[0]).float().mean()))
            for tag, thr in thrs.items():
                r[f"esc[{tag}]"] = float((st @ s0.T < thr).float().mean())
            acc[f"{sg * sc:.3g}"].append(r)
    return {k_: {m: float(np.median([r[m] for r in v_])) if not m.startswith("esc") else float(np.mean([r[m] for r in v_])) for m in v_[0]}
            for k_, v_ in acc.items()}


class ReplayTremor(OnlineTremor):
    """OnlineTremor fed with stored signatures instead of images (benign streams keep no images)."""
    _v = None

    def _sketch(self, xs, out):
        return self._v


def benign_replay(ds, vname, thr, quarantine, bs=32):
    """LOOKALIKE test streams through the online defense, each category alone with an empty store, as in the passive
    evaluation. With quarantine=False the rejection rate is the witness alarm rate of Table 2. With quarantine=True it
    also counts the benign queries that fall in a quarantined neighborhood, which the tables of the paper leave out."""
    P = passive_of(ds, vname); d = PLAN[ds]["d"]; res = {}
    for c in TEST_CATS:
        s = benign_sig(ds, vname, c)
        dfn = ReplayTremor(ds, vname, thr, k=5, tau=P["tau_mem"], quarantine=quarantine, hist=slice_sig(s, 0))
        V = F.normalize(_t(s["s_phi"][:, :d].astype(np.float32)), dim=1)
        lab = _t(s["lab"], torch.int64); mar = _t(s["mar"].astype(np.float32))
        nc = int(lab.max()) + 2; ok = []
        for i in range(0, V.shape[0], bs):
            B = min(bs, V.shape[0] - i)
            lg = torch.full((B, nc), -1e4, device=DEV)
            lg[torch.arange(B), lab[i:i + B]] = 0.0
            lg[torch.arange(B), (lab[i:i + B] + 1) % nc] = -mar[i:i + B].clamp_min(0.0)      # top-two margin = stored margin
            dfn._v = V[i:i + B]
            ok.append(dfn.observe(None, (lg, None, None), None))
        rej = ~torch.cat(ok).numpy(); acct = s["acct"]
        res[c] = dict(n=int(len(rej)), rejected=float(100 * rej.mean()), users=float(100 * len(set(acct[rej].tolist())) / max(1, len(set(acct.tolist())))),
                      epicenters=int(dfn.E.shape[0]))
    return res


def phase_benign():
    for ds in DS_LIST:
        f = OUT / f"benign_online_{ds}.json"
        if f.exists():
            continue
        vname = PLAN[ds]["main"]; P = passive_of(ds, vname); fine = fine_of(ds).get("TREMOR", {})
        thrs = {"v27 grid": float(P["dets"]["TREMOR"]["thr"])}
        if fine:
            thrs["fine grid"] = float(fine["fine"]["thr"])
        res = {tag: dict(thr=thr, witness_only=benign_replay(ds, vname, thr, False), with_quarantine=benign_replay(ds, vname, thr, True))
               for tag, thr in thrs.items()}
        atomic_save_json(res, f)
        for tag, r in res.items():
            log(f"benign online {ds} [{tag}] rejected % (alarm only -> with quarantine): " + "  ".join(
                f"{c.split('_')[0]} {r['witness_only'][c]['rejected']:.2f}->{r['with_quarantine'][c]['rejected']:.2f}" for c in TEST_CATS))


def border_flip(ds, vname, n_src, draws=64):
    """Border replacement with no attack at all: how often does a random border alone change the label of the
    source? Such a query has distance 0 in the center, so it counts as a success in Tables 3 and 6."""
    v = victim_of(ds, vname); src = attack_sources(ds, vname, PLAN[ds]["nsrc"]); rows = []
    for j in range(n_src):
        x0, y0 = source_tensor(ds, src, j)
        T = border_replace(nat_pool_u8(ds), stable_seed(f"borderflip|{ds}|{j}"))
        with torch.no_grad():
            lab = _parts_big(v, T(x0[None].repeat(draws, 1, 1, 1).to(DEV)).clamp(0, 1))[0].argmax(1)
        rows.append(float((lab != y0).float().mean()))
    return dict(n_src=n_src, draws=draws, flip_rate_mean=float(np.mean(rows)), sources_with_any_flip=int(sum(r > 0 for r in rows)),
                sources_with_flip_at_first_draws=int(sum(r >= 0.5 for r in rows)), per_source=rows)


def phase_coupling():
    if v28_done("coupling"):
        return
    phase_benign()
    for ds in DS_LIST:
        vname = PLAN[ds]["main"]
        fbf = OUT / "coupling" / f"border_flip_{ds}.json"
        if not fbf.exists():
            bf = border_flip(ds, vname, N_ACT[ds]); atomic_save_json(bf, fbf)
            log(f"border replacement alone, {ds}: label changes in {100 * bf['flip_rate_mean']:.1f}% of the draws; "
                f"{bf['sources_with_any_flip']}/{bf['n_src']} sources have at least one border that changes the label")
        try:
            ch = channel_curves(ds)      # v27 code: evidence channels of Section 8.2 from the traces of this run (chan.* keys)
            if ch:
                log(f"channels {ds}: rho {ch['rho']:.4g}, P(change | similar) for attack queries {ch['attack_W_given_S']:.3f}, price {ch['price_bits']:.3f} bits")
        except Exception as e:
            log(f"channel_curves {ds} failed: {e}", level="WARN")
    for ds in DS_LIST:
        vname = PLAN[ds]["main"]; P = passive_of(ds, vname); fine = fine_of(ds).get("TREMOR", {})
        kp_f = OUT / "coupling" / f"kappa_{ds}.json"
        if not kp_f.exists():
            atomic_save_json(kappa_rows(ds, vname, P, KAPPA_PTS[ds]), kp_f)
        fr_f = OUT / "coupling" / f"frontier_{ds}.json"
        if not fr_f.exists():
            atomic_save_json(frontier(ds, vname, P, FRONT_PTS[ds]), fr_f)
        rows = json.load(open(kp_f)); sc = _dim_scale(ds)
        d5 = d5_inputs(ds, vname)
        k2_all = [r["kappa2"] for r in rows]
        by_t = defaultdict(list)
        for r in rows:
            by_t[r["t"]].append(r)
        tname = f"noise L2 {0.1*sc:.3g}"
        tau = float(np.median([r["mean_abs_dm"] for r in by_t[tname]])) if by_t.get(tname) else float("nan")
        tau_sd = float(np.median([r["sigma_m"] for r in by_t[tname]])) if by_t.get(tname) else float("nan")
        d5.update(tau_noise01_std=tau_sd, big_noise=big_noise_rows(ds, vname, P, fine),n_points=len({r["bi"] for r in rows}), copies=24, kappa2_median=float(np.median(k2_all)),
                  kappa2_by_transform={t: float(np.median([r["kappa2"] for r in v])) for t, v in by_t.items()},
                  dm_by_transform={t: float(np.median([r["mean_abs_dm"] for r in v])) for t, v in by_t.items()},
                  l2_by_transform={t: float(np.median([r["l2"] for r in v])) for t, v in by_t.items()},
                  esc_by_transform={t: {c: float(np.mean([r[c] for r in v])) for c in ("esc_TREMOR", "esc_vsim", "esc_adv", "esc_piha", "esc_bl")}
                                    for t, v in by_t.items()},
                  esc_bl_range={t: [float(min(r["esc_bl"] for r in v)), float(max(r["esc_bl"] for r in v))] for t, v in by_t.items()},
                  tau_noise01=tau, widths={})
        W = {"TREMOR (v27 grid)": 1 - P["dets"]["TREMOR"]["thr"], "victim similarity": 1 - P["dets"]["no label condition"]["thr"]}
        if fine:
            W["TREMOR (fine grid)"] = 1 - fine["fine"]["thr"]
        for name, wd in W.items():
            sig = d5["A_median"] * math.sqrt(max(wd, 0.0) * d5["kappa2_median"])      # sigma_rho^2 already halved (Section 6)
            p, b = _bits(tau, sig)
            d5["widths"][name] = dict(width=wd, sigma_rho=sig, tau_over_sigma=tau / max(sig, 1e-12), p_agree=p, bits=b,
                                      bits_tau_std=_bits(tau_sd, sig)[1])      # Proposition 3 defines tau as a standard deviation
        atomic_save_json(d5, OUT / "coupling" / f"d5_{ds}.json")
        log(f"D.5 {ds}: A={d5['A_median']:.3g} kappa2={d5['kappa2_median']:.3g} tau={tau:.3g} | "
            + " | ".join(f"{n}: 1-rho={w['width']:.3g} sigma={w['sigma_rho']:.3g} bits={w['bits']:.4f}" for n, w in d5["widths"].items()))
    v28_mark("coupling")


def witness_split(V, labels, accts, allow, start, rho):
    """From the v18.4 notebook. Per query i >= start: the number of earlier stored queries that are rho-close with
    another label (witnesses), and how many of those came from another account."""
    V = F.normalize(_t(V), dim=1); N = V.shape[0]
    L = _t(labels, torch.int64); A = _t(allow, torch.bool); U = _t(accts, torch.int64)
    nw = torch.zeros(N - start, dtype=torch.int64, device=DEV); nx = torch.zeros_like(nw)
    block = int(max(32, min(1024, 2e8 // max(1, N))))
    for a in range(start, N, block):
        b = min(N, a + block)
        S = V[a:b] @ V[:b].T
        jj = torch.arange(b, device=DEV)[None, :]; ii = torch.arange(a, b, device=DEV)[:, None]
        m = (jj < ii) & (L[a:b, None] != L[None, :b]) & A[None, :b] & (S >= rho)
        nw[a - start:b - start] = m.sum(1)
        nx[a - start:b - start] = (m & (U[a:b, None] != U[None, :b])).sum(1)
    return nw.cpu().numpy(), nx.cpu().numpy()


def bg_signatures(ds, vname, n_target):
    """From the v18.4 notebook. Background traffic of other users: natural images of the rest of the calibration
    pool first, then augmented copies (crop, flip, brightness) until n_target entries."""
    (OUT / "extra").mkdir(exist_ok=True)
    f = OUT / "extra" / f"bg_{ds}_{vname}.npz"
    if f.exists():
        d0 = np.load(f)
        return {k_: d0[k_] for k_ in d0.files}
    which, pool = benign_pools(ds)["cal"]; Z = BENIGN_SIZES[ds]
    rest = np.asarray(pool)[Z["nat_cal"] + Z["reup_cal"] + Z["vid_cal"]:]
    nv = int(min(2000, max(40, len(rest) // 5))); base = rest[:-nv]
    v = victim_of(ds, vname); sp = spaces_of(ds, vname)["phi"]; d = PLAN[ds]["d"]
    bs = 1024 if ds == "c10" else 128
    labs, mars, ss, n, n_nat, rep = [], [], [], 0, 0, 0
    seed_all(1234)
    while n < n_target and len(base):
        for i in range(0, len(base), bs):
            X = u8_to_t(fetch_images(ds, which, base[i:i + bs])).to(DEV)
            if rep > 0:
                X = _augment(X, gen_noise=0.0)
            with torch.no_grad():
                l, h, _ = v.parts(X)
            labs.append(l.argmax(1).cpu().numpy().astype(np.int64))
            mars.append(margins_t(l.float()).cpu().numpy().astype(np.float32))
            ss.append(sp(h.float())[:, :d].float().cpu().numpy().astype(np.float16))
            n += X.shape[0]
            if rep == 0:
                n_nat = n
            if n >= n_target and rep > 0:
                break
        rep += 1
    out = dict(lab=np.concatenate(labs), mar=np.concatenate(mars), s=np.concatenate(ss), n_nat=np.array(n_nat))
    atomic_save_np(f, **out)
    return out


def phase_scale():
    if v28_done("scale"):
        return
    for ds in DS_LIST:
        if ds != "c10" and os.environ.get("V28_SCALE_IN", "0") != "1":
            continue
        vname = PLAN[ds]["main"]; P = passive_of(ds, vname); tau = P["tau_mem"]; d = PLAN[ds]["d"]; k = ABLATIONS["TREMOR"]["k"]
        fine = fine_of(ds).get("TREMOR", {})
        thrs = {"v27 grid": float(P["dets"]["TREMOR"]["thr"])}
        if fine:
            thrs["fine grid"] = float(fine["fine"]["thr"])
        if ds == "c10":
            thrs["0.973 (12-08 run)"] = 0.973
        bg = bg_signatures(ds, vname, SCALE_N[ds]); nb = int(len(bg["lab"])); n_nat = int(bg["n_nat"])
        sizes = sorted({n for n in [0, 2000, 10000, 40000, 100000, 200000] if n < nb} | {n_nat, nb})
        te = {c: benign_sig(ds, vname, c) for c in TEST_CATS}
        bg_acct = -(np.arange(nb, dtype=np.int64) + 1)
        res = dict(tau_mem=tau, k=k, n_nat=n_nat, n_bg=nb, sizes=sizes, thr=thrs,
                   stored={str(N): int((bg["mar"][:N] <= tau).sum()) for N in sizes}, rows={})
        for tag, thr in thrs.items():
            for N in sizes:
                for c in TEST_CATS:
                    V = np.concatenate([bg["s"][:N].astype(np.float32), te[c]["s_phi"][:, :d].astype(np.float32)])
                    L = np.concatenate([bg["lab"][:N].astype(np.int64), te[c]["lab"].astype(np.int64)])
                    M = np.concatenate([bg["mar"][:N].astype(np.float32), te[c]["mar"].astype(np.float32)])
                    A = np.concatenate([bg_acct[:N], te[c]["acct"].astype(np.int64)])
                    nw, nx = witness_split(V, L, A, M <= tau, N, thr); al = nw >= k
                    res["rows"][f"{tag}|{N}|{c}"] = dict(n=int(len(nw)), fpr=float(100 * al.mean()), fpr_cross_only=float(100 * (nx >= k).mean()))
                log(f"scale {ds} [{tag}] store {N:>7,d} ({res['stored'][str(N)]:,d} stored after the margin filter)  FPR% "
                    + " ".join(f"{c.split('_')[0]}={res['rows'][f'{tag}|{N}|{c}']['fpr']:.2f}" for c in TEST_CATS))
        atomic_save_json(res, OUT / "extra" / f"scale_{ds}.json")
    v28_mark("scale")

# %% [code]
# ==============================================================================================
# v28-5. Report: one JSON (v28_summary.json) and one Markdown file (v28_report.md) per run folder, then a zip.
# Every rate comes with successes / runs and a 95% Wilson interval. Failed runs are not counted.
# ==============================================================================================
def _cell(recs):
    recs = [r for r in recs if "error" not in r]
    n = len(recs); k = sum(bool(r.get("succ")) for r in recs)
    if n == 0:
        return dict(n=0)
    lo, hi = wilson(k, n)
    best = [r["best"] for r in recs if r.get("best") is not None and math.isfinite(r["best"])]
    return dict(n=n, k=k, asr=100.0 * k / n, lo=lo, hi=hi, best_med=(float(np.median(best)) if best else None), no_adv=n - len(best),
                rej_med=float(np.median([r.get("rejected", 0) for r in recs])),
                init_med=(float(np.median([r["init_n"] for r in recs if r.get("init_n") is not None])) if any(r.get("init_n") is not None for r in recs) else None),
                init_unfinished=sum(r.get("init_n") is None for r in recs))


def _fmt(c):
    if not c or not c.get("n"):
        return "-"
    return f"{c['asr']:.0f}% ({c['k']}/{c['n']}) [{c['lo']:.0f}, {c['hi']:.0f}]"


def phase_report():
    S = {"run": RUN_NAME, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "quick": V28_QUICK, "datasets": {}}
    md = [f"# TREMOR v28 supplement report", "", f"Written {S['time']}. Rates are `ASR (successes/runs) [95% Wilson]`. Failed runs are not counted.", ""]
    for ds in DS_LIST:
        vn = PLAN[ds]["main"]; D = {}; S["datasets"][ds] = D
        md += [f"## {DS_TEX[ds]} ({VIC_TEX.get(vn, vn)}), budget {PLAN[ds]['budget']} queries", ""]
        if (OUT / f"anchor_{ds}.json").exists():
            D["anchor"] = json.load(open(OUT / f"anchor_{ds}.json"))
            dif = [r for r in D["anchor"]["rows"] if not r["same"]]
            md += ["### Calibration against the v27 run of 12-09", "",
                   f"tau_mem {D['anchor']['tau_mem']:.6g} (v27 {D['anchor']['tau_mem_v27']:.6g}). "
                   + ("All thresholds match v27." if not dif else "Thresholds that differ: " + "; ".join(f"{r['det']} {r['thr']:.6g} (v27 {r['thr_v27']:.6g})" for r in dif)), ""]
        # ---- standard attacks
        tl = Ledger(OUT / "traces" / "ledger.jsonl").good()
        D["standard"] = {}
        rows = defaultdict(list)
        for r in tl.values():
            if r.get("ds") == ds and r.get("victim") == vn:
                rows[r["attack"]].append(r)
        if rows:
            md += ["### Standard attacks without a defense (Table 2 sources, Sign-OPT initialization)", "",
                   "| attack | success | median best distance | median queries in initialization | runs that never left initialization |", "|---|---|---|---|---|"]
            for a in ATTACK_LIST + ["SignOPTold"]:
                if a in rows:
                    c = _cell(rows[a]); D["standard"][a] = c
                    bm = c.get("best_med")
                    md.append(f"| {a} | {_fmt(c)} | {'' if bm is None else round(bm, 4)} | "
                              f"{c.get('init_med', '') if a.startswith('SignOPT') else ''} | {c.get('init_unfinished', '') if a.startswith('SignOPT') else ''} |")
            md.append("")
        if (OUT / f"passive_{ds}_{vn}.json").exists():
            P = passive_of(ds, vn); D["passive"] = {}
            md += ["### Detection of the standard attacks (all sources of this run)", "", "| defense | threshold | " + " | ".join(ATTACK_LIST) + " |",
                   "|---|---|" + "---|" * len(ATTACK_LIST)]
            for det in DET_ORDER:
                if det in P["dets"]:
                    at = P["dets"][det]["attacks"]; D["passive"][det] = dict(thr=P["dets"][det]["thr"], attacks={a: dict(dr=v["dr"], n=v["n"], q_med=v["q_med"]) for a, v in at.items()})
                    md.append(f"| {det} | {P['dets'][det]['thr']:.6g} | " + " | ".join(
                        (f"{at[a]['dr']:.0f}% of {at[a]['n']}, Q {at[a]['q_med']}" if a in at else "-") for a in ATTACK_LIST) + " |")
            md.append("")
        # ---- fine grid
        fine = fine_of(ds)
        if fine:
            D["fine"] = fine
            md += ["### Calibration grid: v27 (step 0.01) against the fine grid (step 0.001)", "",
                   "`strict` is the widest neighborhood that keeps Nat, Reup, Vid, Fine and Expl each at or below 0.5% on the test split. It is a diagnostic, not a calibration.", "",
                   "| variant | 1-rho v27 grid | 1-rho fine | 1-rho strict | Vid / Fine FPR % (v27 grid) | Vid / Fine FPR % (fine) | pooled test FPR % of Nat+Reup+Vid (v27 grid / fine) |", "|---|---|---|---|---|---|---|"]
            for name, r in fine.items():
                md.append(f"| {name} | {r['coarse']['width']:.4f} | {r['fine']['width']:.4f} | {r['strict']['width']:.4f} | "
                          f"{r['coarse']['fpr']['VID_te']:.2f} / {r['coarse']['fpr']['FINE_te']:.2f} | {r['fine']['fpr']['VID_te']:.2f} / {r['fine']['fpr']['FINE_te']:.2f} | "
                          f"{r['coarse']['test_pooled_calcats']:.2f} / {r['fine']['test_pooled_calcats']:.2f} |")
            md.append("")
            det = fine.get("TREMOR", {}).get("detection")
            if det:
                md += ["Detection by TREMOR at the three widths: " + "; ".join(
                    f"{tag}: {sum(v['detected'] for v in d_.values())}/{sum(v['n'] for v in d_.values())}" for tag, d_ in det.items()), ""]
        # ---- adaptive table
        al = Ledger(OUT / "active" / "ledger.jsonl").good()
        cells = defaultdict(list)
        for r in al.values():
            if r.get("ds") == ds:
                cells[(r["adapt"], r["defense"])].append(r)
        D["adaptive"] = {f"{a}|{d}": _cell(v) for (a, d), v in cells.items()}
        if cells:
            cols = [c for c in DEFS + ["None[sd]", "None[adv]", "TREMOR@fine", "TREMOR@strict"] + sorted({d for _, d in cells if "@rot" in d or "@once" in d})
                    if any(d == c for _, d in cells)]
            md += ["### Adaptive attacks (None is run directly, with the adaptive wrapper and no defense)", "",
                   "| attack | " + " | ".join(cols) + " |", "|---|" + "---|" * len(cols)]
            for a in ADAPT:
                if any(x == a for x, _ in cells):
                    md.append(f"| {a} | " + " | ".join(_fmt(_cell(cells.get((a, c), []))) for c in cols) + " |")
            md.append("")
            rot = [c for c in cols if c.startswith("TREMOR")]
            md += ["Median best distance and median rejected queries, OARS-HSJA: " + "; ".join(
                f"{c}: {D['adaptive'].get('OARS-HSJA|' + c, {}).get('best_med')} / {D['adaptive'].get('OARS-HSJA|' + c, {}).get('rej_med')}" for c in rot), ""]
            so = D["adaptive"].get("OARS-SignOPT|None")
            if so:
                md += [f"OARS-Sign-OPT without a defense: median {so.get('init_med')} queries in the initialization, {so.get('init_unfinished')} runs never left it.", ""]
        # ---- ablations
        bl = Ledger(OUT / "ablation" / "ledger.jsonl").good()
        ab = defaultdict(list)
        for r in bl.values():
            if r.get("ds") == ds:
                ab[r["key"].split("|")[1]].append(r)
        D["ablation"] = {k: dict(_cell(v), rho=(v[0].get("rho") if v else None)) for k, v in ab.items()}
        if ab:
            md += ["### Ablation rows, OARS-HSJA (the default row is the TREMOR cell above)", "", "| variant | 1-rho | ASR |", "|---|---|---|"]
            for k_ in sorted(ab):
                rho = D["ablation"][k_]["rho"]
                md.append(f"| {k_} | {'' if rho is None else format(1 - rho, '.4g')} | {_fmt(D['ablation'][k_])} |")
            md.append("")
        # ---- coupling
        f5 = OUT / "coupling" / f"d5_{ds}.json"
        if f5.exists():
            d5 = json.load(open(f5)); D["d5"] = d5
            md += ["### Worked example of Appendix D.5 with GPU quantities", "",
                   f"Median of |w| |phi - mu| over the {d5['n']} test images with the smallest margins: **{d5['A_median']:.3g}** "
                   f"(quartiles {d5['A_q25']:.3g} to {d5['A_q75']:.3g}). Median kappa^2 over {d5['n_points']} boundary points x 8 transforms: "
                   f"**{d5['kappa2_median']:.3g}**. tau (margin change of noise at the 0.1 scale): **{d5['tau_noise01']:.3g}**.", "",
                   "| neighborhood | 1-rho | sigma_rho | tau/sigma | P(sign agrees) | bits |", "|---|---|---|---|---|---|"]
            for n_, w in d5["widths"].items():
                md.append(f"| {n_} | {w['width']:.3g} | {w['sigma_rho']:.3g} | {w['tau_over_sigma']:.3g} | {w['p_agree']:.3f} | {w['bits']:.4f} |")
            md += ["", "| transform | L2 | margin change | kappa^2 | escape TREMOR | victim sim. | AdvQDet | PIHA | Blacklight (min to max over points) |", "|---|---|---|---|---|---|---|---|---|"]
            for t_ in d5["kappa2_by_transform"]:
                e = d5["esc_by_transform"][t_]; br = d5["esc_bl_range"][t_]
                md.append(f"| {t_} | {d5['l2_by_transform'][t_]:.3g} | {d5['dm_by_transform'][t_]:.3g} | {d5['kappa2_by_transform'][t_]:.2f} | "
                          f"{100*e['esc_TREMOR']:.0f}% | {100*e['esc_vsim']:.0f}% | {100*e['esc_adv']:.0f}% | {100*e['esc_piha']:.0f}% | {100*e['esc_bl']:.0f}% ({100*br[0]:.0f} to {100*br[1]:.0f}) |")
            md.append("")
            if d5.get("big_noise"):
                md += ["Noise at the sizes OARS uses against TREMOR (median over the boundary points; `bits` uses tau as a standard deviation: "
                       + ", ".join(f"{n_}: {w.get('bits_tau_std', float('nan')):.4f}" for n_, w in d5["widths"].items()) + "):", "",
                       "| noise L2 | margin change | label flips | " + " | ".join(k_ for k_ in next(iter(d5["big_noise"].values())) if k_.startswith("esc")) + " |",
                       "|---|---|---|" + "---|" * sum(k_.startswith("esc") for k_ in next(iter(d5["big_noise"].values())))]
                for sg, r in d5["big_noise"].items():
                    md.append(f"| {sg} | {r['mean_abs_dm']:.3g} | {100*r['flip']:.0f}% | " + " | ".join(f"{100*r[k_]:.0f}%" for k_ in r if k_.startswith("esc")) + " |")
                md.append("")
        fbf = OUT / "coupling" / f"border_flip_{ds}.json"
        if fbf.exists():
            bf = json.load(open(fbf)); D["border_flip"] = {k_: v_ for k_, v_ in bf.items() if k_ != "per_source"}
            md += ["### Border replacement with no attack", "",
                   f"A random border alone changes the label in {100 * bf['flip_rate_mean']:.1f}% of {bf['draws']} draws per source. "
                   f"{bf['sources_with_any_flip']} of {bf['n_src']} sources have at least one such border, {bf['sources_with_flip_at_first_draws']} have it in half of the draws or more.", ""]
        fb = OUT / f"benign_online_{ds}.json"
        if fb.exists():
            bo = json.load(open(fb)); D["benign_online"] = bo
            md += ["### Benign queries rejected online: witness alarm only, and with quarantine (the action Section 5 describes)", "",
                   "| width | mode | " + " | ".join(c.split("_")[0] + " % (users %)" for c in TEST_CATS) + " |", "|---|---|" + "---|" * len(TEST_CATS)]
            for tag, r in bo.items():
                for mode in ("witness_only", "with_quarantine"):
                    md.append(f"| {tag} (rho {r['thr']:.4g}) | {mode} | " + " | ".join(f"{r[mode][c]['rejected']:.2f} ({r[mode][c]['users']:.1f})" for c in TEST_CATS) + " |")
            md.append("")
        ff = OUT / "coupling" / f"frontier_{ds}.json"
        if ff.exists():
            fr = json.load(open(ff)); D["frontier"] = {}
            md += ["### Frontier (alarm probability of one probe batch of 48 against the cosine of its normal estimate)", "",
                   "| basis | delta | cos | TREMOR | Victim similarity only | AdvQDet-style | PIHA | Blacklight |", "|---|---|---|---|---|---|---|---|"]
            for basis in ("iso", "lowfreq"):
                for dl in FR_DELTAS:
                    rr = [r for r in fr if r["basis"] == basis and r["delta"] == dl]
                    if rr:
                        m = {k_: float(np.mean([r[k_] for r in rr])) for k_ in ("cos", "TREMOR", "Victim similarity only", "AdvQDet-style", "PIHA", "Blacklight")}
                        D["frontier"][f"{basis}|{dl}"] = dict(m, n=len(rr))
                        md.append(f"| {basis} | {dl} | {m['cos']:.3f} | " + " | ".join(f"{100*m[k_]:.0f}%" for k_ in ("TREMOR", "Victim similarity only", "AdvQDet-style", "PIHA", "Blacklight")) + " |")
            md.append("")
        fs = OUT / "extra" / f"scale_{ds}.json"
        if fs.exists():
            sc = json.load(open(fs)); D["scale"] = sc
            md += ["### Large store (Table 15)", "", "N counts the queries of other users that arrived. Only those at or below the margin threshold are stored (column `stored`).", ""]
            for tag, thr in sc["thr"].items():
                md += [f"rho = {thr:.4g} ({tag})", "", "| N | stored | " + " | ".join(c.split("_")[0] for c in TEST_CATS) + " |", "|---|---|" + "---|" * len(TEST_CATS)]
                for N in sc["sizes"]:
                    md.append(f"| {N:,d} | {sc['stored'][str(N)]:,d} | " + " | ".join(f"{sc['rows'][f'{tag}|{N}|{c}']['fpr']:.2f}" for c in TEST_CATS) + " |")
                md.append("")
    atomic_save_json(S, OUT / "v28_summary.json")
    open(OUT / "v28_report.md", "w", encoding="utf-8").write("\n".join(md) + "\n")
    zf_path = OUT / f"tremor_results_v28_{'_'.join(DS_LIST)}{'_quick' if V28_QUICK else ''}.zip"
    pats = ["v28_summary.json", "v28_report.md", "v28_deadline.json", "anchor_*.json", "passive_*.json", "channels_*.json", "benign_online_*.json", "imagenette_val_origin.json", "run_meta.json", "coupling/*.json",
            "extra/scale_*.json", "active/ledger*.jsonl", "ablation/ledger*.jsonl", "traces/ledger*.jsonl", "cache/sources_*.json", "logs/*.txt", "logs/*.out"]
    with zipfile.ZipFile(str(zf_path) + ".tmp", "w", zipfile.ZIP_DEFLATED) as zf:
        for pat in pats:
            for f in sorted(OUT.glob(pat)):
                zf.write(f, f.relative_to(OUT))
    os.replace(str(zf_path) + ".tmp", zf_path)
    log(f"report written: {OUT / 'v28_report.md'} ; bundle {zf_path} ({zf_path.stat().st_size / 2**20:.1f} MiB)")

# %% [code]
# ==============================================================================================
# v28-6. Run. Each phase resumes from its ledger. A phase that fails is logged and the next one starts.
# Sharded workers (TREMOR_SHARD=i/n) only run the phases s2 and active.
# ==============================================================================================
V28_ORDER = [("prep", phase_prep, False), ("s2", phase_s2, True), ("s3", phase_s3, False), ("active", phase_active, True),
             ("coupling", phase_coupling, False), ("scale", phase_scale, False), ("report", phase_report, False)]
for _name, _fn, _shardable in V28_ORDER:
    if not phase_on(_name) or (SHARDED and not _shardable):
        continue
    if _name != "report" and time_left() < 0:
        log(f"phase {_name} skipped: the time budget is used up", level="WARN"); continue
    _t0 = time.time()
    log(f"========== v28 phase {_name} starts; {time_left()/3600:.2f} h left")
    try:
        _fn()
        log(f"========== v28 phase {_name} returned after {(time.time() - _t0) / 60:.1f} min")
    except Exception as _e:
        log(f"v28 phase {_name} failed: {_e}\n{traceback.format_exc()}", level="ERROR")
    finally:
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()
if not SHARDED and (OUT / "v28_report.md").exists() and IN_NB:
    print(open(OUT / "v28_report.md", encoding="utf-8").read()[:6000])
