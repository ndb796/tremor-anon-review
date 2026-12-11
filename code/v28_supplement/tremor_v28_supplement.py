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

# ==============================================================================================
# Cell 1. Configuration, paths, logging, time budget, ledger.  Nothing here needs editing.
# ==============================================================================================
import os, sys, time, json, math, glob, shutil, hashlib, random, traceback, io, gc, tarfile, zipfile, subprocess
from pathlib import Path
from collections import Counter, defaultdict

RUN_NAME = "tremor_v27"
SMOKE = os.environ.get("TREMOR_SMOKE", "0") == "1"          # CPU smoke test in a sandbox only
HOME = Path(os.path.expanduser("~"))
WORK = HOME / "work" if (HOME / "work").exists() else HOME
OUT = Path(os.environ.get("TREMOR_OUT", str(WORK / ("tremor_runs_v18" if not SMOKE else "tremor_smoke_v18"))))
DATA = Path(os.environ.get("TREMOR_DATA", str(WORK / "tremor_data_v1")))   # download cache, shared with v1 and only added to
# Finished S0 to S2 outputs of the v1 notebook are reused if they exist (hard links for immutable files,
# copies for ledgers). Nothing in the v1 folder is changed. Set TREMOR_IMPORT="" to start from scratch.
IMPORT_FROM = os.environ.get("TREMOR_IMPORT", "")   # v18: self-contained; 처음부터 새로 측정
for p in [OUT, DATA, OUT / "logs", OUT / "traces", OUT / "benign", OUT / "active", OUT / "coupling",
          OUT / "ablation", OUT / "surrogate", OUT / "figures", OUT / "paper_artifacts" / "tables", OUT / "paper_artifacts" / "figures",
          OUT / "models", OUT / "cache"]:
    p.mkdir(parents=True, exist_ok=True)

# total wall-clock budget, counted from the very first start of this run folder (survives restarts)
BUDGET_H = float(os.environ.get("TREMOR_BUDGET_H", "84" if not SMOKE else "0.35"))
META = OUT / "run_meta.json"
if META.exists():
    _meta = json.load(open(META))
else:
    _meta = {"first_start": time.time(), "budget_h": BUDGET_H, "restarts": 0}
_meta["restarts"] = _meta.get("restarts", 0) + 1
_meta["last_start"] = time.time()
_meta["budget_h"] = BUDGET_H            # v21: 환경변수가 저장값을 항상 덮어쓴다
_meta["session_start"] = _meta["last_start"]
json.dump(_meta, open(META, "w"), indent=1)
T0 = _meta["session_start"]             # v21: 예산은 이번 세션 기준. 쉬는 시간은 세지 않는다
DEADLINE = T0 + _meta["budget_h"] * 3600.0

# stage shares of the budget (cumulative deadlines). Later stages can use time left by earlier ones.
# v27: 이어서 도는 실행(S0~S2 완료)은 남은 일에 맞춰 나누고, 처음부터 도는 실행은 예전 배분을 쓴다.
# 앞 단계가 남긴 시간은 뒤 단계가 이어 쓴다 (마감은 누적).
_FRESH = not all((OUT / f"DONE_{_s}").exists() for _s in ("S0_prep", "S1_benign", "S2_traces"))
if _FRESH:
    STAGE_SHARE = {"S0_prep": 0.03, "S1_benign": 0.03, "S2_traces": 0.20, "S3_passive": 0.03,
                   "S3c_consistency": 0.002, "S3v_visuals": 0.01, "S4_active": 0.45, "S4b_surrogate": 0.02,
                   "S5_coupling": 0.03, "S6_ablation": 0.08, "S4x_extend": 0.07, "S7_cost": 0.01, "S8_report": 0.038}
else:
    STAGE_SHARE = {"S0_prep": 0.002, "S1_benign": 0.002, "S2_traces": 0.002, "S3_passive": 0.03,
                   "S3c_consistency": 0.002, "S3v_visuals": 0.01, "S4_active": 0.56, "S4b_surrogate": 0.01,
                   "S5_coupling": 0.02, "S6_ablation": 0.17, "S4x_extend": 0.15, "S7_cost": 0.01, "S8_report": 0.032}
assert abs(sum(STAGE_SHARE.values()) - 1.0) < 1e-9
_cum, STAGE_DEADLINE = 0.0, {}
for _k, _v in STAGE_SHARE.items():
    _cum += _v
    STAGE_DEADLINE[_k] = T0 + _cum * _meta["budget_h"] * 3600.0


def time_left(stage=None):
    end = DEADLINE if stage is None else min(DEADLINE, STAGE_DEADLINE[stage])
    return end - time.time()


LOGF = open(OUT / "logs" / "run_log.txt", "a", buffering=1)


def log(*a, level="INFO"):
    el = (time.time() - T0) / 3600.0
    s = f"{time.strftime('%m-%d %H:%M:%S')} [{el:6.2f}h] {level:5s} | " + " ".join(str(x) for x in a)
    print(s, flush=True)
    LOGF.write(s + "\n")


def status(stage, **kw):
    st = {"stage": stage, "time": time.strftime("%Y-%m-%d %H:%M:%S"), "elapsed_h": round((time.time() - T0) / 3600, 3),
          "left_total_h": round(time_left() / 3600, 3)}
    st.update(kw)
    tmp = OUT / "status.json.tmp"
    json.dump(st, open(tmp, "w"), indent=1)
    os.replace(tmp, OUT / "status.json")


def atomic_save_json(obj, path):
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    json.dump(obj, open(tmp, "w"), indent=1, default=float)
    os.replace(tmp, path)


def atomic_save_np(path, **arrays):
    import numpy as np
    path = Path(path); tmp = path.with_name(path.name + ".tmp.npz")
    np.savez_compressed(tmp, **arrays)
    os.replace(tmp, path)


class Ledger:
    """Append-only JSONL of finished work units. Re-running skips keys already present."""

    def __init__(self, path):
        self.path = Path(path)
        self.done = {}
        if self.path.exists():
            for line in open(self.path):
                line = line.strip()
                if not line:
                    continue
                try:
                    r = json.loads(line)
                    self.done[r["key"]] = r
                except Exception:
                    pass   # a torn last line after a crash is ignored

    def has(self, key):
        return key in self.done

    def ok(self, key):
        """v27: finished without an error. A row with an error is retried and never enters a table."""
        r = self.done.get(key)
        return r is not None and "error" not in r

    def good(self):
        return {k: r for k, r in self.done.items() if "error" not in r}

    def errors(self):
        return {k: r for k, r in self.done.items() if "error" in r}

    def add(self, key, **rec):
        rec["key"] = key
        rec["t"] = time.time()
        with open(self.path, "a") as f:
            f.write(json.dumps(rec, default=float) + "\n")
            f.flush(); os.fsync(f.fileno())
        self.done[key] = rec


def stage_done(name):
    return (OUT / f"DONE_{name}").exists()


def mark_done(name, **info):
    atomic_save_json(dict(info, t=time.time()), OUT / f"DONE_{name}")
    log(f"stage {name} marked done", info)


log("=" * 100)
log(f"TREMOR run '{RUN_NAME}'  OUT={OUT}  DATA={DATA}  SMOKE={SMOKE}  restart #{_meta['restarts']}")
log(f"budget {_meta['budget_h']} h for THIS session (started {time.ctime(T0)}); time left {time_left()/3600:.2f} h")
log(("stage plan for a fresh run: " if _FRESH else "stage plan for a continued run (S0 to S2 done): ")
    + ", ".join(f"{_k} by {(STAGE_DEADLINE[_k] - T0) / 3600:.1f} h" for _k in STAGE_SHARE))


# ==============================================================================================
# Cell 2. Packages. Installs only what is missing (uv venv has no pip, so uv is tried first).
# ==============================================================================================
import importlib


def _ensure(mod, pkg=None):
    try:
        importlib.import_module(mod)
        return True
    except Exception:
        pass
    pkg = pkg or mod
    for cmd in ([["uv", "pip", "install", "--python", sys.executable, pkg]],
                [[sys.executable, "-m", "pip", "install", "-q", pkg]]):
        try:
            r = subprocess.run(cmd[0], capture_output=True, text=True, timeout=900)
            if r.returncode == 0:
                importlib.invalidate_caches()
                importlib.import_module(mod)
                log(f"installed {pkg} via {cmd[0][0]}")
                return True
        except Exception as e:
            log(f"install attempt {cmd[0][:2]} for {pkg} failed: {e}", level="WARN")
    log(f"could not install {pkg}; the parts that need it will be skipped", level="WARN")
    return False


for _m, _p in [("numpy", None), ("scipy", None), ("pandas", None), ("matplotlib", None), ("PIL", "pillow"), ("sklearn", "scikit-learn")]:
    _ensure(_m, _p)
HAVE_OPENCLIP = False   # v25: v19~v23 모든 실행이 ViT-B/16 이었으므로 일관성을 위해 고정

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from PIL import Image, ImageEnhance, ImageFilter
try:
    from IPython.display import display, Image as IPImage
    IN_NB = True
except Exception:
    IN_NB = False

DEV = torch.device("cuda" if torch.cuda.is_available() else "cpu")
torch.backends.cuda.matmul.allow_tf32 = False      # deterministic labels near the boundary matter more than speed
torch.backends.cudnn.allow_tf32 = False
torch.backends.cudnn.benchmark = False
if DEV.type == "cuda":
    free, total = torch.cuda.mem_get_info()
    GPU_FREE_GB = free / 2**30
    log(f"GPU {torch.cuda.get_device_name(0)}  capability {torch.cuda.get_device_capability(0)}  "
        f"free {free/2**30:.1f} / {total/2**30:.1f} GiB  torch {torch.__version__}")
    if GPU_FREE_GB < 6:
        log("less than 6 GiB free on the GPU (other experiments running?). Batch sizes will be reduced.", level="WARN")
else:
    GPU_FREE_GB = 0.0
    log(f"no CUDA device, running on CPU  torch {torch.__version__}", level="WARN" if not SMOKE else "INFO")
BATCH_BIG = 2048 if GPU_FREE_GB > 16 else (1024 if GPU_FREE_GB > 8 else 256)
if SMOKE:
    BATCH_BIG = 128
plt.rcParams.update({"font.size": 9, "pdf.fonttype": 42, "ps.fonttype": 42, "figure.dpi": 110})


def show_fig(path):
    if IN_NB:
        try:
            display(IPImage(filename=str(path)))
        except Exception:
            pass


def seed_all(s):
    random.seed(s); np.random.seed(s); torch.manual_seed(s)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(s)


# ==============================================================================================
# Cell 3. Models. CIFAR-10 architectures are written here and their public weights are loaded
# with weights_only=True after a hash check. ImageNet models come from torchvision.
# Every wrapper returns logits, the penultimate representation phi, and an early-layer summary.
# ==============================================================================================
import urllib.request

CIFAR_MEAN, CIFAR_STD = (0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010)
IMNET_MEAN, IMNET_STD = (0.485, 0.456, 0.406), (0.229, 0.224, 0.225)
CIFAR_URLS = {
    "resnet20": "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet20-4118986f.pt",
    "resnet56": "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/resnet/cifar10_resnet56-187c023a.pt",
    "vgg13_bn": "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/vgg/cifar10_vgg13_bn-c01e4a43.pt",
    "mobilenetv2_x1_0": "https://github.com/chenyaofo/pytorch-cifar-models/releases/download/mobilenetv2/cifar10_mobilenetv2_x1_0-fe6a5b48.pt",
}


def download(url, dst, sha_prefix=None, tries=4):
    dst = Path(dst)
    if dst.exists() and dst.stat().st_size > 0:
        return dst
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".part")
    for t in range(tries):
        try:
            log(f"downloading {url}")
            with urllib.request.urlopen(url, timeout=120) as r, open(tmp, "wb") as f:
                shutil.copyfileobj(r, f, length=1 << 20)
            if sha_prefix:
                h = hashlib.sha256(open(tmp, "rb").read()).hexdigest()
                if not h.startswith(sha_prefix):
                    raise IOError(f"hash mismatch {h[:8]} != {sha_prefix}")
            os.replace(tmp, dst)
            return dst
        except Exception as e:
            log(f"download failed ({t+1}/{tries}): {e}", level="WARN")
            time.sleep(5 * (t + 1))
    raise RuntimeError(f"could not download {url}")


def _c3(i, o, s=1):
    return nn.Conv2d(i, o, 3, s, 1, bias=False)


class _Block(nn.Module):
    def __init__(self, inp, planes, stride=1, down=None):
        super().__init__()
        self.conv1 = _c3(inp, planes, stride); self.bn1 = nn.BatchNorm2d(planes); self.relu = nn.ReLU(inplace=True)
        self.conv2 = _c3(planes, planes); self.bn2 = nn.BatchNorm2d(planes); self.downsample = down

    def forward(self, x):
        o = self.relu(self.bn1(self.conv1(x))); o = self.bn2(self.conv2(o))
        return self.relu(o + (x if self.downsample is None else self.downsample(x)))


class CifarResNet(nn.Module):
    def __init__(self, layers, nc=10):
        super().__init__()
        self.inplanes = 16
        self.conv1 = _c3(3, 16); self.bn1 = nn.BatchNorm2d(16); self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._mk(16, layers[0]); self.layer2 = self._mk(32, layers[1], 2); self.layer3 = self._mk(64, layers[2], 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1)); self.fc = nn.Linear(64, nc)

    def _mk(self, planes, n, stride=1):
        down = None
        if stride != 1 or self.inplanes != planes:
            down = nn.Sequential(nn.Conv2d(self.inplanes, planes, 1, stride, bias=False), nn.BatchNorm2d(planes))
        L = [_Block(self.inplanes, planes, stride, down)]; self.inplanes = planes
        L += [_Block(planes, planes) for _ in range(1, n)]
        return nn.Sequential(*L)

    def parts(self, x):
        x = self.relu(self.bn1(self.conv1(x))); x = self.layer1(x); x = self.layer2(x)
        e = x.mean((2, 3)); x = self.layer3(x)
        h = torch.flatten(self.avgpool(x), 1)
        return self.fc(h), h, e


class CifarVGG(nn.Module):
    CFG = [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']

    def __init__(self, nc=10):
        super().__init__()
        L, c = [], 3
        for v in self.CFG:
            if v == 'M':
                L.append(nn.MaxPool2d(2, 2))
            else:
                L += [nn.Conv2d(c, v, 3, padding=1), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]; c = v
        self.features = nn.Sequential(*L)
        self.classifier = nn.Sequential(nn.Linear(512, 512), nn.ReLU(True), nn.Dropout(), nn.Linear(512, 512),
                                        nn.ReLU(True), nn.Dropout(), nn.Linear(512, nc))

    def parts(self, x):
        e = None
        for i, m in enumerate(self.features):
            x = m(x)
            if i == 13:            # after the third conv block
                e = x.mean((2, 3))
        h = torch.flatten(x, 1)
        return self.classifier(h), h, e


def _mdiv(v, d=8):
    nv = max(d, int(v + d / 2) // d * d)
    return nv + d if nv < 0.9 * v else nv


class _CBR(nn.Sequential):
    def __init__(self, i, o, k=3, s=1, g=1):
        super().__init__(nn.Conv2d(i, o, k, s, (k - 1) // 2, groups=g, bias=False), nn.BatchNorm2d(o), nn.ReLU6(inplace=True))


class _IR(nn.Module):
    def __init__(self, inp, oup, stride, t):
        super().__init__()
        hid = int(round(inp * t)); self.res = stride == 1 and inp == oup
        L = [] if t == 1 else [_CBR(inp, hid, 1)]
        L += [_CBR(hid, hid, 3, stride, hid), nn.Conv2d(hid, oup, 1, 1, 0, bias=False), nn.BatchNorm2d(oup)]
        self.conv = nn.Sequential(*L)

    def forward(self, x):
        return x + self.conv(x) if self.res else self.conv(x)


class CifarMobileNetV2(nn.Module):
    def __init__(self, nc=10, wm=1.0):
        super().__init__()
        setting = [[1, 16, 1, 1], [6, 24, 2, 1], [6, 32, 3, 2], [6, 64, 4, 2], [6, 96, 3, 1], [6, 160, 3, 2], [6, 320, 1, 1]]
        ic = _mdiv(32 * wm); self.last = _mdiv(1280 * max(1.0, wm))
        feats = [_CBR(3, ic, 3, 1)]
        for t, c, n, s in setting:
            oc = _mdiv(c * wm)
            for i in range(n):
                feats.append(_IR(ic, oc, s if i == 0 else 1, t)); ic = oc
        feats.append(_CBR(ic, self.last, 1))
        self.features = nn.Sequential(*feats)
        self.classifier = nn.Sequential(nn.Dropout(0.2), nn.Linear(self.last, nc))

    def parts(self, x):
        e = None
        for i, m in enumerate(self.features):
            x = m(x)
            if i == 7:
                e = x.mean((2, 3))
        h = x.mean((2, 3))
        return self.classifier(h), h, e


class Wrapped(nn.Module):
    """[0,1] input -> dict(logits, h, e). Normalization inside."""

    def __init__(self, core, mean, std, name, kind):
        super().__init__()
        self.core, self.name, self.kind = core, name, kind
        self.register_buffer("mean", torch.tensor(mean).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(std).view(1, 3, 1, 1))

    def parts(self, x):
        return self.core_parts((x - self.mean) / self.std)

    def core_parts(self, z):
        return self.core.parts(z)

    def forward(self, x):
        return self.parts(x)[0]


class TVWrapped(Wrapped):
    def core_parts(self, z):
        m = self.core
        if self.kind == "resnet":
            x = m.maxpool(m.relu(m.bn1(m.conv1(z)))); x = m.layer1(x); x = m.layer2(x)
            e = x.mean((2, 3)); x = m.layer4(m.layer3(x)); h = torch.flatten(m.avgpool(x), 1)
            return m.fc(h), h, e
        if self.kind == "vit":
            x = m._process_input(z); n = x.shape[0]
            x = torch.cat([m.class_token.expand(n, -1, -1), x], 1)
            x = m.encoder.dropout(x + m.encoder.pos_embedding)
            e = None
            for i, blk in enumerate(m.encoder.layers):
                x = blk(x)
                if i == len(m.encoder.layers) // 2 - 1:
                    e = x.mean(1)
            h = m.encoder.ln(x)[:, 0]
            return m.heads(h), h, e
        if self.kind == "densenet":
            f = F.relu(m.features(z)); h = F.adaptive_avg_pool2d(f, 1).flatten(1)
            return m.classifier(h), h, h[:, :256]
        raise ValueError(self.kind)


def _freeze(net):
    net = net.eval().to(DEV)
    for p in net.parameters():
        p.requires_grad_(False)
    return net


def load_cifar_model(name):
    path = download(CIFAR_URLS[name], OUT / "models" / f"cifar10_{name}.pt", sha_prefix=CIFAR_URLS[name].split("-")[-1][:8])
    core = {"resnet20": lambda: CifarResNet([3, 3, 3]), "resnet56": lambda: CifarResNet([9, 9, 9]),
            "vgg13_bn": CifarVGG, "mobilenetv2_x1_0": CifarMobileNetV2}[name]()
    core.load_state_dict(torch.load(path, map_location="cpu", weights_only=True))
    return _freeze(Wrapped(core, CIFAR_MEAN, CIFAR_STD, name, "cifar"))


def load_imagenet_model(name):
    tv = torchvision.models
    if SMOKE:      # no internet in the sandbox: random weights, same code path
        core = {"resnet50": lambda: tv.resnet18(weights=None), "vit_b_16": lambda: tv.resnet18(weights=None),
                "densenet121": lambda: tv.resnet18(weights=None)}[name]()
        kind = "resnet"
    elif name == "resnet50":
        core, kind = tv.resnet50(weights=tv.ResNet50_Weights.IMAGENET1K_V2), "resnet"
    elif name == "vit_b_16":
        core, kind = tv.vit_b_16(weights=tv.ViT_B_16_Weights.IMAGENET1K_V1), "vit"
    elif name == "densenet121":
        core, kind = tv.densenet121(weights=tv.DenseNet121_Weights.IMAGENET1K_V1), "densenet"
    else:
        raise ValueError(name)
    return _freeze(TVWrapped(core, IMNET_MEAN, IMNET_STD, name, kind))


@torch.no_grad()
def run_parts(net, X, bs=None):
    """X: float tensor in [0,1] (any device). Returns logits, h, e as float32 CPU tensors."""
    bs = bs or (BATCH_BIG if X.shape[-1] <= 64 else max(32, BATCH_BIG // 8))
    Ls, Hs, Es = [], [], []
    for i in range(0, X.shape[0], bs):
        l, h, e = net.parts(X[i:i + bs].to(DEV, non_blocking=True).float())
        Ls.append(l.float().cpu()); Hs.append(h.float().cpu()); Es.append(e.float().cpu())
    return torch.cat(Ls), torch.cat(Hs), torch.cat(Es)


def _parts_big(net, X, bs=256):
    """v27: a big ImageNet batch goes through the network in chunks of 256, so GPU memory never spills
    into system memory. CIFAR-10 batches and small batches take the original single call."""
    if X.shape[-1] <= 64 or X.shape[0] <= bs:
        return net.parts(X)
    outs = [net.parts(X[i:i + bs]) for i in range(0, X.shape[0], bs)]
    return tuple(torch.cat([o[k] for o in outs]) for k in range(len(outs[0])))


def margins_t(logits):
    s = torch.topk(logits, 2, dim=1).values
    return s[:, 0] - s[:, 1]


# ==============================================================================================
# Cell 4. Data. CIFAR-10 from torchvision. Imagenette and Imagewoof (fast.ai) for the ImageNet
# subset, mapped to ImageNet-1k indices, so the victims keep their full 1,000-way heads.
# ==============================================================================================
WNID2IDX = {  # Imagenette
    "n01440764": 0, "n02102040": 217, "n02979186": 482, "n03000684": 491, "n03028079": 497,
    "n03394916": 566, "n03417042": 569, "n03425413": 571, "n03445777": 574, "n03888605": 701,
    # Imagewoof
    "n02086240": 155, "n02087394": 159, "n02088364": 162, "n02089973": 167, "n02093754": 182,
    "n02096294": 193, "n02099601": 207, "n02105641": 229, "n02111889": 258, "n02115641": 273}
FASTAI = {"nette": "https://s3.amazonaws.com/fast-ai-imageclas/imagenette2-320.tgz",
          "woof": "https://s3.amazonaws.com/fast-ai-imageclas/imagewoof2-320.tgz"}
IM_RES = 224 if not SMOKE else 64


def _safe_extract(tgz, dst):
    dst = Path(dst).resolve()
    with tarfile.open(tgz) as tf:
        for m in tf.getmembers():
            p = (dst / m.name).resolve()
            if not str(p).startswith(str(dst)) or m.issym() or m.islnk():
                raise RuntimeError(f"unsafe member {m.name}")
        tf.extractall(dst)


def get_cifar():
    cache = DATA / "cifar10_u8.npz"
    if cache.exists():
        d = np.load(cache)
        return {k: d[k] for k in d.files}
    if SMOKE:   # sandbox: local JPEG mirror of the test set only
        import glob as _g
        cls = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
        xs, ys = [], []
        for ci, c in enumerate(cls):
            for f in sorted(_g.glob(f"./data{c}/*"))[:300]:
                xs.append(np.asarray(Image.open(f).convert("RGB"), dtype=np.uint8)); ys.append(ci)
        x = np.stack(xs); y = np.array(ys)
        p = np.random.default_rng(0).permutation(len(y))
        x, y = x[p], y[p]
        d = dict(train_x=x[:1500], train_y=y[:1500], test_x=x[1500:], test_y=y[1500:])
    else:
        tr = torchvision.datasets.CIFAR10(str(DATA), train=True, download=True)
        te = torchvision.datasets.CIFAR10(str(DATA), train=False, download=True)
        d = dict(train_x=np.asarray(tr.data, dtype=np.uint8), train_y=np.asarray(tr.targets),
                 test_x=np.asarray(te.data, dtype=np.uint8), test_y=np.asarray(te.targets))
    np.savez(cache, **d)
    return d


def _prep_im(path, size=IM_RES, keep=False):
    """keep=False: resize shorter side to size*256/224 and center crop size. keep=True: return the
    full image resized so that its shorter side is round(size*1.43) (camera source for video)."""
    im = Image.open(path).convert("RGB")
    w, h = im.size
    if keep:
        s = int(round(size * 1.43)) / min(w, h)
        return np.asarray(im.resize((max(1, int(w * s)), max(1, int(h * s))), Image.BICUBIC), dtype=np.uint8)
    s = (size * 256 / 224) / min(w, h)
    im = im.resize((max(size, int(round(w * s))), max(size, int(round(h * s)))), Image.BICUBIC)
    W, H = im.size; l, t = (W - size) // 2, (H - size) // 2
    return np.asarray(im.crop((l, t, l + size, t + size)), dtype=np.uint8)


def get_imnet_subset():
    """Returns dict with file lists per (source set, split) and labels (ImageNet indices)."""
    meta_f = DATA / "imnet_subset_meta.json"
    if meta_f.exists():
        return json.load(open(meta_f))
    meta = {"items": []}
    if SMOKE:
        fake = DATA / "fake_imnet"; fake.mkdir(exist_ok=True)
        rng = np.random.default_rng(0)
        wn = list(WNID2IDX)
        for i in range(2400):
            w = wn[i % 20]; split = "train" if i % 3 else "val"
            p = fake / f"{w}_{i}.png"
            if not p.exists():
                base = rng.integers(0, 255, size=(1, 1, 3))
                img = np.clip(base + rng.normal(0, 40, size=(96, 112, 3)), 0, 255).astype(np.uint8)
                Image.fromarray(img).save(p)
            meta["items"].append(dict(path=str(p), wnid=w, y=WNID2IDX[w], set="nette" if i % 20 < 10 else "woof", split=split))
    else:
        for key, url in FASTAI.items():
            tgz = download(url, DATA / Path(url).name)
            root = DATA / Path(url).name.replace(".tgz", "")
            if not root.exists():
                log(f"extracting {tgz.name}")
                _safe_extract(tgz, DATA)
            for split in ["train", "val"]:
                for wdir in sorted((root / split).iterdir()):
                    if wdir.name not in WNID2IDX:
                        continue
                    for f in sorted(wdir.iterdir()):
                        meta["items"].append(dict(path=str(f), wnid=wdir.name, y=WNID2IDX[wdir.name], set=key, split=split))
    atomic_save_json(meta, meta_f)
    return meta


def load_im_batch(items, keep=False):
    return [_prep_im(it["path"], keep=keep) for it in items] if keep else np.stack([_prep_im(it["path"]) for it in items])


def u8_to_t(x_u8):
    return torch.from_numpy(np.ascontiguousarray(x_u8)).permute(0, 3, 1, 2).float().div(255.0)


def t_to_u8(x):
    return (x.clamp(0, 1) * 255).round().byte().permute(0, 2, 3, 1).cpu().numpy()


# experiment plan: datasets, victims and surrogates
PLAN = {
    "c10": dict(victims=["resnet20", "resnet56", "vgg13_bn", "mobilenetv2_x1_0"], main="resnet20",
                surrogate={"resnet20": "vgg13_bn", "resnet56": "mobilenetv2_x1_0", "vgg13_bn": "resnet56",
                           "mobilenetv2_x1_0": "resnet20"},
                gwad_heldout={"resnet20": "resnet56", "resnet56": "resnet20", "vgg13_bn": "resnet20", "mobilenetv2_x1_0": "resnet20"},
                budget=5000 if not SMOKE else 150, nsrc=60 if not SMOKE else 2, eps_l2=0.5, eps_linf=8 / 255, d=64),
    "in": dict(victims=["resnet50", "vit_b_16"], main="resnet50",
               surrogate={"resnet50": "densenet121", "vit_b_16": "densenet121"},
               gwad_heldout={"resnet50": "vit_b_16", "vit_b_16": "resnet50"},
               budget=10000 if not SMOKE else 100, nsrc=40 if not SMOKE else 1, eps_l2=10.0, eps_linf=4 / 255, d=128),
}
if SMOKE:
    PLAN["c10"]["victims"] = ["resnet20", "resnet56"]
    PLAN["in"]["victims"] = ["resnet50"]

# v18.2: TREMOR_DATASETS 로 데이터셋 분리 실행 (cifar / imagenet / both). 미선택 데이터셋은 키는 남기고 victims만 비워서 공격을 돌리지 않는다.
_SEL = os.environ.get("TREMOR_DATASETS", "both").strip().lower()
_ALIAS = {"cifar": "c10", "c10": "c10", "imagenet": "in", "in": "in", "imnet": "in", "imgnet": "in"}
if _SEL and _SEL not in ("both", "all"):
    _keep = {_ALIAS.get(x.strip(), x.strip()) for x in _SEL.split(",")}
    for _ds in list(PLAN):
        if _ds not in _keep:
            PLAN[_ds]["victims"] = []
    print(f"[TREMOR_DATASETS={_SEL}] active datasets = {[d for d in PLAN if PLAN[d]['victims']]}")


def load_victim(ds, name):
    return load_cifar_model(name) if ds == "c10" else load_imagenet_model(name)


# ==============================================================================================
# Cell 5. Signatures. For every query the service sees, we compute what each detector needs,
# on the GPU, and keep only these compact signatures (no images are stored).
# ==============================================================================================
D_MAX = 256                      # TREMOR sketch is stored at 256 dims; smaller sketches are prefixes
KEY_SEED = 0x5EC12E7             # the defender's secret key (sketch projection and LSH)
BL_Q, BL_TOP = 50, 50
BL_W = {"c10": 20, "in": 50}
LEE = {"c10": dict(q=80, w=20, r=45, cap=15, thr=33), "in": dict(q=80, w=50, r=75, cap=20, thr=7)}
GWAD_WIN = 32
_rng_key = np.random.default_rng(KEY_SEED)


class SketchSpace:
    """Centered, normalized features followed by a keyed Gaussian projection to D_MAX dims."""

    def __init__(self, mu, seed):
        self.mu = torch.as_tensor(mu, dtype=torch.float32, device=DEV).view(1, -1)
        g = torch.Generator(device="cpu").manual_seed(int(seed))
        self.P = (torch.randn(self.mu.shape[1], D_MAX, generator=g) / math.sqrt(D_MAX)).to(DEV)

    def __call__(self, feats):
        z = feats.to(DEV).float() - self.mu
        z = z / z.norm(dim=1, keepdim=True).clamp_min(1e-8)
        return (z @ self.P).half()          # unnormalized; normalize after taking a prefix


def sk_norm(s, d):
    s = s[:, :d].float()
    return s / s.norm(dim=1, keepdim=True).clamp_min(1e-8)


# ---------------------------------------------------------------- Blacklight-style hashing (GPU)
_BL_COEF = {}


def _bl_coef(w, dev):
    if (w, dev) not in _BL_COEF:
        g = torch.Generator(device="cpu").manual_seed(1234567 + w)
        a = torch.randint(1, 2**40, (w,), generator=g, dtype=torch.int64)
        b = torch.randint(1, 2**40, (w,), generator=g, dtype=torch.int64)
        _BL_COEF[(w, dev)] = (a.to(dev), b.to(dev))
    return _BL_COEF[(w, dev)]


@torch.no_grad()
def blacklight_sig(X, w, q=BL_Q, top=BL_TOP):
    """Top `top` distinct window hashes of the quantized, flattened HWC image (Blacklight)."""
    u8 = (X.clamp(0, 1) * 255).round().to(torch.int64)
    v = (u8 // q).permute(0, 2, 3, 1).reshape(X.shape[0], -1)
    L = v.shape[1] - w + 1
    a, b = _bl_coef(w, v.device)
    h1 = torch.zeros(v.shape[0], L, dtype=torch.int64, device=v.device); h2 = torch.zeros_like(h1)
    for i in range(w):
        sl = v[:, i:i + L]
        h1 += a[i] * sl; h2 += b[i] * sl
    h = h1 ^ (h2 << 13) ^ (h2 >> 7)
    hs = torch.sort(h, dim=1, descending=True).values
    new = torch.ones_like(hs, dtype=torch.bool); new[:, 1:] = hs[:, 1:] != hs[:, :-1]
    out = torch.zeros(X.shape[0], top, dtype=torch.int64, device=v.device)
    for r in range(X.shape[0]):
        u = hs[r][new[r]][:top]
        out[r, :u.shape[0]] = u
    return out.cpu()


# ---------------------------------------------------------------- perceptual hash (GPU)
_DCT32 = None


@torch.no_grad()
def phash_sig(X):
    global _DCT32
    if _DCT32 is None or _DCT32.device != X.device:
        n = 32; i = torch.arange(n, dtype=torch.float64)
        M = torch.cos(math.pi * (2 * i[None, :] + 1) * i[:, None] / (2 * n)); M[0] /= math.sqrt(2)
        _DCT32 = (M * math.sqrt(2 / n)).float().to(X.device)
    g = (0.299 * X[:, 0] + 0.587 * X[:, 1] + 0.114 * X[:, 2]).unsqueeze(1)
    g = F.interpolate(g, size=(32, 32), mode="area")[:, 0]
    C = (_DCT32 @ g @ _DCT32.T)[:, :8, :8].reshape(X.shape[0], 64)
    med = C[:, 1:].median(dim=1, keepdim=True).values
    bits = (C > med).to(torch.int64)
    sh = torch.arange(63, device=X.device)
    return (bits[:, :63] << sh).sum(1).cpu()      # 63 bits, positive int64


_POP8 = torch.tensor([bin(i).count("1") for i in range(256)], dtype=torch.int16)


def popcount64(x):
    """x: int64 tensor -> popcount (int16)."""
    lut = _POP8.to(x.device)
    b = x.contiguous().view(torch.uint8).view(*x.shape, 8).long()
    return lut[b].sum(-1)


# ---------------------------------------------------------------- Lee et al. salted windows
_LEE_POS = {}


def _lee_positions(ds, L):
    key = (ds, L)
    if key not in _LEE_POS:
        p = LEE[ds]; rng = np.random.default_rng(KEY_SEED + 17)
        pos = []
        tries = 0
        while len(pos) < p["r"] and tries < 100000:
            c = int(rng.integers(0, L - p["w"]))
            if all(abs(c - o) >= p["w"] - p["cap"] for o in pos):
                pos.append(c)
            tries += 1
        _LEE_POS[key] = torch.tensor(sorted(pos), dtype=torch.int64)
    return _LEE_POS[key]


_LEE_SALT = {}


def _lee_salt(L, dev):
    """Secret per-position rounding thresholds. Fixed over time, so near-duplicates quantize alike
    except where a value crosses its own secret threshold."""
    key = (L, str(dev))
    if key not in _LEE_SALT:
        g = torch.Generator(device="cpu").manual_seed(KEY_SEED + 31)
        _LEE_SALT[key] = torch.rand(L, generator=g).to(dev)
    return _LEE_SALT[key]


@torch.no_grad()
def lee_sig(X, ds, gen=None):
    p = LEE[ds]
    v = (X.clamp(0, 1) * 255).permute(0, 2, 3, 1).reshape(X.shape[0], -1)
    lo = torch.floor(v / p["q"]); frac = v / p["q"] - lo
    rnd = _lee_salt(v.shape[1], v.device)[None, :]
    vq = (lo + (frac > rnd).float()).to(torch.int64)           # salted randomized quantization
    pos = _lee_positions(ds, v.shape[1]).to(v.device)
    a, b = _bl_coef(p["w"], v.device)
    idx = pos[:, None] + torch.arange(p["w"], device=v.device)[None, :]
    win = vq[:, idx]                                           # B, r, w
    h = (win * a).sum(-1) ^ ((win * b).sum(-1) << 11)
    return h.cpu()


# ---------------------------------------------------------------- pixel sketch (ablation)
@torch.no_grad()
def pixel_feats(X):
    return F.adaptive_avg_pool2d(X, 8).flatten(1).float()


def softmax_top(logits, k):
    p = torch.softmax(logits.float(), 1)
    v, i = torch.topk(p, min(k, p.shape[1]), dim=1)
    return v.half(), i.to(torch.int16)


class SigMaker:
    """Computes every signature for a batch of queries. `spaces` holds the keyed sketch spaces of
    the victim (penultimate, logits, early layer, pixels, public encoder)."""

    def __init__(self, ds, victim, spaces, enc_sd, enc_adv):
        self.ds, self.victim, self.sp = ds, victim, spaces
        self.enc_sd, self.enc_adv = enc_sd, enc_adv
        self.gen = torch.Generator(device="cpu").manual_seed(KEY_SEED + 99)
        self.topk = 10 if ds == "c10" else 20

    @torch.no_grad()
    def __call__(self, X, out=None):
        X = X.to(DEV, non_blocking=True).float()
        if out is None:
            out = self.victim.parts(X)
        logits, h, e = [t.float() for t in out]
        sig = {}
        sig["lab"] = logits.argmax(1).to(torch.int16).cpu()
        sig["mar"] = margins_t(logits).half().cpu()
        pv, pi = softmax_top(logits, self.topk); sig["pv"] = pv.cpu(); sig["pi"] = pi.cpu()
        sig["s_phi"] = self.sp["phi"](h).cpu()
        sig["s_logit"] = self.sp["logit"](logits).cpu()[:, :64]
        sig["s_early"] = self.sp["early"](e).cpu()[:, :128]
        sig["s_pix"] = self.sp["pix"](pixel_feats(X)).cpu()[:, :128]
        fa = self.enc_adv(X); fs = fa if self.enc_sd is self.enc_adv else self.enc_sd(X)
        sig["s_pub"] = self.sp["pub"](fa).cpu()[:, :128]
        sig["f_adv"] = F.normalize(fa.float(), dim=1).half().cpu()
        sig["f_sd"] = F.normalize(fs.float(), dim=1).half().cpu()
        sig["bl"] = blacklight_sig(X, BL_W[self.ds])
        sig["ph"] = phash_sig(X)
        sig["lee"] = lee_sig(X, self.ds, self.gen)
        return sig


def cat_sigs(lst):
    if not lst:
        return {}
    return {k: torch.cat([d[k] for d in lst]) for k in lst[0]}


def sigs_to_np(sig):
    return {k: (v.numpy() if hasattr(v, "numpy") else np.asarray(v)) for k, v in sig.items()}


# ==============================================================================================
# Cell 6. Similarity encoders for the baselines. SD gets a contrastive encoder, the AdvQDet-style
# detector an adversarially contrastive one (CIFAR-10). On ImageNet both use the CLIP ViT-B/32
# image tower that AdvQDet builds on. Training resumes from the last finished epoch.
# ==============================================================================================
class _RB(nn.Module):
    def __init__(self, i, o, s):
        super().__init__()
        self.c1 = nn.Conv2d(i, o, 3, s, 1, bias=False); self.b1 = nn.BatchNorm2d(o)
        self.c2 = nn.Conv2d(o, o, 3, 1, 1, bias=False); self.b2 = nn.BatchNorm2d(o)
        self.sc = nn.Sequential() if (s == 1 and i == o) else nn.Sequential(nn.Conv2d(i, o, 1, s, bias=False), nn.BatchNorm2d(o))

    def forward(self, x):
        return F.relu(self.b2(self.c2(F.relu(self.b1(self.c1(x))))) + self.sc(x))


class SmallResNet18(nn.Module):
    def __init__(self, dim=128):
        super().__init__()
        self.stem = nn.Sequential(nn.Conv2d(3, 64, 3, 1, 1, bias=False), nn.BatchNorm2d(64), nn.ReLU(inplace=True))
        L, c = [], 64
        for o, s in [(64, 1), (64, 1), (128, 2), (128, 1), (256, 2), (256, 1), (512, 2), (512, 1)]:
            L.append(_RB(c, o, s)); c = o
        self.body = nn.Sequential(*L)
        self.head = nn.Sequential(nn.Linear(512, 512), nn.ReLU(inplace=True), nn.Linear(512, dim))
        self.register_buffer("mean", torch.tensor(CIFAR_MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(CIFAR_STD).view(1, 3, 1, 1))

    def forward(self, x):
        z = self.body(self.stem((x - self.mean) / self.std)).mean((2, 3))
        return self.head(z)


def _augment(x, gen_noise=0.03):
    B, _, H, W = x.shape
    s = torch.empty(B, device=x.device).uniform_(0.6, 1.0)
    tx = torch.empty(B, device=x.device).uniform_(-1, 1) * (1 - s); ty = torch.empty(B, device=x.device).uniform_(-1, 1) * (1 - s)
    th = torch.zeros(B, 2, 3, device=x.device); th[:, 0, 0] = s; th[:, 1, 1] = s; th[:, 0, 2] = tx; th[:, 1, 2] = ty
    flip = torch.rand(B, device=x.device) < 0.5; th[flip, 0, 0] *= -1
    x = F.grid_sample(x, F.affine_grid(th, x.shape, align_corners=False), align_corners=False, padding_mode="reflection")
    b = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.7, 1.3); c = torch.empty(B, 1, 1, 1, device=x.device).uniform_(0.7, 1.3)
    m = x.mean((1, 2, 3), keepdim=True); x = (x - m) * c + m * b
    x = x + gen_noise * torch.randn_like(x) * torch.rand(B, 1, 1, 1, device=x.device)
    return x.clamp(0, 1)


def nt_xent(z1, z2, t=0.2):
    z = F.normalize(torch.cat([z1, z2]), dim=1); n = z1.shape[0]
    sim = z @ z.T / t; sim.fill_diagonal_(-1e9)
    tgt = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, tgt)


def train_cifar_encoder(kind, train_x, epochs, budget_s):
    """kind in {'sd', 'adv'}. Saves after every epoch and resumes."""
    ck = OUT / "models" / f"enc_c10_{kind}.pt"
    net = SmallResNet18().to(DEV)
    opt = torch.optim.SGD(net.parameters(), lr=0.06, momentum=0.9, weight_decay=5e-4)
    start = 0
    if ck.exists():
        st = torch.load(ck, map_location="cpu", weights_only=False)
        net.load_state_dict(st["net"]); opt.load_state_dict(st["opt"]); start = st["epoch"]
        if st.get("final"):
            return net.eval()
    X = u8_to_t(train_x if not SMOKE else train_x[:256])
    bs = 512 if not SMOKE else 64
    t0 = time.time()
    for ep in range(start, epochs):
        net.train(); perm = torch.randperm(X.shape[0]); tot = 0.0; nb = 0
        for i in range(0, X.shape[0] - bs + 1, bs):
            xb = X[perm[i:i + bs]].to(DEV)
            v1, v2 = _augment(xb), _augment(xb)
            if kind == "adv":   # adversarial positive: push v2 away from v1 in feature space (PGD, Linf 8/255)
                net.eval()
                with torch.no_grad():
                    z1d = F.normalize(net(v1), dim=1)
                d = torch.empty_like(v2).uniform_(-8 / 255, 8 / 255)
                for _ in range(3):
                    d.requires_grad_(True)
                    loss_a = -(F.normalize(net((v2 + d).clamp(0, 1)), dim=1) * z1d).sum()
                    g, = torch.autograd.grad(loss_a, d)
                    d = (d.detach() + 2 / 255 * g.sign()).clamp(-8 / 255, 8 / 255)
                v2 = (v2 + d).clamp(0, 1).detach(); net.train()
            loss = nt_xent(net(v1), net(v2))
            opt.zero_grad(set_to_none=True); loss.backward(); opt.step()
            tot += float(loss); nb += 1
        for gparam in opt.param_groups:
            gparam["lr"] = 0.06 * 0.5 * (1 + math.cos(math.pi * (ep + 1) / epochs))
        final = (ep + 1 == epochs) or (time.time() - t0 > budget_s)
        torch.save({"net": net.state_dict(), "opt": opt.state_dict(), "epoch": ep + 1, "final": final}, ck)
        log(f"encoder {kind} epoch {ep+1}/{epochs} loss {tot/max(nb,1):.3f} ({time.time()-t0:.0f}s)")
        if final:
            break
    return net.eval()


class EncWrap(nn.Module):
    """[0,1] images -> embedding, frozen."""

    def __init__(self, f):
        super().__init__(); self.f = f

    @torch.no_grad()
    def forward(self, x):
        x = x.to(DEV).float()
        if x.shape[-1] > 64 and x.shape[0] > 256:     # v27: big ImageNet batches in chunks of 256
            return torch.cat([self.f(x[i:i + 256]).float() for i in range(0, x.shape[0], 256)])
        return self.f(x).float()


def load_clip_encoder():
    if SMOKE or not HAVE_OPENCLIP:
        log("ImageNet encoder baselines use torchvision ViT-B/16 features (fixed in v25 for consistency with all earlier runs)", level="INFO")
        base = load_imagenet_model("vit_b_16")
        return EncWrap(lambda x: base.parts(x)[1])
    import open_clip
    model, _, _ = open_clip.create_model_and_transforms("ViT-B-32", pretrained="openai")
    model = model.eval().to(DEV)
    for p in model.parameters():
        p.requires_grad_(False)
    mean = torch.tensor((0.48145466, 0.4578275, 0.40821073), device=DEV).view(1, 3, 1, 1)
    std = torch.tensor((0.26862954, 0.26130258, 0.27577711), device=DEV).view(1, 3, 1, 1)

    def f(x):
        x = F.interpolate(x, size=224, mode="bilinear", align_corners=False) if x.shape[-1] != 224 else x
        return model.encode_image((x - mean) / std)
    log("CLIP ViT-B/32 image encoder loaded for the ImageNet encoder baselines")
    return EncWrap(f)


def get_encoders(ds):
    if ds == "c10":
        cif = get_cifar()
        ep = 30 if not SMOKE else 1
        sd = train_cifar_encoder("sd", cif["train_x"], ep, budget_s=max(60, 0.25 * time_left("S0_prep")))
        adv = train_cifar_encoder("adv", cif["train_x"], ep if not SMOKE else 1, budget_s=max(60, 0.4 * time_left("S0_prep")))
        for p in list(sd.parameters()) + list(adv.parameters()):
            p.requires_grad_(False)
        return EncWrap(sd), EncWrap(adv), adv
    clip = load_clip_encoder()
    return clip, clip, None


# ==============================================================================================
# Cell 7. LOOKALIKE: benign query streams (NAT, REUP, VID, FINE, EXPL, OPT), calibration and test
# splits from disjoint source images. Streams interleave users and keep each user's order.
# ==============================================================================================
def _pil(u8):
    return Image.fromarray(u8)


def _arr(im):
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def edit_once(u8, rng):
    im = _pil(u8); S = im.size[0]
    for op in rng.choice(6, size=int(rng.integers(1, 4)), replace=False):
        if op == 0:
            buf = io.BytesIO(); im.save(buf, format="JPEG", quality=int(rng.integers(50, 96)))
            im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        elif op == 1:
            w = int(round(S * rng.uniform(0.85, 1.0))); x0 = int(rng.integers(0, S - w + 1)); y0 = int(rng.integers(0, S - w + 1))
            im = im.crop((x0, y0, x0 + w, y0 + w)).resize((S, S), Image.BICUBIC)
        elif op == 2:
            im = ImageEnhance.Contrast(ImageEnhance.Brightness(im).enhance(rng.uniform(0.9, 1.1))).enhance(rng.uniform(0.9, 1.1))
        elif op == 3:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        elif op == 4:
            im = im.rotate(rng.uniform(-8, 8), resample=Image.BILINEAR)
        else:
            im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.6) * S / 32))
    return _arr(im)


def video_burst(src, rng, S, n=16):
    """src: uint8 image larger than S (CIFAR: upsampled by 1.5). Window of 0.83 of the short side."""
    big = _pil(src); W, H = big.size; short = min(W, H)
    win = 0.83 * short
    p = np.array([rng.uniform(0, W - win), rng.uniform(0, H - win)])
    v = rng.uniform(-0.8, 0.8, size=2) * short / 48; z = rng.uniform(-0.25, 0.25) * short / 48
    out = []
    for t in range(n):
        w = float(np.clip(win + z * t, 0.62 * short, short))
        px = float(np.clip(p[0] + v[0] * t, 0, W - w)); py = float(np.clip(p[1] + v[1] * t, 0, H - w))
        fr = big.crop((px, py, px + w, py + w)).resize((S, S), Image.BICUBIC)
        fr = ImageEnhance.Brightness(fr).enhance(1.0 + 0.02 * math.sin(0.7 * t + rng.uniform(0, 6)))
        out.append(_arr(fr))
    return out


def expl_client(u8, rng, grid):
    S = u8.shape[0]; out = []
    ps, st = S // 4, S // 8
    for i in range(0, S - ps + 1, st):
        for j in range(0, S - ps + 1, st):
            a = u8.copy(); a[i:i + ps, j:j + ps] = 128; out.append(a)
    cell = S // grid; meanc = u8.reshape(-1, 3).mean(0).astype(np.uint8)
    for _ in range(200):
        keep = rng.random((grid, grid)) < 0.5; a = u8.copy()
        for i in range(grid):
            for j in range(grid):
                if not keep[i, j]:
                    a[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell] = meanc
        out.append(a)
    for _ in range(100):
        g = (rng.random((7, 7)) < 0.5).astype(np.float32)
        m = np.asarray(Image.fromarray((g * 255).astype(np.uint8)).resize((S + S // 7, S + S // 7), Image.BILINEAR), np.float32) / 255
        ox, oy = rng.integers(0, S // 7 + 1, size=2)
        m = m[oy:oy + S, ox:ox + S, None]
        out.append((u8.astype(np.float32) * m).astype(np.uint8))
    return out


def jpeg_u8(u8, q):
    buf = io.BytesIO(); _pil(u8).save(buf, format="JPEG", quality=int(q)); return _arr(Image.open(io.BytesIO(buf.getvalue())))


def opt_user(u8, label_fn):
    """Benign boundary search with the service in the loop: strongest JPEG, darkest brightness and
    strongest blur that keep the label (binary searches)."""
    out = [u8]; y0 = label_fn(u8)
    lo, hi = 1, 95
    while hi - lo > 1:
        mid = (lo + hi) // 2; q = jpeg_u8(u8, mid); out.append(q)
        if label_fn(q) == y0:
            hi = mid
        else:
            lo = mid
    for maker in (lambda f: _arr(ImageEnhance.Brightness(_pil(u8)).enhance(f)),
                  lambda f: _arr(_pil(u8).filter(ImageFilter.GaussianBlur(radius=(1 - f) * u8.shape[0] / 16)))):
        lo, hi = 0.05, 1.0
        for _ in range(7):
            mid = (lo + hi) / 2; q = maker(mid); out.append(q)
            if label_fn(q) == y0:
                hi = mid
            else:
                lo = mid
    return out


def interleave(groups, rng):
    """groups: list of (account_id, [items]) -> flat items and account ids, users interleaved in time."""
    cur = [0] * len(groups); live = list(range(len(groups))); items, accts = [], []
    while live:
        k = live[int(rng.integers(0, len(live)))]
        a, lst = groups[k]
        items.append(lst[cur[k]]); accts.append(a); cur[k] += 1
        if cur[k] >= len(lst):
            live.remove(k)
    return items, np.array(accts, dtype=np.int64)


BENIGN_SIZES = {
    "c10": dict(nat_cal=5000, reup_cal=600, vid_cal=200, nat_te=5000, reup_te=1000, vid_te=300, fine_te=300, expl_te=50, opt_te=100),
    "in": dict(nat_cal=3000, reup_cal=500, vid_cal=150, nat_te=2500, reup_te=600, vid_te=200, fine_te=250, expl_te=40, opt_te=80),
}
if SMOKE:
    BENIGN_SIZES = {k: dict(nat_cal=150, reup_cal=20, vid_cal=6, nat_te=150, reup_te=20, vid_te=6, fine_te=6, expl_te=1, opt_te=3)
                    for k in BENIGN_SIZES}


def benign_pools(ds):
    """Disjoint source pools. CIFAR: calibration from train, test and attack sources from test.
    ImageNet: calibration from train, test from val, attack sources from a reserved Imagenette val slice."""
    rng = np.random.default_rng(2027)
    if ds == "c10":
        cif = get_cifar()
        tr = rng.permutation(len(cif["train_y"])); te = rng.permutation(len(cif["test_y"]))
        nsrc = 1000 if not SMOKE else 60
        return dict(cal=("train", tr), te=("test", te[nsrc:]), src=("test", te[:nsrc]))
    meta = get_imnet_subset()["items"]
    tr = [i for i, it in enumerate(meta) if it["split"] == "train" and it["set"] == "nette"]
    va = [i for i, it in enumerate(meta) if it["split"] == "val" and it["set"] == "nette"]
    woof = [i for i, it in enumerate(meta) if it["split"] == "val" and it["set"] == "woof"]
    rng.shuffle(tr); rng.shuffle(va); rng.shuffle(woof)
    nsrc = 200 if not SMOKE else 30
    return dict(cal=("train", np.array(tr)), te=("val", np.array(va[nsrc:])), src=("val", np.array(va[:nsrc])), woof=("val", np.array(woof)))


def fetch_images(ds, which, idx, keep=False):
    if ds == "c10":
        cif = get_cifar(); X = cif["train_x" if which == "train" else "test_x"][idx]
        if keep:
            return [np.asarray(_pil(x).resize((48, 48), Image.BICUBIC)) for x in X]
        return X
    meta = get_imnet_subset()["items"]
    return load_im_batch([meta[i] for i in idx], keep=keep)


def build_benign(ds, label_fn, ref_margin_fn):
    """Returns {category: (list of uint8 images, account ids)}. Deterministic given the seed."""
    Z = BENIGN_SIZES[ds]; rng = np.random.default_rng(77); pools = benign_pools(ds)
    S = 32 if ds == "c10" else IM_RES
    grid = 4 if ds == "c10" else 8
    out = {}
    acct = [0]

    def new_acct():
        acct[0] += 1; return acct[0]

    for split in ["cal", "te"]:
        which, pool = pools[split]; off = 0

        def take(n):
            nonlocal off
            if n <= 0:
                return np.array([], dtype=int)
            r = np.array([int(pool[(off + j) % len(pool)]) for j in range(n)], dtype=int)
            off += n
            return r
        # NAT
        idx = take(Z[f"nat_{split}"]); X = fetch_images(ds, which, idx)
        groups, k = [], 0
        while k < len(X):
            m = min(len(X) - k, 1 + int(rng.geometric(0.25)))
            groups.append((new_acct(), [X[j] for j in range(k, k + m)])); k += m
        out[f"NAT_{split}"] = interleave(groups, rng)
        # REUP
        idx = take(Z[f"reup_{split}"]); X = fetch_images(ds, which, idx); groups = []
        for x in X:
            n = 1 + min(7, int(rng.geometric(0.35)))
            groups.append((new_acct(), [edit_once(x, rng) for _ in range(n)]))
        out[f"REUP_{split}"] = interleave(groups, rng)
        # VID
        idx = take(Z[f"vid_{split}"]); Xk = fetch_images(ds, which, idx, keep=True)
        out[f"VID_{split}"] = interleave([(new_acct(), video_burst(x, rng, S)) for x in Xk], rng)
        if split == "cal":
            continue
        # FINE: lowest-margin images of the reference model (CIFAR) or Imagewoof (ImageNet)
        if ds == "c10":
            cand = take(2500 if not SMOKE else 60); Xc = fetch_images(ds, which, cand)
            mar = ref_margin_fn(Xc); sel = np.argsort(mar)[:Z["fine_te"]]
            Xf = Xc[sel]; Xfk = [np.asarray(_pil(x).resize((48, 48), Image.BICUBIC)) for x in Xf]
        else:
            wi = pools["woof"][1][:Z["fine_te"]]; Xf = fetch_images(ds, "val", wi); Xfk = fetch_images(ds, "val", wi, keep=True)
        groups = []
        for x, xk in zip(Xf, Xfk):
            groups.append((new_acct(), [edit_once(x, rng) for _ in range(5)] + video_burst(xk, rng, S)))
        out["FINE_te"] = interleave(groups, rng)
        # EXPL
        idx = take(Z["expl_te"]); X = fetch_images(ds, which, idx)
        out["EXPL_te"] = interleave([(new_acct(), expl_client(x, rng, grid)) for x in X], rng)
        # OPT
        idx = take(Z["opt_te"]); X = fetch_images(ds, which, idx)
        out["OPT_te"] = interleave([(new_acct(), opt_user(x, label_fn)) for x in X], rng)
    return out


@torch.no_grad()
def gwad_feats(X, accts, prev=None):
    """Cosine of each query's update x_t - x_{t-1} with the previous GWAD_WIN updates of the same
    account. Updates are compared at 32x32 (CIFAR) or 64x64 (ImageNet)."""
    prev = {} if prev is None else prev
    S = 32 if X.shape[-1] <= 32 else 64
    Xs = F.adaptive_avg_pool2d(X.to(DEV).float(), S).flatten(1)
    out = torch.full((X.shape[0], GWAD_WIN), float("nan"))
    for i in range(X.shape[0]):
        a = int(accts[i]); st = prev.get(a)
        if st is None:
            prev[a] = {"last": Xs[i], "ups": []}; continue
        u = Xs[i] - st["last"]; st["last"] = Xs[i]
        if st["ups"]:
            U = torch.stack(st["ups"][-GWAD_WIN:])
            c = F.cosine_similarity(U, u[None], dim=1).float().cpu()
            out[i, :c.shape[0]] = c.flip(0)
        st["ups"].append(u)
        if len(st["ups"]) > GWAD_WIN:
            st["ups"].pop(0)
    return out.half(), prev


# ==============================================================================================
# Cell 8. Hard-label attacks and adaptive evasions. Every attack talks to the service only through
# Oracle.ask(x) -> (adversarial bool, accepted bool or None). The oracle logs signatures (passive
# runs) or consults an online defense (active runs), and tracks the closest submitted query that
# was answered adversarial, which is what a real attacker keeps.
# ==============================================================================================
class Budget(Exception):
    pass


class Oracle:
    def __init__(self, victim, y0, budget, x0, sigmaker=None, defense=None, transform=None, sybil=False,
                 cover=None, acct=1):
        self.victim, self.y0, self.budget, self.x0 = victim, int(y0), int(budget), x0.to(DEV)
        self.sigmaker, self.defense, self.transform, self.sybil, self.cover = sigmaker, defense, transform, sybil, cover
        self.acct, self.next_acct = acct, 10**9
        self.n, self.rejected, self.best_adv, self.best_x = 0, 0, float("inf"), None
        self.sigs, self.gw_prev = [], {}
        self.linf = False
        self.dist_mask = None        # border replacement: only the attacked center counts

    def _accts(self, B):
        if self.sybil:
            a = np.arange(self.next_acct, self.next_acct + B); self.next_acct += B; return a
        return np.full(B, self.acct, dtype=np.int64)

    @torch.no_grad()
    def ask(self, x):
        x = x.to(DEV)
        if x.dim() == 3:
            x = x[None]
        B = x.shape[0]
        if self.n + B > self.budget:
            B = self.budget - self.n
            if B <= 0:
                raise Budget()
            x = x[:B]
        xs = x if self.transform is None else self.transform(x)
        xs = xs.clamp(0, 1)
        out = _parts_big(self.victim, xs)     # v27: chunked for big ImageNet batches
        lab = out[0].argmax(1)
        adv = lab != self.y0
        accts = self._accts(B)
        if self.sigmaker is not None:
            sig = self.sigmaker(xs, out)
            gw, self.gw_prev = gwad_feats(xs, accts, self.gw_prev)
            sig["gw"] = gw; sig["acct"] = torch.from_numpy(accts)
            self.sigs.append(sig)
        ok = None
        if self.defense is not None:
            ok = self.defense.observe(xs, out, accts)
            self.rejected += int((~ok).sum())
        if self.cover is not None and self.defense is not None:
            self.cover.after(B, self.defense, self.victim, self.acct)
        good = adv if ok is None else (adv & ok.to(adv.device))
        if bool(good.any()):
            d = (xs[good] - self.x0[None])
            if self.dist_mask is not None:
                d = d * self.dist_mask
            d = d.flatten(1)
            d = d.abs().max(1).values if self.linf else d.norm(dim=1)
            j = int(d.argmin())
            if float(d[j]) < self.best_adv:
                self.best_adv = float(d[j]); self.best_x = xs[good][j].detach().clone()
        self.n += B
        return adv.cpu(), (None if ok is None else ok.cpu())


def _unit(v):
    n = v.flatten(1).norm(dim=1).clamp_min(1e-12)
    return v / n.view(-1, *([1] * (v.dim() - 1)))


def _adv1(o, x):
    a, ok = o.ask(x[None])
    return bool(a[0])


_DCTK = {}


def _dct_mat(n, k, dev):
    key = (n, k, str(dev))
    if key not in _DCTK:
        i = torch.arange(n, dtype=torch.float64)
        M = torch.cos(math.pi * (2 * i[None, :] + 1) * i[:, None] / (2 * n)); M[0] /= math.sqrt(2)
        _DCTK[key] = (M * math.sqrt(2 / n))[:k].float().to(dev)
    return _DCTK[key]


def lowfreq_noise(n, shp, frac, gen):
    """n random directions in the low-frequency DCT subspace (k = frac * side per axis)."""
    C, H, W = shp; k = max(2, int(round(frac * H)))
    Z = torch.randn((n, C, k, k), generator=gen).to(DEV)
    Dh, Dw = _dct_mat(H, k, DEV), _dct_mat(W, k, DEV)
    return torch.einsum("ah,ncab,bw->nchw", Dh, Z, Dw)


def _randn(shape, gen):
    return torch.randn(shape, generator=gen).to(DEV)


def _rand(shape, gen):
    return torch.rand(shape, generator=gen).to(DEV)


def _init_adv(o, x0, gen, tries=200):
    for _ in range(tries):
        r = _rand(x0.shape, gen)
        if _adv1(o, r):
            return r
    return None


def _blend_search(o, x0, xa, tol):
    lo, hi = 0.0, 1.0
    while hi - lo > tol:
        mid = (lo + hi) / 2
        if _adv1(o, (1 - mid) * x0 + mid * xa):
            hi = mid
        else:
            lo = mid
    return (1 - hi) * x0 + hi * xa


# ---------------------------------------------------------------- HSJA (L2), optional subspace
def hsja(o, x0, gen, trace, sub_frac=None, gamma=1.0, init_evals=100, max_evals=1000):
    x0 = x0.to(DEV); d = x0.numel(); theta = gamma / (d ** 1.5); shp = tuple(x0.shape)
    floor = lambda: float(getattr(o, "probe_floor", 0.0))     # smart OARS spreads probes at its noise radius
    tol = lambda: max(theta, 1e-4) if floor() > 0 else max(theta, 1e-6)
    xi = _init_adv(o, x0, gen)
    if xi is None:
        return
    xb = _blend_search(o, x0, xi, tol())
    dist = float((xb - x0).norm()); trace.append((o.n, dist)); t = 0
    while True:
        t += 1
        if not (dist == dist) or dist < 1e-7:
            xi = _init_adv(o, x0, gen, 50)
            if xi is None:
                return
            xb = _blend_search(o, x0, xi, tol()); dist = float((xb - x0).norm())
            if dist < 1e-7:
                return
        delta = max(math.sqrt(d) * theta * dist, floor())
        nev = int(min(init_evals * math.sqrt(t), max_evals))
        u = lowfreq_noise(nev, shp, sub_frac, gen) if sub_frac else _randn((nev,) + shp, gen)
        u = _unit(u)
        probes = (xb[None] + delta * u).clamp(0, 1); u = (probes - xb[None]) / delta
        a, ok = o.ask(probes); s = a.float().to(DEV) * 2 - 1; u = u[:s.shape[0]]
        if ok is not None:
            s = s * ok.float().to(DEV)
        gr = (s.mean() * u.mean(0)) if abs(float(s.mean())) == 1.0 else ((s - s.mean()).view(-1, 1, 1, 1) * u).mean(0)
        gr = gr / gr.norm().clamp_min(1e-12)
        eps = dist / math.sqrt(t); found = False
        while eps > 1e-7:
            xn = (xb + eps * gr).clamp(0, 1)
            if _adv1(o, xn):
                found = True; break
            eps /= 2.0
        if found:
            xb = _blend_search(o, x0, xn, tol())
        dist = float((xb - x0).norm()); trace.append((o.n, dist))


# ---------------------------------------------------------------- Sign-OPT (L2)
def sign_opt(o, x0, gen, trace, K=200, alpha=0.2, beta=0.001, n_init=100):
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
        if _adv1(o, (x0 + th).clamp(0, 1)):
            nr = float(th.norm()); th = th / nr; lb = g_fine(th, nr)
            if lb is not None and lb < bg:
                best, bg = th, lb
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


# ---------------------------------------------------------------- Boundary Attack (L2)
def boundary_attack(o, x0, gen, trace, sph=0.05, src=0.05):
    x0 = x0.to(DEV); xi = _init_adv(o, x0, gen)
    if xi is None:
        return
    x = _blend_search(o, x0, xi, 0.01); hist = []; trace.append((o.n, float((x - x0).norm()))); step = 0
    while True:
        step += 1
        diff = x0 - x; dist = diff.norm(); dh = diff / dist
        eta = _randn(x0.shape, gen); eta = eta - (eta * dh).sum() * dh; eta = eta / eta.norm() * sph * dist
        c = x + eta; c = x0 + (c - x0) * (dist / (c - x0).norm()); c = (c + src * (x0 - c)).clamp(0, 1)
        ok = _adv1(o, c); hist.append(ok)
        if ok:
            x = c
        if len(hist) >= 10:
            r = sum(hist[-10:]) / 10.0
            if r > 0.5:
                sph *= 1.3; src *= 1.3
            elif r < 0.2:
                sph /= 1.3; src /= 1.3
            hist = []
        if step % 10 == 0:
            trace.append((o.n, float((x - x0).norm())))


# ---------------------------------------------------------------- GeoDA (L2)
def geoda(o, x0, gen, trace, n0=60, grow=1.2, frac=0.25):
    x0 = x0.to(DEV); shp = tuple(x0.shape); xi = _init_adv(o, x0, gen)
    if xi is None:
        return
    xb = _blend_search(o, x0, xi, 1e-3); bd = float((xb - x0).norm()); trace.append((o.n, bd))
    normal = torch.zeros_like(x0); n = float(n0)
    while True:
        delta = 0.02 * max(float((xb - x0).norm()), 1e-3)
        U = _unit(lowfreq_noise(int(n), shp, frac, gen))
        a, ok = o.ask((xb[None] + delta * U).clamp(0, 1))
        s = torch.where(a.to(DEV), 1.0, -1.0)
        if ok is not None:
            s = s * ok.float().to(DEV)
        normal = normal + (s.view(-1, 1, 1, 1) * U[:s.shape[0]]).sum(0)
        nd = normal / normal.norm().clamp_min(1e-12)
        r, found = bd, None
        for _ in range(12):
            c = (x0 + r * nd).clamp(0, 1)
            if _adv1(o, c):
                found = c; break
            r *= 1.5
        if found is not None:
            xb = _blend_search(o, x0, found, 1e-3); bd = min(bd, float((xb - x0).norm()))
        n *= grow; trace.append((o.n, bd))


# ---------------------------------------------------------------- SurFree (L2)
def surfree(o, x0, gen, trace, frac=0.5, n_theta=4):
    x0 = x0.to(DEV); shp = tuple(x0.shape); xi = _init_adv(o, x0, gen)
    if xi is None:
        return
    xa = _blend_search(o, x0, xi, 1e-3); eps = float((xa - x0).norm()); trace.append((o.n, eps)); used = []
    while True:
        u = (xa - x0).flatten(); u = u / u.norm()
        v = lowfreq_noise(1, shp, frac, gen).flatten(); v = v - (v @ u) * u
        for w in used[-10:]:
            v = v - (v @ w) * w
        v = v / v.norm().clamp_min(1e-12); used.append(v)

        def z(th):
            return (x0.flatten() + eps * math.cos(th) * (math.cos(th) * u + math.sin(th) * v)).view(shp).clamp(0, 1)
        ths = []
        for i in range(n_theta, 0, -1):
            t = (math.pi / 2) * i / (n_theta + 1); ths += [t, -t]
        hit = None
        for t in sorted(ths, key=lambda q: -abs(q)):
            if _adv1(o, z(t)):
                hit = t; break
        if hit is not None:
            lo, hi, sg = abs(hit), min(abs(hit) + (math.pi / 2) / (n_theta + 1), math.pi / 2 - 1e-3), (1 if hit > 0 else -1)
            for _ in range(6):
                mid = (lo + hi) / 2
                if _adv1(o, z(sg * mid)):
                    lo = mid
                else:
                    hi = mid
            xa = z(sg * lo); eps = float((xa - x0).norm())
        trace.append((o.n, eps))


# ---------------------------------------------------------------- RayS (Linf)
def rays(o, x0, gen, trace):
    o.linf = True
    x0 = x0.to(DEV); shp = tuple(x0.shape); n = x0.numel(); d = torch.ones(n, device=DEV)

    def adv_r(dv, r):
        return _adv1(o, (x0 + r * dv.view(shp)).clamp(0, 1))

    def search(dv, rhi):
        if not adv_r(dv, rhi):
            return None
        lo, hi = 0.0, rhi
        while hi - lo > 1e-3:
            mid = (lo + hi) / 2
            if adv_r(dv, mid):
                hi = mid
            else:
                lo = mid
        return hi
    rb = search(d, 1.0)
    if rb is None:
        d = torch.where(_rand((n,), gen) < 0.5, -1.0, 1.0); rb = search(d, 1.0) or 1.0
    trace.append((o.n, rb)); s, blk = 0, 0
    while True:
        nb = 2 ** s; bl = max(1, n // nb); a, b = blk * bl, min(n, (blk + 1) * bl)
        c = d.clone(); c[a:b] *= -1
        if adv_r(c, rb):
            nr = search(c, rb)
            if nr is not None and nr < rb:
                d, rb = c, nr
        blk += 1
        if blk >= nb:
            blk, s = 0, min(s + 1, int(math.log2(n)))
        trace.append((o.n, rb))


ATTACKS = {"HSJA": hsja, "SignOPT": sign_opt, "Boundary": boundary_attack, "GeoDA": geoda, "SurFree": surfree,
           "RayS": rays, "SubHSJA": lambda o, x0, gen, trace: hsja(o, x0, gen, trace, sub_frac=0.25)}
ATTACK_NORM = {k: ("linf" if k == "RayS" else "l2") for k in ATTACKS}


def run_attack(name, oracle, x0, seed):
    gen = torch.Generator().manual_seed(int(seed)); trace = []
    if ATTACK_NORM[name] == "linf":
        oracle.linf = True
    try:
        ATTACKS[name](oracle, x0, gen, trace)
    except Budget:
        pass
    return trace


# ---------------------------------------------------------------- adaptive evasions
class AdaptiveOracle:
    """OARS-style: phase 1 finds the smallest noise norm that is not flagged on noisy copies of the
    source, phase 2 adds it to every query, resamples rejected queries with 1.5x more noise (capped)
    and decays back after accepted batches."""

    def __init__(self, base, x0, gen, cap, tries=4, smart=False):
        self.base, self.g, self.cap, self.tries, self.smart = base, gen, cap, tries, smart
        self.sigma0 = self._phase1(x0.to(DEV)); self.sigma = self.sigma0
        self.sig_sum, self.sig_n, self.sig_max = 0.0, 0, self.sigma0

    def __getattr__(self, k):
        return getattr(self.__dict__["base"], k)

    def _phase1(self, x0):
        try:
            self.base.ask(x0[None])
            s = 0.005 * self.cap
            while s < self.cap:
                xq = (x0[None] + s * _unit(_randn((1,) + tuple(x0.shape), self.g))).clamp(0, 1)
                a, ok = self.base.ask(xq)
                if ok is None or bool(ok[0]):
                    return s * 1.2
                s *= 1.6
        except Budget:
            pass
        return self.cap

    @property
    def probe_floor(self):
        """Smart OARS: an HSJA-type attack spreads its probes at least this far (see hsja)."""
        return self.sigma if self.smart else 0.0

    def ask(self, x):
        x = x.to(DEV)
        if x.dim() == 3:
            x = x[None]
        B = x.shape[0]; out = torch.zeros(B, dtype=torch.bool); pend = torch.arange(B); sig = self.sigma
        first = True
        for _ in range(self.tries):
            if len(pend) == 0:
                break
            if self.smart and first and B > 1:
                xq = x[pend]          # probes are already spread at radius sigma by the attack
            else:
                xq = (x[pend] + sig * _unit(_randn(tuple(x[pend].shape), self.g))).clamp(0, 1)
            first = False
            a, ok = self.base.ask(xq)
            self.sig_sum += sig * a.shape[0]; self.sig_n += a.shape[0]; self.sig_max = max(self.sig_max, sig)
            pend = pend[:a.shape[0]]
            if ok is None:
                out[pend] = a; pend = pend[:0]; break
            out[pend[ok]] = a[ok]; rej = ~ok; pend = pend[rej]
            if rej.any():
                sig = min(sig * 1.5, self.cap)
        if len(pend):
            out[pend] = torch.rand(len(pend), generator=self.g) < 0.5
            self.sigma = min(sig, self.cap)
        else:
            self.sigma = max(self.sigma0, 0.9 * sig)
        return out, None


class CoverTraffic:
    """After each attack batch, the same account sends as many benign queries."""

    def __init__(self, pool_u8, seed):
        self.pool = pool_u8; self.rng = np.random.default_rng(seed)

    def after(self, B, defense, victim, acct):
        idx = self.rng.integers(0, len(self.pool), size=B)
        X = u8_to_t(self.pool[idx]).to(DEV)
        with torch.no_grad():
            out = _parts_big(victim, X)
        defense.observe(X, out, np.full(B, acct, dtype=np.int64))


def feature_blind(feat_fn, eps, steps=3, margin_model=None, keep=1.0, seed=0):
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
        eta0 = _unit(_randn(tuple(x.shape), g)) * eps * 0.5      # one draw for the whole batch, as before
        # v27: ImageNet in chunks of 32. Gradients through DenseNet or ViT on 1,000 images at once overflowed
        # the GPU (out of memory, or silent spill into system memory and 30x slower runs). CIFAR-10 keeps one chunk.
        cs = x.shape[0] if x.shape[-1] <= 64 else 32
        return torch.cat([_one(x[i:i + cs], eta0[i:i + cs].clone()) for i in range(0, x.shape[0], cs)])
    return T


class Siren(nn.Module):
    def __init__(self, hid=256, layers=3, w0=30.0):
        super().__init__()
        self.w0 = w0
        dims = [2] + [hid] * layers
        self.ls = nn.ModuleList([nn.Linear(a, b) for a, b in zip(dims[:-1], dims[1:])])
        self.out = nn.Linear(hid, 3)
        with torch.no_grad():
            self.ls[0].weight.uniform_(-1 / 2, 1 / 2)
            for l in self.ls[1:]:
                l.weight.uniform_(-math.sqrt(6 / hid) / w0, math.sqrt(6 / hid) / w0)

    def forward(self, c):
        h = c
        for l in self.ls:
            h = torch.sin(self.w0 * l(h))
        return self.out(h)


def fit_siren(x0, steps=None):
    """Implicit representation of the source image (continuous in pixel coordinates)."""
    C, H, W = x0.shape
    steps = steps or (1500 if not SMOKE else 30)
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    coords = torch.stack([xs, ys], -1).view(-1, 2).to(DEV); tgt = x0.to(DEV).permute(1, 2, 0).reshape(-1, 3)
    net = Siren().to(DEV); opt = torch.optim.Adam(net.parameters(), lr=1e-4)
    for _ in range(steps):
        loss = ((net(coords) - tgt) ** 2).mean(); opt.zero_grad(); loss.backward(); opt.step()
    net.eval()
    return net, float(loss)


def continuous_rerender(x0, seed, max_shift=0.05, scale=0.002):
    """Re-sample the content on a freshly jittered sub-pixel grid. The query becomes
    x + R(jittered grid) - R(original grid), where R is the implicit representation of the source,
    so the reconstruction error of R does not enter the query, only the change of the grid does."""
    net, mse = fit_siren(x0)
    C, H, W = x0.shape; g = torch.Generator().manual_seed(seed)
    ys, xs = torch.meshgrid(torch.linspace(-1, 1, H), torch.linspace(-1, 1, W), indexing="ij")
    base = torch.stack([xs, ys], -1).view(-1, 2).to(DEV)
    with torch.no_grad():
        r0 = net(base).view(H, W, 3).permute(2, 0, 1)

    @torch.no_grad()
    def T(x):
        outs = []
        for i in range(x.shape[0]):
            sh = (torch.rand(2, generator=g) * 2 - 1).to(DEV) * max_shift * 2.0 / torch.tensor([W, H], device=DEV)
            sc = 1.0 + float(torch.rand(1, generator=g) * 2 - 1) * scale
            r = net(base * sc + sh).view(H, W, 3).permute(2, 0, 1)
            outs.append((x[i] + (r - r0)).clamp(0, 1))
        return torch.stack(outs)
    return T, mse


def border_replace(pool_u8, seed, frac=0.125):
    rng = np.random.default_rng(seed)

    def T(x):
        B, C, H, W = x.shape; b = max(1, int(round(frac * H)))
        host = u8_to_t(pool_u8[rng.integers(0, len(pool_u8), size=B)]).to(DEV)
        if host.shape[-1] != W:
            host = F.interpolate(host, size=(H, W), mode="bilinear", align_corners=False)
        m = torch.ones(1, 1, H, W, device=DEV); m[..., b:H - b, b:W - b] = 0
        return x * (1 - m) + host * m
    return T


# ==============================================================================================
# Cell 9. Stages S0 to S2. S0 downloads data and models and trains the baseline encoders.
# S1 builds LOOKALIKE and its signatures per victim. S2 runs the seven standard attacks and logs
# signatures of every query. All stages resume where they stopped.
# ==============================================================================================
def stable_seed(key):
    return int(hashlib.md5(key.encode()).hexdigest()[:8], 16)


ATTACK_LIST = ["HSJA", "SignOPT", "Boundary", "GeoDA", "SurFree", "RayS", "SubHSJA"]
_CACHE = {}


def victim_of(ds, name):
    k = ("victim", ds, name)
    if k not in _CACHE:
        _CACHE[k] = load_victim(ds, name)
    return _CACHE[k]


def encoders_of(ds):
    k = ("enc", ds)
    if k not in _CACHE:
        _CACHE[k] = get_encoders(ds)
    return _CACHE[k]


def calib_images(ds, n=None):
    pools = benign_pools(ds); which, pool = pools["cal"]
    n = n or BENIGN_SIZES[ds]["nat_cal"]
    return fetch_images(ds, which, pool[:n])


def spaces_of(ds, vname):
    """Keyed sketch spaces of a victim. Means come from the benign calibration images."""
    k = ("spaces", ds, vname)
    if k in _CACHE:
        return _CACHE[k]
    f = OUT / "models" / f"spaces_{ds}_{vname}.pt"
    if f.exists():
        mus = torch.load(f, map_location="cpu", weights_only=False)
    else:
        X = u8_to_t(calib_images(ds, 2000 if not SMOKE else 100)); v = victim_of(ds, vname)
        L, H, E = run_parts(v, X)
        _, enc_adv, _ = encoders_of(ds)
        with torch.no_grad():
            pub = torch.cat([enc_adv(X[i:i + 256].to(DEV)).cpu() for i in range(0, X.shape[0], 256)])
        mus = dict(phi=H.mean(0), logit=L.mean(0), early=E.mean(0), pix=pixel_feats(X.to(DEV)).cpu().mean(0), pub=pub.mean(0))
        torch.save(mus, f)
    seeds = dict(phi=KEY_SEED, logit=KEY_SEED + 1, early=KEY_SEED + 2, pix=KEY_SEED + 3, pub=KEY_SEED + 4)
    sp = {kk: SketchSpace(mus[kk], seeds[kk]) for kk in seeds}
    _CACHE[k] = sp
    return sp


def sigmaker_of(ds, vname):
    enc_sd, enc_adv, _ = encoders_of(ds)
    return SigMaker(ds, victim_of(ds, vname), spaces_of(ds, vname), enc_sd, enc_adv)


def save_sigs(path, sig, **extra):
    arrs = sigs_to_np(sig)
    if "f_sd" in arrs and "f_adv" in arrs and arrs["f_sd"].shape == arrs["f_adv"].shape and \
            np.array_equal(arrs["f_sd"][:4], arrs["f_adv"][:4]):
        arrs.pop("f_sd"); arrs["f_sd_is_adv"] = np.array(1)
    for k, v in extra.items():
        arrs[k] = np.asarray(v)
    atomic_save_np(path, **arrs)


def load_sigs(path):
    d = np.load(path, allow_pickle=False)
    out = {k: d[k] for k in d.files}
    if "f_sd_is_adv" in out:
        out["f_sd"] = out["f_adv"]
    return out


# ---------------------------------------------------------------- reuse of v1 results
def import_v1():
    """Bring finished S0 to S2 outputs of the v1 notebook into this run folder, once.
    Signature files (benign/*.npz, traces/*.npz) are written atomically and never edited, so they are
    hard-linked. Ledgers, models and caches are copied, so nothing this run writes can touch v1.
    No DONE marker is imported. S0 to S2 still run and only do what v1 had not finished."""
    mark = OUT / "IMPORTED_v1.json"
    if mark.exists() or not IMPORT_FROM:
        return
    src = Path(IMPORT_FROM)
    if not (src / "run_meta.json").exists() or src.resolve() == OUT.resolve():
        log(f"no v1 run folder at {src}, starting from scratch")
        atomic_save_json(dict(src=str(src), found=False), mark); return
    n = Counter()
    for sub, how in [("models", "copy"), ("cache", "copy"), ("benign", "link"), ("traces", "link")]:
        for f in sorted((src / sub).glob("*")):
            if not f.is_file() or ".tmp" in f.name:
                continue
            dst = OUT / sub / f.name
            if dst.exists():
                continue
            if how == "link" and f.suffix == ".npz":
                try:
                    os.link(f, dst); n[sub + " linked"] += 1; continue
                except OSError:
                    pass
            tmp = dst.with_name(dst.name + ".imp.tmp"); shutil.copy2(f, tmp); os.replace(tmp, dst); n[sub + " copied"] += 1
    atomic_save_json(dict(src=str(src), found=True, counts=dict(n), t=time.time()), mark)
    log(f"imported v1 results from {src}: {dict(n)}")


# ---------------------------------------------------------------- S0
def stage_S0():
    if stage_done("S0_prep"):
        return
    status("S0_prep")
    get_cifar(); get_imnet_subset()
    for ds in PLAN:
        for v in PLAN[ds]["victims"] + sorted(set(PLAN[ds]["surrogate"].values())):
            net = victim_of(ds, v)
            log(f"model ready {ds}/{v}  params {sum(p.numel() for p in net.parameters())/1e6:.1f}M")
        encoders_of(ds)
    # accuracy sanity check on held-out data
    for ds in PLAN:
        pools = benign_pools(ds); which, pool = pools["te"]
        X = u8_to_t(fetch_images(ds, which, pool[:1000 if not SMOKE else 50]))
        if ds == "c10":
            y = get_cifar()["test_y"][pool[:X.shape[0]]]
        else:
            meta = get_imnet_subset()["items"]; y = np.array([meta[i]["y"] for i in pool[:X.shape[0]]])
        for v in PLAN[ds]["victims"]:
            L, _, _ = run_parts(victim_of(ds, v), X)
            log(f"accuracy {ds}/{v}: {(L.argmax(1).numpy() == y).mean():.4f} on {X.shape[0]} held-out images")
    mark_done("S0_prep")


# ---------------------------------------------------------------- S1
def stage_S1():
    if stage_done("S1_benign"):
        return
    status("S1_benign")
    for ds in PLAN:
        main = PLAN[ds]["main"]; ref = victim_of(ds, main)

        def ref_margin(Xu8):
            L, _, _ = run_parts(ref, u8_to_t(Xu8)); return margins_t(L).numpy()
        streams = None
        for vname in PLAN[ds]["victims"]:
            need = [c for c in ["NAT_cal", "REUP_cal", "VID_cal", "NAT_te", "REUP_te", "VID_te", "FINE_te", "EXPL_te", "OPT_te"]
                    if not (OUT / "benign" / f"{ds}_{vname}_{c}.npz").exists()]
            if not need:
                continue
            v = victim_of(ds, vname); sm = sigmaker_of(ds, vname)

            def label_fn(u8):
                with torch.no_grad():
                    return int(v(u8_to_t(u8[None]).to(DEV)).argmax(1)[0])
            if streams is None:
                t0 = time.time(); streams = build_benign(ds, label_fn, ref_margin)
                log(f"LOOKALIKE {ds} built in {time.time()-t0:.0f}s: " + ", ".join(f"{k}={len(v_[0])}" for k, v_ in streams.items()))
            for c in need:
                items, accts = streams[c] if c != "OPT_te" else (None, None)
                if c == "OPT_te":   # OPT has the victim in the loop, so it is rebuilt per victim
                    Z = BENIGN_SIZES[ds]; rng = np.random.default_rng(91); pools = benign_pools(ds)
                    which, pool = pools["te"]; idx = pool[-Z["opt_te"]:]
                    X = fetch_images(ds, which, idx)
                    items, accts = interleave([(5_000_000 + j, opt_user(x, label_fn)) for j, x in enumerate(X)], rng)
                if items is None or len(items) == 0:
                    log(f"WARN  | benign {ds}/{vname}/{c}: 0 items, skipped"); continue
                sigs, prev = [], {}
                bs = 512 if ds == "c10" else 128
                for i in range(0, len(items), bs):
                    Xb = u8_to_t(np.stack(items[i:i + bs])).to(DEV)
                    sg = sm(Xb); gw, prev = gwad_feats(Xb, accts[i:i + bs], prev)
                    sg["gw"] = gw; sg["acct"] = torch.from_numpy(accts[i:i + bs]); sigs.append(sg)
                sig = cat_sigs(sigs)
                save_sigs(OUT / "benign" / f"{ds}_{vname}_{c}.npz", sig)
                fl = float((np.diff(sig["lab"].numpy().astype(int)) != 0).mean()) if len(items) > 1 else 0.0
                log(f"benign {ds}/{vname}/{c}: {len(items)} queries, {len(set(accts.tolist()))} users, "
                    f"median margin {float(sig['mar'].float().median()):.2f}, label changes between consecutive queries {fl:.3f}")
                status("S1_benign", ds=ds, victim=vname, cat=c)
    mark_done("S1_benign")


def attack_sources(ds, vname, n):
    """Correctly classified sources from the reserved pool."""
    f = OUT / "cache" / f"sources_{ds}_{vname}.json"
    if f.exists():
        return json.load(open(f))
    pools = benign_pools(ds); which, pool = pools["src"]
    X = fetch_images(ds, which, pool)
    if ds == "c10":
        y = get_cifar()["test_y"][pool]
    else:
        meta = get_imnet_subset()["items"]; y = np.array([meta[i]["y"] for i in pool])
    L, _, _ = run_parts(victim_of(ds, vname), u8_to_t(X))
    ok = (L.argmax(1).numpy() == y) if not SMOKE else np.ones(len(y), bool)
    sel = [int(i) for i in np.nonzero(ok)[0][:max(n, 60)]]
    res = dict(pos=sel, idx=[int(pool[i]) for i in sel], y=[int(L.argmax(1)[i]) for i in sel], which=which)
    atomic_save_json(res, f)
    return res


def source_tensor(ds, src, j):
    X = fetch_images(ds, src["which"], np.array([src["idx"][j]]))
    return u8_to_t(X)[0], int(src["y"][j])


# ---------------------------------------------------------------- S2
def stage_S2():
    if stage_done("S2_traces"):
        return
    status("S2_traces")
    # Main victims first, round-robin over the two datasets by source, so that both headline tables
    # fill evenly if time runs short. Generality victims are interleaved after the fourth main
    # source and get N_GEN sources each (enough for their row in the generality table).
    N_GEN = {"c10": 12 if not SMOKE else 1, "in": 10 if not SMOKE else 1}
    order = []
    nmax = max(PLAN[ds]["nsrc"] for ds in PLAN)
    for j in range(nmax + max(N_GEN.values()) + 4):
        for ds in PLAN:
            if j < PLAN[ds]["nsrc"]:
                order += [(ds, PLAN[ds]["main"], a, j, 0) for a in ATTACK_LIST]
            jg = j - 4 if not SMOKE else j
            if 0 <= jg < N_GEN[ds]:
                for vi, vname in enumerate([v for v in PLAN[ds]["victims"] if v != PLAN[ds]["main"]]):
                    order += [(ds, vname, a, jg, vi + 1) for a in ATTACK_LIST]
    # the GWAD baseline needs HSJA traces on a held-out victim; they are in the order above
    led = Ledger(OUT / "traces" / "ledger.jsonl"); t_runs = {}
    for k, (ds, vname, a, j, vi) in enumerate(order):
        key = f"{ds}|{vname}|{a}|{j}"
        if led.has(key):
            continue
        if time_left("S2_traces") < 0:
            log("S2 budget exhausted, continuing with what is done", level="WARN"); break
        est = np.median(t_runs.get((ds, vname), [30.0]))
        if vi > 0 and time_left("S2_traces") < est * 7 * 2:
            continue      # leave room for the rest; generality victims are optional
        src = attack_sources(ds, vname, PLAN[ds]["nsrc"]); x0, y0 = source_tensor(ds, src, j)
        o = Oracle(victim_of(ds, vname), y0, PLAN[ds]["budget"], x0, sigmaker=sigmaker_of(ds, vname))
        t0 = time.time(); trace = run_attack(a, o, x0, seed=stable_seed(key))
        sig = cat_sigs(o.sigs); dt = time.time() - t0
        tr = np.array(trace, dtype=np.float64).reshape(-1, 2)
        save_sigs(OUT / "traces" / f"{ds}_{vname}_{a}_{j:03d}.npz", sig, trace=tr, best_adv=o.best_adv, y0=y0)
        led.add(key, ds=ds, victim=vname, attack=a, src=j, n=o.n, best_adv=o.best_adv,
                final=(float(tr[-1, 1]) if len(tr) else float("nan")), secs=dt)
        t_runs.setdefault((ds, vname), []).append(dt)
        if len(led.done) % 20 == 0:
            log(f"S2 {len(led.done)}/{len(order)} runs; last {key}: queries {o.n}, best adversarial distance "
                f"{o.best_adv:.4f}, {dt:.1f}s; time left in stage {time_left('S2_traces')/3600:.2f} h")
            status("S2_traces", done=len(led.done), total=len(order))
    mark_done("S2_traces", runs=len(led.done))


# ==============================================================================================
# Cell 10. Offline detector statistics over logged signatures, calibration on benign traffic,
# and the passive evaluation (S3). Every detector only sees queries that came before.
# ==============================================================================================
from collections import defaultdict, Counter
NEG = -1e9
K_TOP = 32
HIST_N = 2000 if not SMOKE else 100     # benign history in the store before an attack starts


def _t(a, dt=torch.float32):
    return torch.as_tensor(np.asarray(a)).to(DEV, dtype=dt)


def sim_topk_earlier(V, start, k=K_TOP, labels=None, allow_j=None, block=1024):
    """k largest cosines to earlier rows (rows i >= start). labels -> witnesses only.
    allow_j: boolean mask of rows that are kept in memory (margin-selective memory)."""
    V = F.normalize(_t(V), dim=1); N = V.shape[0]
    L = _t(labels, torch.int64) if labels is not None else None
    A = _t(allow_j, torch.bool) if allow_j is not None else None
    out = torch.full((N - start, k), NEG, device=DEV)
    for a in range(start, N, block):
        b = min(N, a + block)
        S = V[a:b] @ V[:b].T
        jj = torch.arange(b, device=DEV)[None, :]; ii = torch.arange(a, b, device=DEV)[:, None]
        m = jj < ii
        if L is not None:
            m &= L[a:b, None] != L[None, :b]
        if A is not None:
            m &= A[None, :b]
        S = S.masked_fill(~m, NEG)
        kk = min(k, b)
        out[a - start:b - start, :kk] = torch.topk(S, kk, dim=1).values
    return out.cpu().numpy()


def sd_stat(F_sd, accts, start, k=50, buf=1000):
    """Mean L2 distance to the k nearest earlier queries of the same account (inf if fewer than k)."""
    Fv = F.normalize(_t(F_sd), dim=1); N = Fv.shape[0]; out = np.full(N - start, np.inf, np.float32)
    acc = np.asarray(accts)
    for a in np.unique(acc[start:]):
        idx = np.nonzero(acc == a)[0]
        if len(idx) <= k:
            continue
        Xa = Fv[idx]
        for c0 in range(0, len(idx), 512):
            c1 = min(len(idx), c0 + 512); rows = torch.arange(c0, c1, device=DEV)
            lo = max(0, c0 - buf)
            D = torch.cdist(Xa[c0:c1], Xa[lo:c1])
            jj = torch.arange(lo, c1, device=DEV)[None, :]
            ok = (jj < rows[:, None]) & (jj >= rows[:, None] - buf)
            D = D.masked_fill(~ok, float("inf"))
            cnt = ok.sum(1)
            kk = torch.topk(D, min(k, D.shape[1]), dim=1, largest=False).values
            mval = kk.mean(1); mval[cnt < k] = float("inf")
            for r, gi in enumerate(idx[c0:c1]):
                if gi >= start:
                    out[gi - start] = float(mval[r])
    return out


def bl_stat(H, start, cap=400):
    N = H.shape[0]; table = defaultdict(list); out = np.zeros(N - start, np.int32)
    for i in range(N):
        row = H[i]
        if i >= start:
            c = Counter()
            for h in row:
                if h == 0:
                    continue
                lst = table.get(int(h))
                if lst:
                    c.update(lst[-cap:])
            out[i - start] = max(c.values()) if c else 0
        for h in set(int(v) for v in row if v != 0):
            table[h].append(i)
    return out


def ph_stat(P, start, block=2048):
    Pt = _t(P, torch.int64); N = Pt.shape[0]; out = torch.full((N - start,), 99, dtype=torch.int16, device=DEV)
    for a in range(start, N, block):
        b = min(N, a + block)
        D = popcount64(Pt[a:b, None] ^ Pt[None, :b])
        jj = torch.arange(b, device=DEV)[None, :]; ii = torch.arange(a, b, device=DEV)[:, None]
        D = D.masked_fill(jj >= ii, 99)
        out[a - start:b - start] = D.min(1).values
    return out.cpu().numpy()


def gwad_hist(GW, accts, start, bins=20):
    """Per query: histogram of update cosines over the account's last GWAD_WIN queries."""
    G = np.asarray(GW, dtype=np.float32); acc = np.asarray(accts); N = len(G)
    out = np.zeros((N - start, bins), np.float32); valid = np.zeros(N - start, bool)
    last = defaultdict(list)
    for i in range(N):
        a = int(acc[i]); last[a].append(i)
        if len(last[a]) > GWAD_WIN:
            last[a].pop(0)
        if i >= start:
            vals = G[last[a]].ravel(); vals = vals[~np.isnan(vals)]
            if len(vals) >= 8:
                h, _ = np.histogram(vals, bins=bins, range=(-1, 1)); out[i - start] = h / h.sum(); valid[i - start] = True
    return out, valid


def ljung_box_p(x, h=10):
    from scipy.stats import chi2
    x = np.asarray(x, np.float64); n = len(x); x = x - x.mean(); v = (x * x).sum()
    if v <= 1e-12 or n < 3:
        return 1.0
    h = min(h, n - 2); q = 0.0
    for k in range(1, h + 1):
        r = (x[k:] * x[:-k]).sum() / v; q += r * r / (n - k)
    return float(chi2.sf(n * (n + 2) * q, h))


def lee_stat(LH, PV, PI, ds, start, sub_cap=50, min_len=15):
    """Phase 1: salted window overlap >= thr joins the earlier query's subsequence. Phase 2:
    Ljung-Box p-value of the top-class probability series of that subsequence."""
    thr = LEE[ds]["thr"]; N = LH.shape[0]; table = defaultdict(list); sub_of = {}; subs = []
    out = np.ones(N - start, np.float32)
    for i in range(N):
        c = Counter()
        for h in LH[i]:
            lst = table.get(int(h))
            if lst:
                c.update(lst[-200:])
        best = c.most_common(1)
        if best and best[0][1] >= thr:
            s = sub_of[best[0][0]]
        else:
            s = len(subs); subs.append({"c1": int(PI[i, 0]), "p": []})
        sub_of[i] = s; S = subs[s]
        row = np.nonzero(PI[i] == S["c1"])[0]
        S["p"].append(float(PV[i, row[0]]) if len(row) else 0.0)
        if len(S["p"]) > sub_cap:
            S["p"].pop(0)
        if i >= start and len(S["p"]) >= min_len:
            out[i - start] = ljung_box_p(S["p"])
        for h in set(int(v) for v in LH[i]):
            table[h].append(i)
    return out


LABEL_WIN = 32


def label_stat(labels, accts, start):
    """Label-only evidence (never reads an input). Per account, the largest number of label changes
    between consecutive queries on one label pair among the account's last LABEL_WIN queries."""
    hist = defaultdict(list); out = np.zeros(len(labels), np.float32)
    for t, (l, a) in enumerate(zip(np.asarray(labels).tolist(), np.asarray(accts).tolist())):
        h = hist[a]; h.append(int(l))
        if len(h) > LABEL_WIN:
            h.pop(0)
        if len(h) >= 2:
            c = Counter(frozenset((u, v)) for u, v in zip(h[:-1], h[1:]) if u != v)
            out[t] = max(c.values()) if c else 0
    return out[start:]


# ---------------------------------------------------------------- detector registry
def det_list():
    D = {
        "SD": dict(kind="low"), "Blacklight": dict(kind="high"), "PIHA": dict(kind="low"),
        "AdvQDet-style": dict(kind="high"), "GWAD-style": dict(kind="high"), "Lee et al.": dict(kind="low"),
        "Margin test": dict(kind="low"), "Label-only": dict(kind="high"),
        "TREMOR": dict(kind="high", space="phi", label=True, mem=True, k=5),
    }
    return D


ABLATIONS = {   # name: TREMOR variant (all use the witness count statistic on their space)
    "TREMOR": dict(space="phi", label=True, mem=True, k=5),
    "no label condition": dict(space="phi", label=False, mem=True, k=1),
    "logits instead of phi": dict(space="logit", label=True, mem=True, k=5),
    "early layer instead of phi": dict(space="early", label=True, mem=True, k=5),
    "pixels instead of phi": dict(space="pix", label=True, mem=True, k=5),
    "public encoder instead of phi": dict(space="pub", label=True, mem=True, k=5),
    "k=1": dict(space="phi", label=True, mem=True, k=1),
    "k=3": dict(space="phi", label=True, mem=True, k=3),
    "k=12": dict(space="phi", label=True, mem=True, k=12),
    "store every query": dict(space="phi", label=True, mem=False, k=5),
    "sketch d=16": dict(space="phi16", label=True, mem=True, k=5),
    "sketch d=256": dict(space="phi256", label=True, mem=True, k=5),
}


def tremor_space(sig, space, ds):
    d = PLAN[ds]["d"]
    if space == "phi":
        return sig["s_phi"][:, :d]
    if space.startswith("phi"):
        return sig["s_phi"][:, :int(space[3:])]
    return sig["s_" + space]


def stat_for(det, sig, start, ds, tau_mem=None, variant=None, gwad_lr=None):
    if det == "TREMOR" or variant is not None:
        cfg = variant or ABLATIONS["TREMOR"]
        V = tremor_space(sig, cfg["space"], ds).astype(np.float32)
        allow = (sig["mar"].astype(np.float32) <= tau_mem) if (cfg["mem"] and tau_mem is not None) else None
        return sim_topk_earlier(V, start, labels=(sig["lab"].astype(np.int64) if cfg["label"] else None), allow_j=allow)
    if det == "SD":
        return sd_stat(sig["f_sd"].astype(np.float32), sig["acct"], start)
    if det == "Blacklight":
        return bl_stat(sig["bl"], start)
    if det == "PIHA":
        return ph_stat(sig["ph"], start)
    if det == "AdvQDet-style":
        return sim_topk_earlier(sig["f_adv"].astype(np.float32), start, k=1)[:, 0]
    if det == "GWAD-style":
        Hh, valid = gwad_hist(sig["gw"], sig["acct"], start)
        sc = np.zeros(len(valid), np.float32)
        if gwad_lr is not None and valid.any():
            sc[valid] = gwad_lr.predict_proba(Hh[valid])[:, 1]
        return sc
    if det == "Lee et al.":
        return lee_stat(sig["lee"], sig["pv"].astype(np.float32), sig["pi"].astype(np.int64), ds, start)
    if det == "Margin test":      # boundary proximity: the query's own top-two logit margin
        return sig["mar"].astype(np.float32)[start:]
    if det == "Label-only":       # labels per account, no input at all
        return label_stat(sig["lab"], sig["acct"], start)
    raise ValueError(det)


LOW_DETS = ("SD", "PIHA", "Lee et al.", "Margin test")


def alarm_of(det, stat, thr, k=1):
    if det in LOW_DETS:
        return stat <= thr if det != "Lee et al." else stat < thr
    if stat.ndim == 2:
        return stat[:, k - 1] >= thr
    return stat >= thr


def thr_grid(det):
    if det == "SD":
        return np.concatenate([np.linspace(0.0, 0.5, 101), np.linspace(0.5, 1.5, 51)[1:]])
    if det == "Blacklight":
        return np.arange(1, 51)
    if det == "PIHA":
        return np.arange(0, 33)
    if det == "Lee et al.":
        return np.concatenate([np.logspace(-12, -3, 37), np.linspace(0.002, 0.1, 50)])
    if det == "GWAD-style":
        return np.linspace(0.0, 1.0, 201)
    if det == "Margin test":
        return np.unique(np.concatenate([np.logspace(-6, 1.4, 150), [0.0]]))
    if det == "Label-only":
        return np.arange(1, LABEL_WIN + 1)
    return np.concatenate([np.linspace(-1, 0.99, 200), 1 - np.logspace(-2, -7, 60)])


def strict_order(det, grid):
    # most sensitive first
    if det in LOW_DETS:
        return sorted(grid, reverse=True)
    return sorted(grid)


# ==============================================================================================
# Cell 11. Stage S3: calibrate every detector on benign calibration traffic at a query-level false
# alarm target of 0.5%, then measure false alarms per LOOKALIKE category and detection of the
# standard attacks. Results go to OUT/passive_<ds>_<victim>.json.
# ==============================================================================================
ALPHA = 0.005
CAL_CATS = ["NAT_cal", "REUP_cal", "VID_cal"]
TEST_CATS = ["NAT_te", "REUP_te", "VID_te", "FINE_te", "EXPL_te", "OPT_te"]


def concat_sig(a, b, keys=None):
    keys = keys or [k for k in a if k in b and not k.startswith("f_sd_is")]
    out = {}
    for k in keys:
        if np.asarray(a[k]).ndim == 0:
            continue
        out[k] = np.concatenate([a[k], b[k]])
    return out


def slice_sig(s, n):
    return {k: (v[:n] if np.asarray(v).ndim > 0 else v) for k, v in s.items()}


def benign_sig(ds, vname, cat):
    return load_sigs(OUT / "benign" / f"{ds}_{vname}_{cat}.npz")


def train_gwad_lr(ds, vname):
    from sklearn.linear_model import LogisticRegression
    Xs, ys = [], []
    for c in CAL_CATS:
        s = benign_sig(ds, vname, c); Hh, v = gwad_hist(s["gw"], s["acct"], 0); Xs.append(Hh[v]); ys.append(np.zeros(v.sum()))
    held = PLAN[ds]["gwad_heldout"][vname]
    files = sorted(glob.glob(str(OUT / "traces" / f"{ds}_{held}_HSJA_*.npz")))[:10] or \
        sorted(glob.glob(str(OUT / "traces" / f"{ds}_{vname}_HSJA_*.npz")))[-3:]
    for f in files:
        s = load_sigs(f); Hh, v = gwad_hist(s["gw"], s["acct"], 0); Xs.append(Hh[v]); ys.append(np.ones(v.sum()))
    X = np.concatenate(Xs); y = np.concatenate(ys)
    if len(np.unique(y)) < 2:
        return None
    w = np.where(y == 1, (y == 0).sum() / max(1, (y == 1).sum()), 1.0)
    lr = LogisticRegression(max_iter=2000).fit(X, y, sample_weight=w)
    log(f"GWAD-style classifier for {ds}/{vname} trained on {int((y==0).sum())} benign and {int((y==1).sum())} attack windows")
    return lr


def calibrate(det, cal_stats, k=1):
    grid = thr_grid(det)
    for thr in strict_order(det, grid):
        a = n = 0
        for st in cal_stats:
            al = alarm_of(det, st, thr, k); a += int(al.sum()); n += len(al)
        if a / max(n, 1) <= ALPHA:
            return float(thr)
    return float(strict_order(det, grid)[-1])


def first_alarm(al):
    h = np.nonzero(al)[0]
    return int(h[0]) + 1 if len(h) else None


def stage_S3():
    if stage_done("S3_passive"):
        return
    status("S3_passive")
    for ds in PLAN:
        for vname in PLAN[ds]["victims"]:
            outf = OUT / f"passive_{ds}_{vname}.json"
            if outf.exists():
                continue
            if not all((OUT / "benign" / f"{ds}_{vname}_{c}.npz").exists() for c in CAL_CATS + TEST_CATS):
                log(f"S3 skips {ds}/{vname}: benign signatures missing", level="WARN"); continue
            main = vname == PLAN[ds]["main"]
            cal = {c: benign_sig(ds, vname, c) for c in CAL_CATS}
            te = {c: benign_sig(ds, vname, c) for c in TEST_CATS}
            tau = float(np.median(cal["NAT_cal"]["mar"].astype(np.float32)))
            hist = slice_sig(te["NAT_te"], HIST_N)
            lr = train_gwad_lr(ds, vname) if main else None
            dets = list(det_list()) if main else ["TREMOR"]
            variants = dict(ABLATIONS) if main else {"TREMOR": ABLATIONS["TREMOR"]}
            res = {"tau_mem": tau, "dets": {}, "n_test": {c: int(len(te[c]["lab"])) for c in TEST_CATS}}
            trace_files = sorted(f for f in glob.glob(str(OUT / "traces" / f"{ds}_{vname}_*.npz")) if ".tmp" not in f)
            todo = [(d, None) for d in dets if d != "TREMOR"] + [("TREMOR", (n, v)) for n, v in variants.items()]
            for det, var in todo:
                name = det if var is None else var[0]
                cfg = None if var is None else var[1]; kk = 1 if cfg is None else cfg["k"]
                t0 = time.time()
                if det == "SD":   # as in its paper, SD is calibrated on each benign stream as one account
                    cst = [stat_for(det, dict(cal[c], acct=np.zeros_like(cal[c]["acct"])), 0, ds, tau, cfg, lr) for c in CAL_CATS]
                else:
                    cst = [stat_for(det, cal[c], 0, ds, tau, cfg, lr) for c in CAL_CATS]
                thr = calibrate(det, cst, kk)
                fpr, users = {}, {}
                for c in TEST_CATS:
                    st = stat_for(det, te[c], 0, ds, tau, cfg, lr); al = alarm_of(det, st, thr, kk)
                    fpr[c] = float(al.mean()) * 100
                    acc = te[c]["acct"]; flagged = set(acc[al].tolist())
                    users[c] = 100.0 * len(flagged) / max(1, len(set(acc.tolist())))
                per_attack = defaultdict(list)
                for f in trace_files:
                    a = Path(f).stem.split("_")[-2]
                    s = load_sigs(f); full = concat_sig(hist, s)
                    st = stat_for(det, full, HIST_N, ds, tau, cfg, lr); al = alarm_of(det, st, thr, kk)
                    q = first_alarm(al)
                    per_attack[a].append(dict(q=q, best=float(s["best_adv"]), n=int(len(s["lab"]))))
                det_res = {}
                for a, lst in per_attack.items():
                    qs = [r["q"] for r in lst if r["q"] is not None]
                    det_res[a] = dict(dr=100.0 * len(qs) / len(lst), q_med=(float(np.median(qs)) if qs else None), n=len(lst), qs=qs)
                res["dets"][name] = dict(thr=thr, fpr=fpr, users=users, attacks=det_res)
                log(f"S3 {ds}/{vname} {name:30s} thr={thr:.6g}  FPR " + " ".join(f"{c.split('_')[0]}={fpr[c]:.2f}" for c in TEST_CATS)
                    + f"  DR={np.mean([v['dr'] for v in det_res.values()]) if det_res else float('nan'):.1f}  ({time.time()-t0:.0f}s)")
                if time_left("S3_passive") < 0 and not main:
                    break
            atomic_save_json(res, outf)
            status("S3_passive", ds=ds, victim=vname)
    mark_done("S3_passive")


# ==============================================================================================
# Cell 12. Online defenses for the adaptive runs. observe(xs, out, accts) returns a boolean tensor,
# True for answered queries and False for rejected ones. Each instance starts with the benign
# history in its store, exactly as in the passive evaluation.
# ==============================================================================================
class OnlineTremor:
    def __init__(self, ds, vname, rho, k=5, tau=None, quarantine=True, cfg=None, hist=None, qperiod=10000):
        self.ds, self.rho, self.k, self.tau, self.quarantine = ds, rho, k, tau, quarantine
        self.cfg = cfg or ABLATIONS["TREMOR"]; self.sp = spaces_of(ds, vname)
        self.enc_adv = encoders_of(ds)[1] if self.cfg["space"] == "pub" else None
        V = tremor_space(hist, self.cfg["space"], ds).astype(np.float32)
        keep = (hist["mar"].astype(np.float32) <= tau) if (self.cfg["mem"] and tau is not None) else np.ones(len(V), bool)
        self.V = F.normalize(_t(V[keep]), dim=1); self.L = _t(hist["lab"][keep], torch.int64)
        self.E = torch.zeros(0, self.V.shape[1], device=DEV); self.E_t = []; self.t = 0; self.qperiod = qperiod

    def _sketch(self, xs, out):
        sp = self.cfg["space"]; d = PLAN[self.ds]["d"]
        if sp.startswith("phi"):
            dd = d if sp == "phi" else int(sp[3:]); s = self.sp["phi"](out[1])[:, :dd]
        elif sp == "logit":
            s = self.sp["logit"](out[0])[:, :64]
        elif sp == "early":
            s = self.sp["early"](out[2])[:, :128]
        elif sp == "pix":
            s = self.sp["pix"](pixel_feats(xs))[:, :128]
        else:
            s = self.sp["pub"](self.enc_adv(xs))[:, :128]
        return F.normalize(s.float(), dim=1)

    @torch.no_grad()
    def observe(self, xs, out, accts):
        v = self._sketch(xs, out); y = out[0].argmax(1); B = v.shape[0]
        m = margins_t(out[0])
        keep = (m <= self.tau) if (self.cfg["mem"] and self.tau is not None) else torch.ones(B, dtype=torch.bool, device=DEV)
        S2 = v @ v.T
        tri = torch.tril(torch.ones(B, B, dtype=torch.bool, device=DEV), -1) & keep[None, :]   # earlier, kept
        if self.cfg["label"]:
            c1 = ((self.V @ v.T >= self.rho) & (self.L[:, None] != y[None, :])).sum(0)
            c2 = ((S2 >= self.rho) & tri & (y[:, None] != y[None, :])).sum(1)
        else:
            c1 = (self.V @ v.T >= self.rho).sum(0)
            c2 = ((S2 >= self.rho) & tri).sum(1)
        alarm = (c1 + c2) >= self.k
        if self.quarantine:
            if self.E.shape[0]:
                alive = torch.tensor([self.t - t0 <= self.qperiod for t0 in self.E_t], device=DEV)
                if alive.any():
                    alarm |= ((self.E[alive] @ v.T) >= self.rho).any(0)
            a_idx = torch.nonzero(alarm & ((c1 + c2) >= self.k)).flatten()
            if len(a_idx):
                Sq = S2[a_idx]                                    # epicenters created inside this batch
                later = torch.arange(B, device=DEV)[None, :] > a_idx[:, None]
                alarm |= ((Sq >= self.rho) & later).any(0)
                self.E = torch.cat([self.E, v[a_idx]]); self.E_t += [self.t] * len(a_idx)
        self.V = torch.cat([self.V, v[keep]]); self.L = torch.cat([self.L, y[keep]]); self.t += B
        return (~alarm).cpu()


class OnlineAdvQDet:
    def __init__(self, ds, thr, hist):
        self.enc = encoders_of(ds)[1]; self.thr = thr; self.V = F.normalize(_t(hist["f_adv"].astype(np.float32)), dim=1)

    @torch.no_grad()
    def observe(self, xs, out, accts):
        v = F.normalize(self.enc(xs).float(), dim=1); B = v.shape[0]
        a1 = (self.V @ v.T).max(0).values >= self.thr
        S2 = v @ v.T; tri = torch.tril(torch.ones(B, B, dtype=torch.bool, device=DEV), -1)
        a2 = ((S2 >= self.thr) & tri).any(1)
        self.V = torch.cat([self.V, v]); return (~(a1 | a2)).cpu()


class OnlinePIHA:
    def __init__(self, thr, hist):
        self.thr = thr; self.P = _t(hist["ph"], torch.int64)

    @torch.no_grad()
    def observe(self, xs, out, accts):
        p = phash_sig(xs).to(DEV); B = p.shape[0]
        d1 = popcount64(self.P[:, None] ^ p[None, :]).min(0).values if self.P.shape[0] else torch.full((B,), 99, device=DEV)
        D2 = popcount64(p[:, None] ^ p[None, :]); tri = torch.tril(torch.ones(B, B, dtype=torch.bool, device=DEV), -1)
        d2 = D2.masked_fill(~tri, 99).min(1).values
        al = torch.minimum(d1, d2) <= self.thr
        self.P = torch.cat([self.P, p]); return (~al).cpu()


class OnlineBlacklight:
    def __init__(self, ds, thr, hist):
        self.ds, self.thr = ds, thr; self.table = defaultdict(list); self.n = 0
        for row in hist["bl"]:
            self._add(row)

    def _add(self, row):
        for h in set(int(v) for v in row if v != 0):
            self.table[h].append(self.n)
        self.n += 1

    def observe(self, xs, out, accts):
        S = blacklight_sig(xs, BL_W[self.ds]).numpy(); ok = np.ones(len(S), bool)
        for i, row in enumerate(S):
            c = Counter()
            for h in row:
                if h:
                    lst = self.table.get(int(h))
                    if lst:
                        c.update(lst[-400:])
            if c and max(c.values()) >= self.thr:
                ok[i] = False
            self._add(row)
        return torch.from_numpy(ok)


class OnlineLee:
    def __init__(self, ds, thr, hist):
        self.ds, self.thr = ds, thr; self.table = defaultdict(list); self.sub_of = {}; self.subs = []; self.n = 0
        self.gen = torch.Generator(device="cpu").manual_seed(KEY_SEED + 123)
        for i in range(len(hist["lab"])):
            self._step(hist["lee"][i], hist["pv"][i].astype(np.float32), hist["pi"][i].astype(np.int64), record=False)

    def _step(self, lh, pv, pi, record=True):
        c = Counter()
        for h in lh:
            lst = self.table.get(int(h))
            if lst:
                c.update(lst[-200:])
        best = c.most_common(1)
        if best and best[0][1] >= LEE[self.ds]["thr"]:
            s = self.sub_of[best[0][0]]
        else:
            s = len(self.subs); self.subs.append({"c1": int(pi[0]), "p": []})
        self.sub_of[self.n] = s; S = self.subs[s]; r = np.nonzero(pi == S["c1"])[0]
        S["p"].append(float(pv[r[0]]) if len(r) else 0.0)
        if len(S["p"]) > 50:
            S["p"].pop(0)
        for h in set(int(v) for v in lh):
            self.table[h].append(self.n)
        self.n += 1
        return record and len(S["p"]) >= 15 and ljung_box_p(S["p"]) < self.thr

    def observe(self, xs, out, accts):
        LH = lee_sig(xs, self.ds, self.gen).numpy(); pv, pi = softmax_top(out[0], 10 if self.ds == "c10" else 20)
        pv = pv.float().cpu().numpy(); pi = pi.long().cpu().numpy()
        return torch.from_numpy(np.array([not self._step(LH[i], pv[i], pi[i]) for i in range(len(LH))]))


class OnlineSD:
    def __init__(self, ds, thr, k=50, buf=1000):
        self.enc = encoders_of(ds)[0]; self.thr, self.k, self.buf = thr, k, buf; self.B = {}

    @torch.no_grad()
    def observe(self, xs, out, accts):
        v = F.normalize(self.enc(xs).float(), dim=1); ok = torch.ones(v.shape[0], dtype=torch.bool)
        for i in range(v.shape[0]):
            a = int(accts[i]); buf = self.B.get(a)
            if buf is not None and buf.shape[0] >= self.k:
                d = torch.cdist(v[i:i + 1], buf)[0]
                if float(torch.topk(d, self.k, largest=False).values.mean()) <= self.thr:
                    ok[i] = False
            nb = v[i:i + 1] if buf is None else torch.cat([buf, v[i:i + 1]])[-self.buf:]
            self.B[a] = nb
        return ok


class OnlineGWAD:
    def __init__(self, ds, thr, lr):
        self.thr, self.lr, self.prev = thr, lr, {}; self.rows = defaultdict(list)

    @torch.no_grad()
    def observe(self, xs, out, accts):
        gw, self.prev = gwad_feats(xs, accts, self.prev); gw = gw.float().numpy(); ok = np.ones(len(gw), bool)
        for i in range(len(gw)):
            a = int(accts[i]); self.rows[a].append(gw[i])
            if len(self.rows[a]) > GWAD_WIN:
                self.rows[a].pop(0)
            vals = np.concatenate(self.rows[a]); vals = vals[~np.isnan(vals)]
            if self.lr is not None and len(vals) >= 8:
                h, _ = np.histogram(vals, bins=20, range=(-1, 1))
                if self.lr.predict_proba((h / h.sum())[None])[0, 1] >= self.thr:
                    ok[i] = False
        return torch.from_numpy(ok)


class OnlineMargin:
    """Boundary proximity. Rejects a query whose top-two logit margin is at most the threshold."""

    def __init__(self, thr):
        self.thr = thr

    @torch.no_grad()
    def observe(self, xs, out, accts):
        return (margins_t(out[0]) > self.thr).cpu()


class OnlineLabelOnly:
    """Labels per account, no input. Rejects a query when the account's last LABEL_WIN labels hold at
    least thr changes between consecutive queries on one label pair."""

    def __init__(self, thr):
        self.thr = thr; self.H = defaultdict(list)

    @torch.no_grad()
    def observe(self, xs, out, accts):
        ys = out[0].argmax(1).cpu().numpy(); ok = np.ones(len(ys), bool)
        for i, (l, a) in enumerate(zip(ys.tolist(), np.asarray(accts).tolist())):
            h = self.H[a]; h.append(int(l))
            if len(h) > LABEL_WIN:
                h.pop(0)
            if len(h) >= 2:
                c = Counter(frozenset((u, v)) for u, v in zip(h[:-1], h[1:]) if u != v)
                if c and max(c.values()) >= self.thr:
                    ok[i] = False
        return torch.from_numpy(ok)


def make_defense(name, ds, vname, P, hist, lr=None, cfg=None, quarantine=True, rho=None):
    d = P["dets"]
    if name == "None":
        return None
    if name == "TREMOR":
        thr = rho if rho is not None else d["TREMOR"]["thr"]
        return OnlineTremor(ds, vname, thr, k=(cfg or ABLATIONS["TREMOR"])["k"], tau=P["tau_mem"], quarantine=quarantine, cfg=cfg, hist=hist)
    if name == "SD":
        return OnlineSD(ds, d["SD"]["thr"])
    if name == "Blacklight":
        return OnlineBlacklight(ds, d["Blacklight"]["thr"], hist)
    if name == "PIHA":
        return OnlinePIHA(d["PIHA"]["thr"], hist)
    if name == "AdvQDet-style":
        return OnlineAdvQDet(ds, d["AdvQDet-style"]["thr"], hist)
    if name == "GWAD-style":
        return OnlineGWAD(ds, d["GWAD-style"]["thr"], lr)
    if name == "Lee et al.":
        return OnlineLee(ds, d["Lee et al."]["thr"], hist)
    if name == "Margin test":
        return OnlineMargin(d["Margin test"]["thr"])
    if name == "Label-only":
        return OnlineLabelOnly(d["Label-only"]["thr"])
    raise ValueError(name)


# ==============================================================================================
# Cell 13. Stage S4: adaptive attacks against every defense with a reject action (TREMOR also
# quarantines). Sources are visited round-robin so that every cell of the tables fills evenly
# when the time budget is tight.
# ==============================================================================================
ADAPT = ["OARS-HSJA", "OARS-SignOPT", "OARS-Boundary", "OARS-RayS", "Sybil+interleave", "Cover traffic",
         "Feature blinding", "Continuous re-rendering", "Border replacement", "OARS+subspace"]
BASE_OF = {"OARS-HSJA": "HSJA", "OARS-SignOPT": "SignOPT", "OARS-Boundary": "Boundary", "OARS-RayS": "RayS",
           "Sybil+interleave": "HSJA", "Cover traffic": "HSJA", "Feature blinding": "HSJA",
           "Continuous re-rendering": "HSJA", "Border replacement": "HSJA", "OARS+subspace": "SubHSJA"}
DEFS = ["None", "SD", "Blacklight", "PIHA", "AdvQDet-style", "GWAD-style", "Lee et al.", "Margin test", "Label-only", "TREMOR"]
NONE_RUN = {"Continuous re-rendering", "Border replacement"}   # transforms that change the attack even without a defense
N_ACTIVE = {"c10": 60 if not SMOKE else 1, "in": 40 if not SMOKE else 1}   # v20: 상한(리포트 필터용)
N_ACTIVE_MAIN  = {"c10": 60 if not SMOKE else 1, "in": 40 if not SMOKE else 1}  # 주장을 지탱하는 열
N_ACTIVE_OTHER = {"c10": 40 if not SMOKE else 1, "in": 10 if not SMOKE else 1}   # 비교용 열
MAIN_COLS = {"None", "TREMOR"}
# v22: stage_S4 에서도 보이도록 모듈 수준에 둔다. stage_S2 안의 동명 지역변수와 값이 같다.
N_GEN = {"c10": 12 if not SMOKE else 1, "in": 10 if not SMOKE else 1}
# v27: if time is left after S6, the comparison columns grow to these source counts (stage S4x)
N_EXT_OTHER = {"c10": 60 if not SMOKE else 2, "in": 20 if not SMOKE else 2}
_GWLR = {}
_S4_TRIED, _S6_TRIED = set(), set()     # v27: a key that failed in this session is not tried again in it


def passive_of(ds, vname):
    return json.load(open(OUT / f"passive_{ds}_{vname}.json"))


def gwad_lr_of(ds, vname):
    if (ds, vname) not in _GWLR:
        _GWLR[(ds, vname)] = train_gwad_lr(ds, vname)
    return _GWLR[(ds, vname)]


def nat_pool_u8(ds, n=500):
    k = ("natpool", ds, n)      # v27: cached. On ImageNet it otherwise decodes 500 JPEGs on every run
    if k not in _CACHE:
        pools = benign_pools(ds); which, pool = pools["te"]
        _CACHE[k] = fetch_images(ds, which, pool[-(n + 200):-200] if len(pool) > n + 200 else pool[:n])
    return _CACHE[k]


def adaptive_run(ds, vname, dname, adapt, j, seed, cfg=None, quarantine=True, rho=None):
    P = passive_of(ds, vname); hist = slice_sig(benign_sig(ds, vname, "NAT_te"), HIST_N)
    lr = gwad_lr_of(ds, vname) if dname == "GWAD-style" else None
    dfn = make_defense(dname, ds, vname, P, hist, lr=lr, cfg=cfg, quarantine=quarantine, rho=rho)
    src = attack_sources(ds, vname, PLAN[ds]["nsrc"]); x0, y0 = source_tensor(ds, src, j)
    v = victim_of(ds, vname); transform, sybil, cover = None, False, None
    if adapt == "Feature blinding":
        eps = 0.1 if ds == "c10" else 1.0
        enc_sd, enc_adv, adv_net = encoders_of(ds)
        if dname == "SD":
            transform = feature_blind(enc_sd.f, eps, seed=seed)
        elif dname == "AdvQDet-style":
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
    t0 = time.time(); run_attack(a, o, x0, seed)
    eps = PLAN[ds]["eps_linf"] if ATTACK_NORM[a] == "linf" else PLAN[ds]["eps_l2"]
    sm = (o.sig_sum / max(1, o.sig_n)) if adapt.startswith("OARS") else 0.0
    return dict(best=base.best_adv, succ=bool(base.best_adv <= eps), rejected=base.rejected, n=base.n,
                sigma=getattr(o, "sigma", 0.0), sigma_mean=sm, sigma_max=getattr(o, "sig_max", 0.0), secs=time.time() - t0)


TIER_NAME = {0: "CIFAR-10 TREMOR/None + generality", 1: "CIFAR-10 other defenses",
             2: "ImageNet TREMOR/None + generality", 3: "ImageNet other defenses",
             4: "CIFAR-10 other defenses, extra sources", 5: "ImageNet other defenses, extra sources"}


def s4_jobs(max_tier=3):
    """v27: every adaptive run with its priority tier.
    0 CIFAR-10 claim columns (None, TREMOR) and generality, 1 CIFAR-10 comparison columns,
    2 ImageNet claim columns and generality, 3 ImageNet comparison columns,
    4 CIFAR-10 comparison columns up to N_EXT_OTHER, 5 ImageNet comparison columns up to N_EXT_OTHER.
    Inside a tier the sources go round-robin, so every cell grows evenly when time runs out."""
    jobs = []
    for ds in PLAN:
        if not PLAN[ds]["victims"]:
            continue
        t_base, t_ext = (0, 4) if ds == "c10" else (2, 5)
        vname = PLAN[ds]["main"]
        for j in range(max(N_ACTIVE_MAIN[ds], N_ACTIVE_OTHER[ds], N_EXT_OTHER[ds])):
            for adapt in ADAPT:
                for dname in DEFS:
                    if dname == "None" and adapt not in NONE_RUN:
                        continue      # the undefended base attack is already in the S2 traces
                    if dname in MAIN_COLS:
                        if j < N_ACTIVE_MAIN[ds]:
                            jobs.append((t_base, ds, vname, dname, adapt, j))
                    elif j < N_ACTIVE_OTHER[ds]:
                        jobs.append((t_base + 1, ds, vname, dname, adapt, j))
                    elif j < N_EXT_OTHER[ds]:
                        jobs.append((t_ext, ds, vname, dname, adapt, j))
        for j in range(N_GEN[ds]):          # generality: OARS-HSJA against TREMOR on every other victim
            for vn in PLAN[ds]["victims"]:
                if vn != vname:
                    jobs.append((t_base, ds, vn, "TREMOR", "OARS-HSJA", j))
    jobs = [t for t in jobs if t[0] <= max_tier]
    jobs.sort(key=lambda t: (t[0], t[5]))    # stable: tier, then source; the listed order inside a source
    return jobs


def _jkey(t):
    return f"{t[1]}|{t[2]}|{t[3]}|{t[4]}|{t[5]}"


def _fmt_h(s):
    return f"{s/3600:.1f} h" if s >= 3600 else f"{s/60:.0f} min"


def _gpu_mem():
    if DEV.type != "cuda":
        return "cpu"
    return f"GPU {torch.cuda.memory_reserved()/2**30:.1f}/{torch.cuda.get_device_properties(0).total_memory/2**30:.0f} GiB"


def _s4_progress(led, jobs, secs):
    """One line per tier: runs done and an estimate of the time left from median run times."""
    lines = []
    for tier in sorted({t[0] for t in jobs}):
        tj = [t for t in jobs if t[0] == tier]
        left = [t for t in tj if not led.ok(_jkey(t))]
        eta = sum(np.median(secs[t[1]]) if secs.get(t[1]) else (60.0 if t[1] == "in" else 8.0) for t in left)
        lines.append(f"tier {tier} {TIER_NAME[tier]:42s} {len(tj) - len(left):5d}/{len(tj):5d} done, about {_fmt_h(eta)} of runs left")
    return lines


def _run_s4_jobs(stage, max_tier):
    led = Ledger(OUT / "active" / "ledger.jsonl")
    jobs = s4_jobs(max_tier)
    n_ok = sum(1 for t in jobs if led.ok(_jkey(t)))
    n_err = sum(1 for t in jobs if led.has(_jkey(t)) and not led.ok(_jkey(t)))
    log(f"{stage}: {len(jobs)} adaptive runs in tiers 0 to {max_tier}, {n_ok} already done, "
        f"{n_err} earlier failures will be tried once more")
    secs = defaultdict(list)
    for r in led.good().values():          # earlier run times give the first estimate
        if r.get("secs", 0) > 0:
            secs[r["ds"]].append(float(r["secs"]))
    for ln in _s4_progress(led, jobs, secs):
        log("   " + ln)
    since, n_new = time.time(), 0
    for t in jobs:
        tier, ds, vname, dname, adapt, j = t
        key = _jkey(t)
        if led.ok(key) or key in _S4_TRIED:
            continue
        if time_left(stage) < 0:
            log(f"{stage} budget exhausted; the tables report the runs finished so far", level="WARN"); break
        if not (OUT / f"passive_{ds}_{vname}.json").exists():
            continue
        prev = led.done.get(key)
        _S4_TRIED.add(key)
        if DEV.type == "cuda":
            torch.cuda.reset_peak_memory_stats()
        try:
            r = adaptive_run(ds, vname, dname, adapt, j, seed=stable_seed(key))
        except Exception as e:
            log(f"{stage} run {key} failed: {e}\n{traceback.format_exc()}", level="ERROR")
            r = dict(best=float("inf"), succ=False, rejected=-1, n=0, sigma=0.0, secs=0.0, error=str(e)[:500])
            if DEV.type == "cuda":
                torch.cuda.empty_cache()
        r["tier"] = tier
        r["attempt"] = (prev.get("attempt", 1) + 1) if prev is not None else 1
        if DEV.type == "cuda":
            r["peak_gb"] = round(torch.cuda.max_memory_reserved() / 2**30, 2)
            if ds == "in":
                torch.cuda.empty_cache()      # v27: release cached blocks after every ImageNet run
        led.add(key, ds=ds, victim=vname, defense=dname, adapt=adapt, src=j, **r)
        n_new += 1
        if "error" not in r:
            secs[ds].append(float(r["secs"]))
            if r["secs"] > 900:
                log(f"slow run {key}: {r['secs']:.0f}s, peak {r.get('peak_gb', 0)} GiB", level="WARN")
        every = 5 if ds == "in" else 25
        if n_new % every == 0:
            log(f"{stage} +{n_new} runs this session ({(time.time() - since) / n_new:.1f}s each)  last {key}: "
                f"success={r['succ']} best={r['best']:.4f} rejected={r['rejected']} ({r['secs']:.0f}s)  "
                f"{_gpu_mem()}  stage time left {_fmt_h(max(0.0, time_left(stage)))}")
            status(stage, done=sum(1 for q in jobs if led.ok(_jkey(q))), total=len(jobs), tier=tier, last=key)
        if n_new % (every * 8) == 0:
            for ln in _s4_progress(led, jobs, secs):
                log("   " + ln)
    for ln in _s4_progress(led, jobs, secs):
        log("   " + ln)
    return led, jobs


def stage_S4():
    if stage_done("S4_active"):
        return
    status("S4_active")
    log("S4 v27 order: CIFAR-10 TREMOR/None -> CIFAR-10 other defenses -> ImageNet TREMOR/None -> ImageNet other defenses")
    led, jobs = _run_s4_jobs("S4_active", 3)
    bundle_raw("after_S4")
    mark_done("S4_active", runs=len(led.good()))


def stage_S4x():
    """v27: whatever time S6 leaves goes to more sources. Unfinished runs of tiers 0 to 3 come first,
    then CIFAR-10 comparison columns up to 60 sources, then ImageNet comparison columns up to 20."""
    if stage_done("S4x_extend"):
        return
    status("S4x_extend")
    led, jobs = _run_s4_jobs("S4x_extend", 5)
    bundle_raw("after_S4x")
    mark_done("S4x_extend", runs=len(led.good()))


# ---------------------------------------------------------------- S4b: distilled-surrogate stress-test
# The one evasion the main suite does not cover: the attacker distills a surrogate from the victim and
# steers its OARS noise into the surrogate's margin-null subspace, hoping to escape the keyed sketch
# without paying decision noise. This is the only plausible way to break the coupling of Section 6, so
# we test it head on. Self-contained and wrapped: if anything here fails it only leaves this table empty.
import torch.nn as nn, torch.nn.functional as _Fn


class _SmallCNN(nn.Module):
    """A compact surrogate, a different shape than any victim in the zoo."""
    def __init__(self, nc=10, ch=3):
        super().__init__()
        def blk(a, b):
            return nn.Sequential(nn.Conv2d(a, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(),
                                 nn.Conv2d(b, b, 3, padding=1), nn.BatchNorm2d(b), nn.ReLU(), nn.MaxPool2d(2))
        self.body = nn.Sequential(blk(ch, 48), blk(48, 96), blk(96, 192)); self.head = nn.Linear(192, nc)

    def forward(self, x):
        return self.head(self.body(x).mean(dim=(2, 3)))


def distill_surrogate(ds, vname, budget=20000, epochs=12):
    """Train a surrogate on the victim's hard labels. Cached with resume."""
    f = OUT / "models" / f"surrogate_{ds}_{vname}.pt"
    v = victim_of(ds, vname); nc = 10 if ds == "c10" else 1000
    pool = nat_pool_u8(ds, n=budget)
    X = u8_to_t(pool).to(DEV)
    with torch.no_grad():
        Y = torch.cat([v(X[i:i + 500]).argmax(1) for i in range(0, len(X), 500)])
    sur = _SmallCNN(nc=nc, ch=X.shape[1]).to(DEV)
    if f.exists():
        sur.load_state_dict(torch.load(f, map_location=DEV)); sur.eval()
        with torch.no_grad():
            ag = (torch.cat([sur(X[i:i+500]).argmax(1) for i in range(0, len(X), 500)]) == Y).float().mean().item()
        return sur, ag
    g = torch.Generator().manual_seed(7)
    opt = torch.optim.Adam(sur.parameters(), lr=2e-3, weight_decay=5e-4)
    sch = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs)
    for ep in range(epochs):
        sur.train(); perm = torch.randperm(len(X), generator=g)
        for i in range(0, len(X), 256):
            b = perm[i:i + 256]; xb = X[b]
            if torch.rand(1, generator=g).item() < 0.5:
                xb = torch.flip(xb, dims=[3])
            opt.zero_grad(); loss = _Fn.cross_entropy(sur(xb), Y[b]); loss.backward(); opt.step()
        sch.step()
    sur.eval()
    with torch.no_grad():
        ag = (torch.cat([sur(X[i:i+500]).argmax(1) for i in range(0, len(X), 500)]) == Y).float().mean().item()
    torch.save(sur.state_dict(), f); log(f"    distilled surrogate for {ds}/{vname}: agreement {100*ag:.1f}%")
    return sur, ag


def _margin_grad(sur, x):
    x = x.clone().detach().requires_grad_(True)
    z = sur(x); t2 = z.topk(2, dim=1).values
    (t2[:, 0] - t2[:, 1]).sum().backward()
    return x.grad.detach()


def _steer(sur, pts, raw):
    g = _margin_grad(sur, pts).flatten(1); rf = raw.flatten(1)
    gn = g / (g.norm(dim=1, keepdim=True) + 1e-12)
    return (rf - (rf * gn).sum(1, keepdim=True) * gn).view_as(raw)


class SteerOARS(AdaptiveOracle):
    """Classic OARS (noise of norm sigma on every query), but the noise is steered into the surrogate's
    margin-null subspace. surr=None recovers isotropic OARS, which is the matched baseline."""
    def __init__(self, base, x0, gen, cap, surr=None, tries=4):
        self.surr = surr
        super().__init__(base, x0, gen, cap, tries=tries, smart=False)

    def _noise(self, pts):
        raw = _randn(tuple(pts.shape), self.g).to(DEV)
        if self.surr is not None:
            raw = _steer(self.surr, pts, raw)
        return _unit(raw)

    def ask(self, x):
        x = x.to(DEV)
        if x.dim() == 3:
            x = x[None]
        B = x.shape[0]; out = torch.zeros(B, dtype=torch.bool); pend = torch.arange(B); sig = self.sigma
        for _ in range(self.tries):
            if len(pend) == 0:
                break
            xq = (x[pend] + sig * self._noise(x[pend])).clamp(0, 1)
            a, ok = self.base.ask(xq)
            self.sig_sum += sig * a.shape[0]; self.sig_n += a.shape[0]; self.sig_max = max(self.sig_max, sig)
            pend = pend[:a.shape[0]]
            if ok is None:
                out[pend] = a; pend = pend[:0]; break
            out[pend[ok]] = a[ok]; rej = ~ok; pend = pend[rej]
            if rej.any():
                sig = min(sig * 1.5, self.cap)
        if len(pend):
            out[pend] = torch.rand(len(pend), generator=self.g) < 0.5; self.sigma = min(sig, self.cap)
        else:
            self.sigma = max(self.sigma0, 0.9 * sig)
        return out, None


def surrogate_run(ds, vname, dname, mode, j, seed):
    P = passive_of(ds, vname); hist = slice_sig(benign_sig(ds, vname, "NAT_te"), HIST_N)
    dfn = None if dname == "None" else make_defense(dname, ds, vname, P, hist, quarantine=(dname == "TREMOR"))
    src = attack_sources(ds, vname, PLAN[ds]["nsrc"]); x0, y0 = source_tensor(ds, src, j)
    v = victim_of(ds, vname)
    base = Oracle(v, y0, PLAN[ds]["budget"], x0, defense=dfn)
    g = torch.Generator().manual_seed(seed)
    surr = SURR.get((ds, vname)) if mode == "surrogate" else None
    o = SteerOARS(base, x0, g, cap=4 * PLAN[ds]["eps_l2"], surr=surr)
    t0 = time.time(); run_attack("HSJA", o, x0, seed)
    return dict(best=base.best_adv, succ=bool(base.best_adv <= PLAN[ds]["eps_l2"]),
                rejected=base.rejected, n=base.n, sigma_mean=o.sig_sum / max(1, o.sig_n), secs=time.time() - t0)


SURR = {}


def stage_S4b():
    if stage_done("S4b_surrogate"):
        return
    status("S4b_surrogate")
    (OUT / "surrogate").mkdir(parents=True, exist_ok=True)
    ds = "c10"; vname = PLAN[ds]["main"]
    if not (OUT / f"passive_{ds}_{vname}.json").exists():
        log("S4b: passive results missing, skipping"); return
    try:
        sur, ag = distill_surrogate(ds, vname); SURR[(ds, vname)] = sur
    except Exception as e:
        log(f"S4b distill failed: {e}\n{traceback.format_exc()}", level="ERROR"); return
    led = Ledger(OUT / "surrogate" / "ledger.jsonl")
    N = N_ACTIVE[ds]
    jobs = [(dn, md, j) for j in range(N) for dn in ["None", "Blacklight", "TREMOR"] for md in ["iso", "surrogate"]]
    for (dn, md, j) in jobs:
        key = f"{ds}|{vname}|{dn}|{md}|{j}"
        if led.ok(key):
            continue
        if time_left("S4b_surrogate") < 0:
            log("S4b budget exhausted", level="WARN"); break
        try:
            r = surrogate_run(ds, vname, dn, md, j, seed=stable_seed(key)); r["agree"] = ag
            led.add(key, **r)
        except Exception as e:
            log(f"S4b {key} failed: {e}", level="ERROR")
    rows = list(led.good().values())
    summ = {}
    for dn in ["None", "Blacklight", "TREMOR"]:
        for md in ["iso", "surrogate"]:
            rr = [x for x in rows if x["key"].split("|")[2] == dn and x["key"].split("|")[3] == md]
            if rr:
                summ[f"{dn}|{md}"] = dict(succ=int(sum(v["succ"] for v in rr)), n=len(rr),
                    dist=float(np.median([v["best"] for v in rr])), sigma=float(np.median([v["sigma_mean"] for v in rr])))
    atomic_save_json({"agree": ag, "summary": summ}, OUT / "surrogate" / "result.json")
    log(f"S4b done: surrogate agreement {100*ag:.1f}%, {summ}")
    mark_done("S4b_surrogate")


# ==============================================================================================
# Cell 14. Stage S5: does evasion cost information?
#   (a) frontier: alarm probability of one probe batch against the boundary information it carries
#   (b) decision noise and escape rates of attacker-side transforms at boundary points (kappa table)
#   (c) precision floor of OARS-HSJA against TREMOR as the neighborhood widens (CIFAR main victim)
# ==============================================================================================
FR_DELTAS = [1e-3, 3e-3, 1e-2, 3e-2, 0.1, 0.3, 1.0, 2.0, 4.0]
FR_M = 48


def _short_hsja(o, x0, gen, iters=4):
    """A short HSJA run that returns its last boundary point (used only to find boundary points)."""
    x0 = x0.to(DEV); d = x0.numel(); theta = 1.0 / (d ** 1.5); shp = tuple(x0.shape)
    xi = _init_adv(o, x0, gen)
    if xi is None:
        return None
    xb = _blend_search(o, x0, xi, max(theta, 1e-6)); dist = float((xb - x0).norm())
    out = {}
    try:
        _short_hsja_steps(o, x0, gen, iters, xb, dist, d, theta, shp, out)
    except Budget:
        pass
    return out.get("xb", xb)


def _short_hsja_steps(o, x0, gen, iters, xb, dist, d, theta, shp, out):
    for t in range(1, iters + 1):
        delta = max(math.sqrt(d) * theta * dist, 1e-3); nev = int(min(100 * math.sqrt(t), 1000))
        probes = (xb[None] + delta * _unit(_randn((nev,) + shp, gen))).clamp(0, 1); u = (probes - xb[None]) / delta
        a, _ = o.ask(probes); s = a.float().to(DEV) * 2 - 1; u = u[:s.shape[0]]
        gr = ((s - s.mean()).view(-1, 1, 1, 1) * u).mean(0) if abs(float(s.mean())) < 1 else s.mean() * u.mean(0)
        gr = gr / gr.norm().clamp_min(1e-12); eps = dist / math.sqrt(t)
        while eps > 1e-7:
            xn = (xb + eps * gr).clamp(0, 1)
            if _adv1(o, xn):
                xb = _blend_search(o, x0, xn, max(theta, 1e-6)); break
            eps /= 2
        dist = float((xb - x0).norm()); out["xb"] = xb


def boundary_points(ds, vname, n, seed0):
    """Boundary points of the victim, found from sources that S2 and S4 do not use."""
    v = victim_of(ds, vname); src = attack_sources(ds, vname, PLAN[ds]["nsrc"]); pts = []
    for j in range(n):
        jj = len(src["idx"]) - 1 - j
        x0, y0 = source_tensor(ds, src, jj)
        o = Oracle(v, y0, 4 * PLAN[ds]["budget"] if not SMOKE else 4000, x0)
        try:
            xb = _short_hsja(o, x0, torch.Generator().manual_seed(seed0 + j))
        except Budget:
            xb = None
        if xb is not None:
            pts.append((x0.to(DEV), y0, xb.detach()))
    return pts


def head_direction(v, xb, ya, yb):
    """w = d(l_a - l_b)/d phi at the boundary point, through whatever head the victim has."""
    x = xb[None].clone().requires_grad_(True)
    with torch.enable_grad():
        l, h, _ = v.parts(x)
        m = l[0, ya] - l[0, yb]
        w, = torch.autograd.grad(m, h)
    return w[0].detach()


def input_normal(v, xb, ya, yb):
    x = xb.clone().requires_grad_(True)
    with torch.enable_grad():
        l = v.parts(x[None])[0][0]
        g, = torch.autograd.grad(l[ya] - l[yb], x)
    return g


def pair_evidence(ds, vname, P, X, out):
    """Does one probe batch alone raise an alarm? Evidence counted among the batch itself."""
    sp = spaces_of(ds, vname); d = PLAN[ds]["d"]
    s = F.normalize(sp["phi"](out[1])[:, :d].float(), dim=1); Cv = s @ s.T
    lab = out[0].argmax(1); diff = lab[:, None] != lab[None, :]
    fa = F.normalize(encoders_of(ds)[1](X).float(), dim=1); Ca = fa @ fa.T
    ph = phash_sig(X).to(DEV); Dh = popcount64(ph[:, None] ^ ph[None, :])
    bl = blacklight_sig(X, BL_W[ds]).numpy(); M = len(bl)
    sets = [set(r.tolist()) - {0} for r in bl]
    BLm = np.zeros((M, M), np.int32)
    for i in range(M):
        for j in range(i + 1, M):
            BLm[i, j] = len(sets[i] & sets[j])
    dd = P["dets"]
    ev = {"TREMOR": (((Cv >= dd["TREMOR"]["thr"]) & diff).cpu().numpy(), 5),
          "Victim similarity only": ((Cv >= dd["no label condition"]["thr"]).cpu().numpy(), 1),
          "AdvQDet-style": ((Ca >= dd["AdvQDet-style"]["thr"]).cpu().numpy(), 1),
          "PIHA": ((Dh <= dd["PIHA"]["thr"]).cpu().numpy(), 1),
          "Blacklight": (BLm >= dd["Blacklight"]["thr"], 1)}
    res = {}
    for name, (E, k) in ev.items():
        E = np.triu(E, 1)
        res[name] = float((E.sum(0) >= k).any())       # some query sees at least k earlier witnesses
    return res


def _dim_scale(ds):
    return 1.0 if ds == "c10" else math.sqrt((3 * IM_RES * IM_RES) / 3072.0)


def frontier(ds, vname, P, npts):
    v = victim_of(ds, vname); rows = []; sc = _dim_scale(ds)
    for bi, (x0, y0, xb) in enumerate(boundary_points(ds, vname, npts, 9000)):
        with torch.no_grad():
            lb = v.parts(xb[None])[0][0]
        top2 = torch.topk(lb, 2).indices.tolist(); yb = top2[0] if top2[0] != y0 else top2[1]
        nvec = input_normal(v, xb, yb, y0).flatten(); nvec = nvec / nvec.norm().clamp_min(1e-12)
        for basis in ["iso", "lowfreq"]:
            for dl0 in FR_DELTAS:
                dl = dl0 * sc; g = torch.Generator().manual_seed(bi * 1000 + int(dl0 * 1e4) + (7 if basis == "lowfreq" else 0))
                u = lowfreq_noise(FR_M, tuple(xb.shape), 0.25, g) if basis == "lowfreq" else _randn((FR_M,) + tuple(xb.shape), g)
                X = (xb[None] + dl * _unit(u)).clamp(0, 1); uu = ((X - xb[None]) / dl).flatten(1)
                with torch.no_grad():
                    out = v.parts(X)
                lab = out[0].argmax(1); s = torch.where(lab != y0, 1.0, -1.0)
                gh = ((s - s.mean())[:, None] * uu).mean(0) if abs(float(s.mean())) < 1 else s.mean() * uu.mean(0)
                cosv = float(torch.dot(gh, nvec) / gh.norm().clamp_min(1e-12))
                r = dict(bi=bi, basis=basis, delta=dl0, cos=cosv, frac_adv=float((lab != y0).float().mean()))
                r.update(pair_evidence(ds, vname, P, X, out)); rows.append(r)
        log(f"frontier {ds}: boundary point {bi} done; at delta=0.1 the TREMOR batch alarm is "
            f"{np.mean([r['TREMOR'] for r in rows if r['bi']==bi and r['delta']==0.1]):.2f}")
    return rows


def kappa_rows(ds, vname, P, npts):
    v = victim_of(ds, vname); sc = _dim_scale(ds); rows = []
    enc_sd, enc_adv, adv_net = encoders_of(ds); sur = victim_of(ds, PLAN[ds]["surrogate"][vname])
    sp = spaces_of(ds, vname); d = PLAN[ds]["d"]; dd = P["dets"]

    def noise(sig):
        return lambda X, g: (X + sig * _unit(_randn(tuple(X.shape), g))).clamp(0, 1)

    def jpeg(X, g):
        return u8_to_t(np.stack([jpeg_u8(a, 90) for a in t_to_u8(X)])).to(DEV)

    def enc_blind(X, g):
        return feature_blind(adv_net if adv_net is not None else enc_adv.f, 0.1 * sc, seed=int(torch.randint(0, 10**6, (1,), generator=g)))(X)

    def sur_blind(X, g):
        return feature_blind(lambda z: sur.parts(z)[1], 0.1 * sc, margin_model=sur, seed=int(torch.randint(0, 10**6, (1,), generator=g)))(X)
    TR = [(f"noise L2 {0.03*sc:.3g}", noise(0.03 * sc)), (f"noise L2 {0.1*sc:.3g}", noise(0.1 * sc)),
          (f"noise L2 {0.3*sc:.3g}", noise(0.3 * sc)), ("JPEG q90", jpeg), ("re-render 0.05px", 0.05), ("re-render 0.25px", 0.25),
          ("encoder blinding", enc_blind), ("surrogate blinding", sur_blind)]
    for bi, (x0, y0, xb) in enumerate(boundary_points(ds, vname, npts, 9500)):
        X0 = xb[None].repeat(24, 1, 1, 1)
        with torch.no_grad():
            o0 = v.parts(X0[:1])
        ia, ib = torch.topk(o0[0][0], 2).indices.tolist()
        w = head_direction(v, xb, ia, ib)
        s0 = F.normalize(sp["phi"](o0[1])[:, :d].float(), dim=1); a0 = F.normalize(enc_adv(X0[:1]).float(), dim=1)
        p0 = phash_sig(X0[:1]).to(DEV); b0 = set(blacklight_sig(X0[:1], BL_W[ds])[0].tolist()) - {0}
        for tname, T in TR:
            g = torch.Generator().manual_seed(bi * 77 + len(tname))
            if isinstance(T, float):
                Tr, _ = continuous_rerender(xb, seed=bi, max_shift=T, scale=0.04 * T); Xt = Tr(X0)
            else:
                Xt = T(X0, g)
            with torch.no_grad():
                ot = v.parts(Xt)
            dm = ((ot[0][:, ia] - ot[0][:, ib]) - (o0[0][0, ia] - o0[0][0, ib])).float()
            dphi = (ot[1] - o0[1]).float()
            k2 = float(((dphi @ w) ** 2).mean() / ((w @ w) * (dphi ** 2).sum(1).mean()).clamp_min(1e-12))
            st = F.normalize(sp["phi"](ot[1])[:, :d].float(), dim=1); at = F.normalize(enc_adv(Xt).float(), dim=1)
            pt = phash_sig(Xt).to(DEV); bt = blacklight_sig(Xt, BL_W[ds]).numpy()
            rows.append(dict(bi=bi, t=tname, l2=float((Xt - X0).flatten(1).norm(dim=1).mean()),
                             sigma_m=float(dm.std()), mean_abs_dm=float(dm.abs().mean()), kappa2=k2,
                             flip=float((ot[0].argmax(1) != o0[0].argmax(1)[0]).float().mean()),
                             esc_TREMOR=float((st @ s0.T < dd["TREMOR"]["thr"]).float().mean()),
                             esc_vsim=float((st @ s0.T < dd["no label condition"]["thr"]).float().mean()),
                             esc_adv=float((at @ a0.T < dd["AdvQDet-style"]["thr"]).float().mean()),
                             esc_piha=float((popcount64(pt ^ p0) > dd["PIHA"]["thr"]).float().mean()),
                             esc_bl=float(np.mean([len(b0 & (set(r.tolist()) - {0})) < dd["Blacklight"]["thr"] for r in bt]))))
        log(f"kappa {ds}: boundary point {bi} done")
    return rows


def tremor_fpr_at(ds, vname, rhos):
    """False alarm rate (%) of default TREMOR per look-alike test category at other neighborhood radii."""
    P = passive_of(ds, vname); tau = P["tau_mem"]; cats = ["NAT_te", "REUP_te", "VID_te", "FINE_te", "EXPL_te"]
    st = {c: stat_for("TREMOR", benign_sig(ds, vname, c), 0, ds, tau, ABLATIONS["TREMOR"]) for c in cats}
    return {f"{r:.6f}": {c: float(alarm_of("TREMOR", st[c], r, 5).mean() * 100) for c in cats} for r in rhos}


N_FLOOR = 20 if not SMOKE else 1


def stage_S5():
    if stage_done("S5_coupling"):
        return
    status("S5_coupling")
    for ds in PLAN:
        vname = PLAN[ds]["main"]
        if not (OUT / f"passive_{ds}_{vname}.json").exists():
            continue
        P = passive_of(ds, vname)
        fr_f = OUT / "coupling" / f"frontier_{ds}.json"
        if not fr_f.exists():
            atomic_save_json(frontier(ds, vname, P, (16 if ds == "c10" else 8) if not SMOKE else 1), fr_f)
        kp_f = OUT / "coupling" / f"kappa_{ds}.json"
        if not kp_f.exists():
            atomic_save_json(kappa_rows(ds, vname, P, 12 if not SMOKE else 1), kp_f)
        status("S5_coupling", ds=ds)
    # (c) precision floor on the CIFAR main victim: rho = 1 - width
    ds = "c10"; vname = PLAN[ds]["main"]
    if (OUT / f"passive_{ds}_{vname}.json").exists():
        led = Ledger(OUT / "coupling" / "floor_ledger.jsonl")
        widths = [1e-3, 3e-3, 1e-2, 3e-2, 1e-1]
        ff = OUT / "coupling" / "floor_fpr.json"
        if not ff.exists():
            atomic_save_json(tremor_fpr_at(ds, vname, [1 - w for w in widths]), ff)
        for j in range(N_FLOOR):          # v27: 20 sources (was 10), a few seconds per run on CIFAR-10
            if time_left("S5_coupling") < 0:
                log("S5 budget exhausted during the floor sweep", level="WARN"); break
            for wdt in widths:
                key = f"{ds}|{vname}|{wdt}|{j}"
                if led.ok(key):
                    continue
                try:
                    r = adaptive_run(ds, vname, "TREMOR", "OARS-HSJA", j, seed=stable_seed(key), rho=1 - wdt)
                except Exception as e:
                    log(f"S5 floor run {key} failed: {e}", level="ERROR")
                    r = dict(best=float("inf"), succ=False, rejected=-1, n=0, sigma=0.0, secs=0.0, error=str(e)[:500])
                led.add(key, width=wdt, src=j, **r)
            log(f"floor sweep source {j} done")
    mark_done("S5_coupling")


# ==============================================================================================
# Cell 15. Stage S6: active ablations. OARS-HSJA against each TREMOR variant, with the variant's
# own calibrated threshold from S3. Seeds are paired with the default TREMOR runs of S4 so that
# every row sees the same sources and the same attacker randomness.
# ==============================================================================================
ABL_ACTIVE = ["no label condition", "logits instead of phi", "early layer instead of phi", "pixels instead of phi",
              "public encoder instead of phi", "k=1", "k=3", "k=12", "store every query", "sketch d=16", "sketch d=256",
              "reject only"]
N_ABL = {"c10": 50 if not SMOKE else 1, "in": 30 if not SMOKE else 1}


def stage_S6():
    if stage_done("S6_ablation"):
        return
    status("S6_ablation")
    led = Ledger(OUT / "ablation" / "ledger.jsonl")
    # v27: CIFAR-10 first (cheap), then ImageNet. Inside a dataset the sources go round-robin over the variants.
    jobs = [(ds, var, j) for ds in PLAN if PLAN[ds]["victims"] for j in range(N_ABL[ds]) for var in ABL_ACTIVE]
    log(f"S6: {len(jobs)} ablation runs planned, {sum(led.ok(f'{a}|{b}|{c}') for a, b, c in jobs)} already done")
    secs, n_new = defaultdict(list), 0
    for r in led.good().values():
        if r.get("secs", 0) > 0:
            secs[r["ds"]].append(float(r["secs"]))
    for ds, var, j in jobs:
        key = f"{ds}|{var}|{j}"
        if led.ok(key) or key in _S6_TRIED:
            continue
        if time_left("S6_ablation") < 0:
            log("S6 budget exhausted; the ablation table reports the sources finished so far", level="WARN"); break
        vname = PLAN[ds]["main"]
        if not (OUT / f"passive_{ds}_{vname}.json").exists():
            continue
        P = passive_of(ds, vname)
        if var == "reject only":
            cfg, quar, rho = ABLATIONS["TREMOR"], False, P["dets"]["TREMOR"]["thr"]
        else:
            cfg, quar, rho = ABLATIONS[var], True, P["dets"][var]["thr"]
        seed = stable_seed(f"{ds}|{vname}|TREMOR|OARS-HSJA|{j}")
        prev = led.done.get(key); _S6_TRIED.add(key)
        try:
            r = adaptive_run(ds, vname, "TREMOR", "OARS-HSJA", j, seed=seed, cfg=cfg, quarantine=quar, rho=rho)
        except Exception as e:
            log(f"S6 run {key} failed: {e}\n{traceback.format_exc()}", level="ERROR")
            r = dict(best=float("inf"), succ=False, rejected=-1, n=0, sigma=0.0, secs=0.0, error=str(e)[:500])
        r["attempt"] = (prev.get("attempt", 1) + 1) if prev is not None else 1
        if ds == "in" and DEV.type == "cuda":
            torch.cuda.empty_cache()
        led.add(key, ds=ds, variant=var, src=j, **r)
        n_new += 1
        if "error" not in r:
            secs[ds].append(float(r["secs"]))
        if n_new % (6 if ds == "in" else 24) == 0:
            left = [(a, b, c) for a, b, c in jobs if not led.ok(f"{a}|{b}|{c}")]
            eta = sum(np.median(secs[a]) if secs.get(a) else (60.0 if a == "in" else 3.0) for a, b, c in left)
            log(f"S6 {len(jobs) - len(left)}/{len(jobs)} done, about {_fmt_h(eta)} of runs left  last {key}: "
                f"success={r['succ']} best={r['best']:.4f} ({r['secs']:.0f}s)  {_gpu_mem()}")
            status("S6_ablation", done=len(jobs) - len(left), total=len(jobs), last=key)
    bundle_raw("after_S6")
    mark_done("S6_ablation", runs=len(led.good()))

# v22: 소스 인덱스 j 는 PLAN[ds]["nsrc"] 개의 소스를 가리킨다. 상한이 넘으면 IndexError 가 난다.
for _ds_chk in list(PLAN):
    _need = max(N_ACTIVE_MAIN[_ds_chk], N_ACTIVE_OTHER[_ds_chk], N_EXT_OTHER[_ds_chk], N_ABL[_ds_chk], N_GEN[_ds_chk])
    if PLAN[_ds_chk]["nsrc"] < _need:
        PLAN[_ds_chk]["nsrc"] = _need
        print(f"[v22] {_ds_chk}: nsrc 를 {_need} 로 올림 (소스 인덱스 상한에 맞춤)")
print("[v27] nsrc =", {d: PLAN[d]["nsrc"] for d in PLAN},
      "| MAIN =", N_ACTIVE_MAIN, "| OTHER =", N_ACTIVE_OTHER, "| OTHER after S6 =", N_EXT_OTHER, "| ABL =", N_ABL)


# ==============================================================================================
# Cell 16. Stage S7: cost per ImageNet query on this GPU, in batches of 256, with a global store of
# 10^6 synthetic entries where a detector keeps one. Times are medians of repeated runs.
# ==============================================================================================
def _sync():
    if DEV.type == "cuda":
        torch.cuda.synchronize()


def _timeit(fn, reps=5):
    fn(); _sync(); ts = []
    for _ in range(reps):
        t0 = time.perf_counter(); fn(); _sync(); ts.append(time.perf_counter() - t0)
    return float(np.median(ts))


def stage_S7():
    if stage_done("S7_cost"):
        return
    status("S7_cost")
    ds = "in"; B = 256 if not SMOKE else 16; NS = 10**6 if not SMOKE else 10**4
    vname = PLAN[ds]["main"]; v = victim_of(ds, vname); sp = spaces_of(ds, vname); d = PLAN[ds]["d"]
    enc_sd, enc_adv, _ = encoders_of(ds)
    pools = benign_pools(ds); which, pool = pools["te"]
    X = u8_to_t(fetch_images(ds, which, pool[:B])).to(DEV)
    with torch.no_grad():
        out = v.parts(X)
    g = torch.Generator(device="cpu").manual_seed(5)
    res = {}
    # victim forward pass, for reference
    res["victim"] = _timeit(lambda: v.parts(X)) / B * 1e3
    # TREMOR: sketch of phi and a brute-force witness count over the store
    for n in [10**5, NS]:
        Vs = F.normalize(torch.randn(n, d, generator=g), dim=1).half().to(DEV); Ls = torch.randint(0, 1000, (n,), generator=g).to(DEV)

        def tremor_step():
            s = F.normalize(sp["phi"](out[1])[:, :d].float(), dim=1).half(); y = out[0].argmax(1)
            for c0 in range(0, n, 2 ** 18):
                S = Vs[c0:c0 + 2 ** 18] @ s.T
                ((S >= 0.95) & (Ls[c0:c0 + 2 ** 18, None] != y[None, :])).sum(0)
        res[f"tremor_{n}"] = _timeit(tremor_step) / B * 1e3
        del Vs, Ls
    # AdvQDet-style: public encoder pass and a cosine lookup over the store
    fa = enc_adv(X[:2]); De = fa.shape[1]
    Ve = F.normalize(torch.randn(NS, De, generator=g), dim=1).half().to(DEV)

    def advq_step():
        f = F.normalize(enc_adv(X).float(), dim=1).half()
        for c0 in range(0, NS, 2 ** 18):
            (Ve[c0:c0 + 2 ** 18] @ f.T).max(0)
    res["advqdet"] = _timeit(advq_step) / B * 1e3
    del Ve
    # SD: encoder pass and per-account k-NN over a 1,000-entry buffer
    buf = F.normalize(torch.randn(1000, De, generator=g), dim=1).to(DEV)

    def sd_step():
        f = F.normalize(enc_sd(X).float(), dim=1)
        torch.topk(torch.cdist(f, buf), 50, dim=1, largest=False).values.mean(1)
    res["sd"] = _timeit(sd_step) / B * 1e3
    # PIHA: perceptual hash and a Hamming scan
    Ph = torch.randint(0, 2 ** 62, (NS,), generator=g, dtype=torch.int64).to(DEV)

    def piha_step():
        p = phash_sig(X).to(DEV)
        for c0 in range(0, NS, 2 ** 15):
            popcount64(Ph[c0:c0 + 2 ** 15, None] ^ p[None, :]).min(0)
    res["piha"] = _timeit(piha_step, reps=3) / B * 1e3
    del Ph
    # Blacklight: window hashing on the GPU and table lookups in Python
    tbl = OnlineBlacklight(ds, 25, {"bl": np.zeros((0, BL_TOP), np.int64)})
    for _ in range(2):
        tbl.observe(X, out, np.ones(B, np.int64))
    res["blacklight"] = _timeit(lambda: tbl.observe(X, out, np.ones(B, np.int64)), reps=3) / B * 1e3
    # Lee et al.: salted windows, grouping and the Ljung-Box test
    hist = {"lee": np.zeros((0, LEE[ds]["r"]), np.int64), "pv": np.zeros((0, 20), np.float32), "pi": np.zeros((0, 20), np.int64),
            "lab": np.zeros(0, np.int64)}
    lee = OnlineLee(ds, 1e-3, hist)
    res["lee"] = _timeit(lambda: lee.observe(X, out, np.ones(B, np.int64)), reps=3) / B * 1e3
    # GWAD-style: update features and a histogram classifier per account
    gw = OnlineGWAD(ds, 0.9, None)
    res["gwad"] = _timeit(lambda: gw.observe(X, out, np.arange(B) % 8), reps=3) / B * 1e3
    W = 3 * IM_RES * IM_RES
    res["bytes"] = {"SD": 2 * De, "Blacklight": 8 * BL_TOP, "PIHA": 8, "AdvQDet-style": 2 * De, "GWAD-style": W,
                    "Lee et al.": 8 * LEE[ds]["r"] + 4 * 20, "TREMOR": 2 * d + 8, "TREMOR_c10": 2 * PLAN["c10"]["d"] + 8}
    res["bl_windows"] = W - BL_W[ds] + 1
    res["store"] = NS; res["batch"] = B; res["gpu"] = torch.cuda.get_device_name(0) if DEV.type == "cuda" else "cpu"
    atomic_save_json(res, OUT / "cost.json")
    log("cost per query (ms): " + ", ".join(f"{k}={v:.4f}" for k, v in res.items() if isinstance(v, float)))
    mark_done("S7_cost")


# ==============================================================================================
# Cell 17. Stage S8: tables, numbers and figures for the paper, in the exact file names the LaTeX
# source uses. Copy OUT/paper_artifacts/* over the paper folder and recompile. Everything here is
# recomputed from the result files, so this cell can be re-run at any time (also mid-run).
# ==============================================================================================
import pandas as pd

PA = OUT / "paper_artifacts"
DET_TEX = {"SD": r"SD \cite{chen2020stateful}", "Blacklight": r"Blacklight \cite{li2022blacklight}",
           "PIHA": r"PIHA \cite{choi2023piha}", "AdvQDet-style": r"AdvQDet-style \cite{wang2024advqdet}",
           "GWAD-style": r"GWAD-style \cite{park2025mindthegap}", "Lee et al.": r"Lee et al.\ \cite{softlabel2026}",
           "Margin test": r"Margin test (proximity)", "Label-only": r"Labels per account",
           "TREMOR": r"\sys (ours)"}
DET_ORDER = ["SD", "Blacklight", "PIHA", "AdvQDet-style", "GWAD-style", "Lee et al.", "Margin test", "Label-only", "TREMOR"]
COST_ORDER = ["SD", "Blacklight", "PIHA", "AdvQDet-style", "GWAD-style", "Lee et al.", "TREMOR"]
DEF_SHORT = {"None": "None", "SD": "SD", "Blacklight": "Blacklight", "PIHA": "PIHA", "AdvQDet-style": "AdvQDet",
             "GWAD-style": "GWAD", "Lee et al.": "Lee et al.", "Margin test": "Margin", "Label-only": "Labels", "TREMOR": r"\sys"}
ADAPT_TEX = {"OARS-HSJA": "OARS-HSJA", "OARS-SignOPT": "OARS-Sign-OPT", "OARS-Boundary": "OARS-Boundary",
             "OARS-RayS": "OARS-RayS", "Sybil+interleave": "Sybil and interleaving", "Cover traffic": "Cover traffic",
             "Feature blinding": "Feature blinding", "Continuous re-rendering": "Continuous re-rendering",
             "Border replacement": "Border replacement", "OARS+subspace": "OARS with subspace probing"}
ABL_TEX = {"TREMOR": r"\sys (default)", "no label condition": "no label condition",
           "logits instead of phi": r"logits instead of $\phi$", "early layer instead of phi": r"early layer instead of $\phi$",
           "pixels instead of phi": r"pixels instead of $\phi$", "public encoder instead of phi": r"public encoder instead of $\phi$",
           "k=1": "$k=1$", "k=3": "$k=3$", "k=12": "$k=12$", "store every query": "store every query",
           "sketch d=16": "sketch $d=16$", "sketch d=256": "sketch $d=256$", "reject only": "reject only, no quarantine"}
VIC_TEX = {"resnet20": "ResNet-20", "resnet56": "ResNet-56", "vgg13_bn": "VGG-13", "mobilenetv2_x1_0": "MobileNetV2",
           "resnet50": "ResNet-50", "vit_b_16": "ViT-B/16"}
DS_TEX = {"c10": "CIFAR-10", "in": "ImageNet"}
NUMS = {}


def fnum(v, nd=1, comma=False):
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "--"
    if comma:
        return f"{int(round(v)):,}"
    return f"{v:.{nd}f}"


def marks(vals, lower=True):
    """'b' for the best value (ties share it), 'i' for the second best, '' otherwise."""
    ok = [v for v in vals if v is not None and np.isfinite(v)]
    if not ok:
        return [""] * len(vals)
    u = sorted(set(ok)) if lower else sorted(set(ok), reverse=True)
    best = u[0]; second = u[1] if len(u) > 1 else None
    return ["b" if (v is not None and np.isfinite(v) and v == best) else
            ("i" if (second is not None and v is not None and np.isfinite(v) and v == second) else "") for v in vals]


def deco(s, m):
    return r"\textbf{" + s + "}" if m == "b" else (r"\textit{" + s + "}" if m == "i" else s)


def write_tex(name, body):
    (PA / "tables").mkdir(parents=True, exist_ok=True)
    (PA / "tables" / name).write_text("% Generated by the TREMOR v27 notebook from measured results.\n" + body)


def passive_summary(ds, vname, det):
    P = passive_of(ds, vname); R = P["dets"].get(det)
    if R is None:
        return None
    n = P["n_test"]; f = R["fpr"]
    nr = (f["NAT_te"] * n["NAT_te"] + f["REUP_te"] * n["REUP_te"]) / max(1, n["NAT_te"] + n["REUP_te"])
    runs = [(a, r) for a, r in R["attacks"].items()]
    tot = sum(r["n"] for _, r in runs); det_n = sum(r["dr"] * r["n"] / 100 for _, r in runs)
    qs = [q for _, r in runs for q in r.get("qs", [])]      # first-alarm query of every detected run
    q90 = None
    if qs and tot:
        sq = sorted(qs); need = int(math.ceil(0.9 * tot))
        q90 = float(sq[need - 1]) if need <= len(sq) else None      # None if fewer than 90% of runs are detected
    return dict(nr=nr, vid=f["VID_te"], fine=f["FINE_te"], expl=f["EXPL_te"], opt=f["OPT_te"],
                opt_users=R["users"]["OPT_te"], dr=(100.0 * det_n / tot if tot else None),
                q=(float(np.median(qs)) if qs else None), q90=q90, thr=R["thr"], nruns=tot)


def table_main():
    cols = ["nr", "vid", "fine", "expl", "opt", "dr", "q"]
    S = {}
    for ds in PLAN:      # v18.3: a split run writes the table with the datasets it has
        vname = PLAN[ds]["main"]
        if (OUT / f"passive_{ds}_{vname}.json").exists():
            S[ds] = {d: passive_summary(ds, vname, d) for d in DET_ORDER}
    if not S:
        return None
    M = {}
    for ds in S:
        for c in cols:
            vals = [S[ds][d][c] if S[ds][d] else None for d in DET_ORDER]
            M[(ds, c)] = [""] * len(vals) if c == "opt" else marks(vals, lower=(c not in ("dr",)))
    rows = []
    for i, d in enumerate(DET_ORDER):
        cells = [DET_TEX[d]]
        for k, ds in enumerate(PLAN):
            for c in cols:
                if ds not in S:
                    cells.append(r"\tbd{--}"); continue
                v = S[ds][d][c] if S[ds][d] else None
                s = fnum(v, 0 if c == "q" else 1)
                cells.append(deco(s, M[(ds, c)][i]))
            if k == 0:
                cells.append("")
        rows.append(" & ".join(cells) + r" \\")
    body = r"""\begin{table*}[t]
\caption{Standard attacks and look-alike traffic. False alarm rate (\%) per \bench category, detection rate (DR, \%) over seven attacks, and median queries before the first alarm (Q). All detectors are calibrated on the same benign traffic at 0.5\%. N+R pools \textsc{Nat} and \textsc{Reup}. \textsc{Opt} is a benign boundary search and is not ranked. Best in bold, second in italics.}
\label{tab:main}
\centering
\small
\setlength{\tabcolsep}{3.6pt}
\begin{tabular}{l rrrrr rr c rrrrr rr}
\toprule
 & \multicolumn{7}{c}{CIFAR-10, ResNet-20} & & \multicolumn{7}{c}{ImageNet subset, ResNet-50} \\
\cmidrule(lr){2-8}\cmidrule(lr){10-16}
Detector & N+R & \textsc{Vid} & \textsc{Fine} & \textsc{Expl} & \textsc{Opt} & DR & Q & & N+R & \textsc{Vid} & \textsc{Fine} & \textsc{Expl} & \textsc{Opt} & DR & Q \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_tex("tab_main.tex", body)
    df = pd.DataFrame({(DS_TEX[ds], c): [S[ds][d][c] if S[ds][d] else np.nan for d in DET_ORDER] for ds in S for c in cols},
                      index=DET_ORDER)
    return S, df


def active_table():
    led = Ledger(OUT / "active" / "ledger.jsonl").good()      # v27: failed runs never enter a table
    A = defaultdict(list)
    for r in led.values():
        A[(r["ds"], r["victim"], r["defense"], r["adapt"])].append(bool(r["succ"]))
    # the "None" column for adaptations that do not change the attack comes from the S2 traces
    tl = Ledger(OUT / "traces" / "ledger.jsonl").done
    for ds in PLAN:
        vname = PLAN[ds]["main"]
        for a in ADAPT:
            if a in NONE_RUN:
                continue
            base = BASE_OF[a]; eps = PLAN[ds]["eps_linf"] if ATTACK_NORM[base] == "linf" else PLAN[ds]["eps_l2"]
            A[(ds, vname, "None", a)] = [bool(r["best_adv"] <= eps) for r in tl.values()
                                         if r["ds"] == ds and r["victim"] == vname and r["attack"] == base and r["src"] < N_ACTIVE[ds]]
    return A


def table_adaptive(ds, fname, label, caption, write=True):
    A = active_table(); vname = PLAN[ds]["main"]
    ns = [len(A.get((ds, vname, d, a), [])) for a in ADAPT for d in DEFS]
    if not ns or max(ns) == 0:
        return None
    rows, grid = [], {}
    for a in ADAPT:
        vals = []
        for d in DEFS:
            L = A[(ds, vname, d, a)]
            vals.append(100.0 * np.mean(L) if L else None)
        grid[a] = vals
        mk = [""] + marks(vals[1:], lower=True)
        rows.append(ADAPT_TEX[a] + " & " + " & ".join(deco(fnum(v, 0), m) for v, m in zip(vals, mk)) + r" \\")
    nmin = min(n for n in ns if n > 0); nmax = max(ns)
    ntxt = f"{nmin}" if nmin == nmax else f"{nmin} to {nmax}"     # v27: columns differ in size
    body = (r"""\begin{table*}[t]
\caption{""" + caption.format(n=ntxt) + r"""}
\label{""" + label + r"""}
\centering
\small
\setlength{\tabcolsep}{3.4pt}
\begin{tabular}{l r """ + "r" * (len(DEFS) - 2) + r""" r}
\toprule
Adaptive attack & """ + " & ".join(DEF_SHORT[d] for d in DEFS) + r""" \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table*}
""")
    if write:
        write_tex(fname, body)
    return pd.DataFrame(grid, index=DEFS).T


def table_ablation():
    abl = Ledger(OUT / "ablation" / "ledger.jsonl").good(); A = active_table(); ns_abl = []
    rows, recs = [], {}
    for var in ["TREMOR"] + ABL_ACTIVE:
        cells = [ABL_TEX[var]]
        for ds in PLAN:
            vname = PLAN[ds]["main"]
            pv = "TREMOR" if var == "reject only" else var
            s = passive_summary(ds, vname, pv) if (OUT / f"passive_{ds}_{vname}.json").exists() else None
            fpr = None if s is None else (s["vid"] + s["fine"]) / 2
            if var == "TREMOR":
                L = [r["succ"] for r in Ledger(OUT / "active" / "ledger.jsonl").good().values()
                     if r["ds"] == ds and r["victim"] == vname and r["defense"] == "TREMOR" and r["adapt"] == "OARS-HSJA" and r["src"] < N_ABL[ds]]
            else:
                L = [r["succ"] for r in abl.values() if r["ds"] == ds and r["variant"] == var]
            asr = 100.0 * np.mean(L) if L else None
            if L:
                ns_abl.append(len(L))
            cells += [fnum(fpr), fnum(None if s is None else s["dr"]), fnum(asr, 0)]
            recs[(var, ds)] = (fpr, None if s is None else s["dr"], asr)
        rows.append(" & ".join(cells) + r" \\")
    body = r"""\begin{table}[t]
\caption{Ablations on CIFAR-10 and ImageNet. FPR is the mean over \textsc{Vid} and \textsc{Fine} (\%). DR is the detection rate on the seven standard attacks (\%). ASR is the success of OARS-HSJA under rejection (\%) over """ + (f"{min(ns_abl)}" if ns_abl and min(ns_abl) == max(ns_abl) else (f"{min(ns_abl)} to {max(ns_abl)}" if ns_abl else "--")) + r""" sources per cell. One change per row.}
\label{tab:ablation}
\centering
\small
\setlength{\tabcolsep}{3.0pt}
\begin{tabular}{l rrr rrr}
\toprule
 & \multicolumn{3}{c}{CIFAR-10} & \multicolumn{3}{c}{ImageNet} \\
\cmidrule(lr){2-4}\cmidrule(lr){5-7}
Variant & FPR & DR & ASR & FPR & DR & ASR \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("tab_ablation.tex", body)
    return pd.DataFrame({f"{DS_TEX[ds]} {m}": [recs[(v, ds)][i] for v in ["TREMOR"] + ABL_ACTIVE]
                         for ds in PLAN for i, m in enumerate(["FPR", "DR", "ASR"])}, index=["TREMOR"] + ABL_ACTIVE)


def table_generality():
    A = active_table(); rows, recs = [], []
    for ds in PLAN:
        for vname in PLAN[ds]["victims"]:
            if not (OUT / f"passive_{ds}_{vname}.json").exists():
                continue
            s = passive_summary(ds, vname, "TREMOR")
            L = A[(ds, vname, "TREMOR", "OARS-HSJA")]      # v27: every finished run (was the first 5 for other victims)
            asr = 100.0 * np.mean(L) if L else None
            fpr = (s["vid"] + s["fine"]) / 2
            rows.append(f"{DS_TEX[ds]} & {VIC_TEX[vname]} & {fnum(fpr)} & {fnum(s['dr'])} & {fnum(asr, 0)} & {len(L)} & {fnum(1 - s['thr'], 3)} " + r"\\")
            recs.append(dict(data=DS_TEX[ds], victim=VIC_TEX[vname], FPR=fpr, DR=s["dr"], ASR=asr, n=len(L), width=1 - s["thr"]))
    if not rows:
        return None
    body = r"""\begin{table}[t]
\caption{\sys across victims. FPR is the mean over \textsc{Vid} and \textsc{Fine} (\%), DR the detection rate over the seven standard attacks (\%), ASR the success of OARS-HSJA under rejection and quarantine (\%) over $n$ sources, and $1-\rho$ the calibrated neighborhood width.}
\label{tab:generality}
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{ll rrrrr}
\toprule
Data & Victim & FPR & DR & ASR & $n$ & $1-\rho$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("tab_generality.tex", body)
    return pd.DataFrame(recs)


def table_bench():
    """LOOKALIKE statistics on the main victims: users, queries and witness rates per test category."""
    cats = [("NAT_te", r"\textsc{Nat}"), ("REUP_te", r"\textsc{Reup}"), ("VID_te", r"\textsc{Vid}"), ("FINE_te", r"\textsc{Fine}"),
            ("EXPL_te", r"\textsc{Expl}"), ("OPT_te", r"\textsc{Opt}")]
    rec = {}; have = []
    for ds in PLAN:      # v18.3: works with one dataset and exports bench_<ds>.json for the merge
        vname = PLAN[ds]["main"]
        if not (OUT / f"passive_{ds}_{vname}.json").exists():
            continue
        have.append(ds)
        P = passive_of(ds, vname); rho = P["dets"]["TREMOR"]["thr"]; tau = P["tau_mem"]
        for c, _ in cats:
            sg = benign_sig(ds, vname, c); st = stat_for("TREMOR", sg, 0, ds, tau, ABLATIONS["TREMOR"])
            w = (st >= rho).sum(1); nu = len(set(sg["acct"].tolist()))
            rec[(ds, c)] = (nu, len(w), 100 * np.mean(w >= 1), 100 * np.mean(w >= 5))
        atomic_save_json({c: dict(users=rec[(ds, c)][0], queries=rec[(ds, c)][1], w1=rec[(ds, c)][2], w5=rec[(ds, c)][3])
                          for c, _ in cats}, OUT / f"bench_{ds}.json")
    if not have:
        return None
    rows = []
    for c, name in cats:
        cells = [name]
        for ds in PLAN:
            if ds not in have:
                cells += [r"\tbd{--}"] * 4; continue
            nu, nq, w1, w5 = rec[(ds, c)]
            cells += [f"{nu:,}", f"{nq:,}", f"{w1:.1f}", f"{w5:.1f}"]
        rows.append(" & ".join(cells) + r" \\")
    body = r"""\begin{table}[t]
\caption{\bench test splits on the main victims. Users, queries, and the share of queries with at least one and at least five witnesses at the calibrated radius of \sys (\%).}
\label{tab:bench}
\centering
\small
\setlength{\tabcolsep}{2.6pt}
\begin{tabular}{l rrrr rrrr}
\toprule
 & \multicolumn{4}{c}{CIFAR-10} & \multicolumn{4}{c}{ImageNet} \\
\cmidrule(lr){2-5}\cmidrule(lr){6-9}
Category & Users & Queries & $\ge1$ & $\ge5$ & Users & Queries & $\ge1$ & $\ge5$ \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
"""
    write_tex("tab_bench.tex", body)
    return pd.DataFrame({f"{DS_TEX[ds]} {m}": [rec[(ds, c)][i] for c, _ in cats] for ds in have
                         for i, m in enumerate(["users", "queries", ">=1 witness %", ">=5 witnesses %"])}, index=[c for c, _ in cats])


def table_cost():
    f = OUT / "cost.json"
    if not f.exists():
        return None
    c = json.load(open(f)); NS = c["store"]
    tm = {"SD": c["sd"], "Blacklight": c["blacklight"], "PIHA": c["piha"], "AdvQDet-style": c["advqdet"],
          "GWAD-style": c["gwad"], "Lee et al.": c["lee"], "TREMOR": c[f"tremor_{NS}"]}
    extra = {"SD": 1, "Blacklight": 0, "PIHA": 0, "AdvQDet-style": 1, "GWAD-style": 0, "Lee et al.": 0, "TREMOR": 0}
    rows = [f"{d if d != 'TREMOR' else chr(92) + 'sys'} & {extra[d]} & {tm[d]:.2f} & {c['bytes'][d]:,} " + r"\\" for d in COST_ORDER]
    gpu = c.get("gpu", "GPU").replace("NVIDIA GeForce ", "")
    body = (r"""\begin{table}[t]
\caption{Cost per ImageNet query on one """ + gpu + r""" with a store of $10^6$ entries, in batches of 256. Extra forward passes are networks run in addition to the victim.}
\label{tab:cost}
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{l rrr}
\toprule
Detector & Extra passes & Time (ms) & Bytes per entry \\
\midrule
""" + "\n".join(rows) + r"""
\bottomrule
\end{tabular}
\end{table}
""")
    write_tex("tab_cost.tex", body)
    return pd.DataFrame({"extra passes": extra, "ms per query": tm, "bytes per entry": {d: c["bytes"][d] for d in COST_ORDER}})


def table_kappa_gpu():
    blocks, dfs = [], []
    for ds in PLAN:
        f = OUT / "coupling" / f"kappa_{ds}.json"
        if not f.exists():
            continue
        R = pd.DataFrame(json.load(open(f)))
        g = R.groupby("t", sort=False).mean(numeric_only=True)
        lines = [r"\multicolumn{10}{l}{\textit{" + DS_TEX[ds] + r"}} \\"]
        for t, r in g.iterrows():
            lines.append(f"{t} & {r['l2']:.2f} & {r['mean_abs_dm']:.2f} & {r['kappa2']:.2f} & {100*r['flip']:.0f} & "
                         f"{100*r['esc_bl']:.0f} & {100*r['esc_piha']:.0f} & {100*r['esc_adv']:.0f} & {100*r['esc_vsim']:.0f} & {100*r['esc_TREMOR']:.0f} " + r"\\")
        blocks.append("\n".join(lines)); g["data"] = DS_TEX[ds]; dfs.append(g)
    if not blocks:
        return None
    body = r"""\begin{table*}[t]
\caption{Decision noise of evasion transforms at boundary points of the GPU victims. $L_2$ is the input change, $|\Delta m|$ the mean change of the top-two logit margin, $\kappa^2$ the decision fraction of the feature change, Flip the share of copies whose label changes (\%), and the last five columns the share of copies that leave each detector's calibrated neighborhood of the original (\%).}
\label{tab:kappa-gpu}
\centering
\small
\setlength{\tabcolsep}{4pt}
\begin{tabular}{l rrrr rrrrr}
\toprule
Transform & $L_2$ & $|\Delta m|$ & $\kappa^2$ & Flip & Blacklight & PIHA & AdvQDet & Victim sim. & \sys \\
\midrule
""" + "\n\\midrule\n".join(blocks) + r"""
\bottomrule
\end{tabular}
\end{table*}
"""
    write_tex("tab_kappa_gpu.tex", body)
    return pd.concat(dfs)


def fig_floor():
    led = Ledger(OUT / "coupling" / "floor_ledger.jsonl").good()
    if not led:
        return None
    ds = "c10"; vname = PLAN[ds]["main"]
    W = sorted({r["width"] for r in led.values()})
    med = [np.median([r["best"] for r in led.values() if r["width"] == w]) for w in W]
    q1 = [np.percentile([r["best"] for r in led.values() if r["width"] == w], 25) for w in W]
    q3 = [np.percentile([r["best"] for r in led.values() if r["width"] == w], 75) for w in W]
    ref = [r["best_adv"] for r in Ledger(OUT / "traces" / "ledger.jsonl").done.values()
           if r["ds"] == ds and r["victim"] == vname and r["attack"] == "HSJA"]
    fpr = json.load(open(OUT / "coupling" / "floor_fpr.json")) if (OUT / "coupling" / "floor_fpr.json").exists() else {}
    fmax = [max(fpr.get(f"{1-w:.6f}", {"x": np.nan}).values()) for w in W]
    fig, ax = plt.subplots(figsize=(3.4, 2.3))
    ax.fill_between(W, q1, q3, color="#2b6cb0", alpha=0.15, lw=0)
    ax.plot(W, med, "o-", color="#2b6cb0", label="OARS-HSJA vs TREMOR (median)")
    if ref:
        ax.axhline(np.median(ref), color="k", ls=":", lw=1, label="HSJA, no defense")
    ax.axhline(PLAN[ds]["eps_l2"], color="#c53030", ls="--", lw=0.8, label="success threshold")
    ax.set_xscale("log"); ax.set_yscale("log"); ax.set_xlabel(r"neighborhood width $1-\rho$"); ax.set_ylabel(r"$L_2$ distance reached")
    ax2 = ax.twinx(); ax2.plot(W, fmax, "s--", color="#718096", ms=3, lw=0.8, label="max look-alike FPR")
    ax2.set_ylabel("FPR (%)", color="#4a5568")
    h1, l1 = ax.get_legend_handles_labels(); h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=6, loc="upper left", frameon=False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(PA / "figures" / f"fig_floor.{ext}", dpi=200)
    plt.close(fig)
    NUMS["c10.floor.lo"] = fnum(med[0], 2); NUMS["c10.floor.hi"] = fnum(med[-1], 2)
    NUMS["c10.floor.rholo"] = r"$10^{" + str(int(round(np.log10(W[0])))) + "}$"
    NUMS["c10.floor.rhohi"] = r"$10^{" + str(int(round(np.log10(W[-1])))) + "}$"
    if fpr:
        NUMS["c10.floor.fprlo"] = fnum(fmax[0]); NUMS["c10.floor.fprhi"] = fnum(fmax[-1])
    return PA / "figures" / "fig_floor.png"


def fig_frontier_gpu():
    have = [ds for ds in PLAN if (OUT / "coupling" / f"frontier_{ds}.json").exists()]
    if not have:
        return None
    fig, axes = plt.subplots(1, len(have), figsize=(3.4 * len(have), 2.4), squeeze=False)
    cols = {"Blacklight": "#dd6b20", "PIHA": "#805ad5", "AdvQDet-style": "#38a169", "Victim similarity only": "#718096", "TREMOR": "#2b6cb0"}
    for ax, ds in zip(axes[0], have):
        R = pd.DataFrame(json.load(open(OUT / "coupling" / f"frontier_{ds}.json")))
        R = R[R["basis"] == "iso"]; g = R.groupby("delta").mean(numeric_only=True)
        info = g["cos"] / max(g["cos"].max(), 1e-9)
        for k, c in cols.items():
            ax.plot(info, g[k], "o-", ms=3, color=c, label=k)
        ax.set_xlabel("boundary information (cosine / peak)"); ax.set_ylabel("batch alarm probability")
        ax.set_title(DS_TEX[ds], fontsize=9); ax.set_xlim(-0.05, 1.05); ax.set_ylim(-0.05, 1.05)
    axes[0][0].legend(fontsize=6, frameon=False)
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(PA / "figures" / f"fig_frontier_gpu.{ext}", dpi=200)
    plt.close(fig)
    return PA / "figures" / "fig_frontier_gpu.png"


def evidence_axes(ds, ax_sim, ax_wit, legend=True):
    """Similarity evidence (largest cosine to any earlier query) and witness evidence (fifth largest
    cosine among earlier queries with a different label) for benign categories and HSJA queries."""
    vname = PLAN[ds]["main"]; P = passive_of(ds, vname); tau = P["tau_mem"]
    bins = np.linspace(-1, 1, 81)
    for cat, col in [("NAT_te", "#a0aec0"), ("REUP_te", "#dd6b20"), ("VID_te", "#38a169"), ("FINE_te", "#805ad5")]:
        s_ = benign_sig(ds, vname, cat)
        a = stat_for("TREMOR", s_, 0, ds, tau, ABLATIONS["no label condition"])[:, 0]
        b = stat_for("TREMOR", s_, 0, ds, tau, ABLATIONS["TREMOR"])[:, 4]
        ax_sim.hist(np.clip(a, -1, 1), bins, histtype="step", density=True, color=col, label=cat.split("_")[0])
        ax_wit.hist(np.clip(b, -1, 1), bins, histtype="step", density=True, color=col, label=cat.split("_")[0])
    hist = slice_sig(benign_sig(ds, vname, "NAT_te"), HIST_N); A, B = [], []
    for f in [p for p in sorted(glob.glob(str(OUT / "traces" / f"{ds}_{vname}_HSJA_*.npz"))) if ".tmp" not in p]:   # v27: all runs
        full = concat_sig(hist, load_sigs(f))
        A.append(stat_for("TREMOR", full, HIST_N, ds, tau, ABLATIONS["no label condition"])[:, 0])
        B.append(stat_for("TREMOR", full, HIST_N, ds, tau, ABLATIONS["TREMOR"])[:, 4])
    if A:
        ax_sim.hist(np.clip(np.concatenate(A), -1, 1), bins, histtype="step", density=True, color="#c53030", lw=1.4, label="HSJA")
        ax_wit.hist(np.clip(np.concatenate(B), -1, 1), bins, histtype="step", density=True, color="#c53030", lw=1.4, label="HSJA")
    ax_sim.axvline(P["dets"]["no label condition"]["thr"], color="k", ls=":", lw=0.8)
    ax_wit.axvline(P["dets"]["TREMOR"]["thr"], color="k", ls=":", lw=0.8)
    for ax in (ax_sim, ax_wit):
        ax.set_yscale("log")
    ax_sim.set_ylabel(DS_TEX[ds] + "\ndensity")
    if legend:
        ax_sim.legend(fontsize=6, frameon=False, loc="upper left")


def fig_evidence_gpu():
    have = [ds for ds in PLAN if (OUT / f"passive_{ds}_{PLAN[ds]['main']}.json").exists()]
    if not have:
        return None
    fig, axes = plt.subplots(len(have), 2, figsize=(7.0, 2.0 * len(have)), squeeze=False)
    for r, ds in enumerate(have):
        evidence_axes(ds, axes[r][0], axes[r][1], legend=(r == 0))
    axes[-1][0].set_xlabel("largest cosine to an earlier query")
    axes[-1][1].set_xlabel("5th largest cosine among earlier queries with a different label")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(PA / "figures" / f"fig_evidence_gpu.{ext}", dpi=200)
    plt.close(fig)
    return PA / "figures" / "fig_evidence_gpu.png"


def fig_qdet():
    have = [ds for ds in PLAN if (OUT / f"passive_{ds}_{PLAN[ds]['main']}.json").exists()]
    if not have:
        return None
    cols = {"SD": "#718096", "Blacklight": "#dd6b20", "PIHA": "#805ad5", "AdvQDet-style": "#38a169",
            "GWAD-style": "#d69e2e", "Lee et al.": "#319795", "Margin test": "#c05621", "Label-only": "#97266d",
            "TREMOR": "#2b6cb0"}
    fig, axes = plt.subplots(1, len(have), figsize=(3.4 * len(have), 2.3), squeeze=False)
    for ax, ds in zip(axes[0], have):
        P = passive_of(ds, PLAN[ds]["main"])
        for d in DET_ORDER:
            R = P["dets"].get(d)
            if R is None:
                continue
            qs = sorted(q for r in R["attacks"].values() for q in r.get("qs", []))
            n = sum(r["n"] for r in R["attacks"].values())
            if n == 0:
                continue
            x = np.array(qs if qs else [PLAN[ds]["budget"]]); y = np.arange(1, len(x) + 1) / n
            ax.step(x, y if qs else [0], where="post", color=cols[d], lw=1.6 if d == "TREMOR" else 0.9, label=d)
        ax.set_xscale("log"); ax.set_xlim(1, PLAN[ds]["budget"]); ax.set_ylim(0, 1.02)
        ax.set_xlabel("queries before the first alarm"); ax.set_title(DS_TEX[ds], fontsize=9)
    axes[0][0].set_ylabel("share of attack runs detected"); axes[0][0].legend(fontsize=6, frameon=False, loc="upper left")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(PA / "figures" / f"fig_qdet.{ext}", dpi=200)
    plt.close(fig)
    return PA / "figures" / "fig_qdet.png"


def fig_progress():
    """Overview for the notebook only: ASR heatmap for the CIFAR-10 adaptive table."""
    df = table_adaptive("c10", "tab_adaptive.tex", "tab:adaptive", "", write=False)
    if df is None:
        return None
    fig, ax = plt.subplots(figsize=(7, 3.6))
    im = ax.imshow(df.values.astype(float), cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(df.columns))); ax.set_xticklabels(df.columns, rotation=30, ha="right", fontsize=7)
    ax.set_yticks(range(len(df.index))); ax.set_yticklabels(df.index, fontsize=7)
    for i in range(df.shape[0]):
        for j in range(df.shape[1]):
            v = df.values[i, j]
            ax.text(j, i, "-" if v is None or not np.isfinite(float(v)) else f"{float(v):.0f}", ha="center", va="center", fontsize=6)
    fig.colorbar(im, ax=ax, label="attack success (%)"); ax.set_title("CIFAR-10 adaptive attacks (lower is better)", fontsize=9)
    fig.tight_layout(); fig.savefig(OUT / "figures" / "progress_adaptive.png", dpi=150); plt.close(fig)
    return OUT / "figures" / "progress_adaptive.png"


CHAN_CATS = [("NAT_te", "Nat", "#718096"), ("REUP_te", "Reup", "#3182ce"), ("VID_te", "Vid", "#38a169"),
             ("FINE_te", "Fine", "#d69e2e"), ("EXPL_te", "Expl", "#805ad5")]


def channel_curves(ds):
    """Evidence per alarm, log2(attack firing rate / benign firing rate), of the similarity test (an
    earlier query inside the neighborhood) and of the change test (an earlier query inside the
    neighborhood with a different label) at the same width, per LOOKALIKE category, against HSJA and
    Boundary Attack queries. With no benign alarm, half an alarm is counted (a lower bound)."""
    f = OUT / f"channels_{ds}.json"
    if f.exists():
        return json.load(open(f))
    vname = PLAN[ds]["main"]
    if not (OUT / f"passive_{ds}_{vname}.json").exists():
        return None
    P = passive_of(ds, vname); rho = float(P["dets"]["TREMOR"]["thr"])
    sim_cfg = dict(space="phi", label=False, mem=False, k=1); chg_cfg = dict(space="phi", label=True, mem=False, k=1)
    B = {}
    for c, _, _ in CHAN_CATS:
        sg = benign_sig(ds, vname, c)
        B[c] = (stat_for("TREMOR", sg, 0, ds, None, sim_cfg)[:, 0], stat_for("TREMOR", sg, 0, ds, None, chg_cfg)[:, 0])
    hist = slice_sig(benign_sig(ds, vname, "NAT_te"), HIST_N); AS, AW = [], []
    for a in ["HSJA", "Boundary"]:
        for fp in [p for p in sorted(glob.glob(str(OUT / "traces" / f"{ds}_{vname}_{a}_*.npz"))) if ".tmp" not in p]:   # v27: all runs
            full = concat_sig(hist, load_sigs(fp))
            AS.append(stat_for("TREMOR", full, HIST_N, ds, None, sim_cfg)[:, 0])
            AW.append(stat_for("TREMOR", full, HIST_N, ds, None, chg_cfg)[:, 0])
    if not AS:
        return None
    aS, aW = np.concatenate(AS), np.concatenate(AW)
    widths = np.logspace(-6, -0.3, 40).tolist() + [1 - rho]
    res = {"rho": rho, "width": widths, "S": {}, "W": {}}
    for c, lab, _ in CHAN_CATS:
        bS, bW = B[c]; n = len(bS); res["S"][lab] = []; res["W"][lab] = []
        for w in widths:
            th = 1 - w
            ts, tw = max(float((aS >= th).mean()), 1e-9), max(float((aW >= th).mean()), 1e-9)
            res["S"][lab].append(math.log2(ts / (max(int((bS >= th).sum()), 0.5) / n)))
            res["W"][lab].append(math.log2(tw / (max(int((bW >= th).sum()), 0.5) / n)))
    s_ = aS >= rho; w_ = aW >= rho
    res["attack_W_given_S"] = float(w_[s_].mean()) if s_.any() else float("nan")
    res["price_bits"] = float(math.log2(1 / max(res["attack_W_given_S"], 1e-9)))
    atomic_save_json(res, f)
    return res


def fig_channels_gpu():
    have = [(ds, channel_curves(ds)) for ds in PLAN]
    have = [(ds, r) for ds, r in have if r is not None]
    if not have:
        return None
    fig, axes = plt.subplots(1, len(have), figsize=(3.5 * len(have), 2.3), squeeze=False)
    for ax, (ds, r) in zip(axes[0], have):
        W = np.array(r["width"][:-1])
        for _, lab, col in CHAN_CATS:
            ax.plot(W, r["W"][lab][:-1], color=col, lw=1.2, label=lab)
            ax.plot(W, r["S"][lab][:-1], color=col, lw=0.9, ls="--")
        ax.axvline(1 - r["rho"], color="k", lw=0.6, ls=":")
        ax.set_xscale("log"); ax.set_xlabel(r"neighborhood width $1-\rho$"); ax.set_title(DS_TEX[ds], fontsize=8)
        k = len(r["width"]) - 1
        bs = [r["S"][lab][k] for _, lab, _ in CHAN_CATS]; bw = [r["W"][lab][k] for _, lab, _ in CHAN_CATS]
        NUMS[f"{ds}.chan.simlo"] = fnum(min(bs)); NUMS[f"{ds}.chan.simhi"] = fnum(max(bs))
        NUMS[f"{ds}.chan.chlo"] = fnum(min(bw)); NUMS[f"{ds}.chan.chhi"] = fnum(max(bw))
        NUMS[f"{ds}.chan.wgs"] = fnum(100 * r["attack_W_given_S"]); NUMS[f"{ds}.chan.price"] = f"{r['price_bits']:.3f}"
    axes[0][0].set_ylabel("evidence per alarm (bits)")
    axes[0][0].plot([], [], color="k", lw=1.2, label="label change"); axes[0][0].plot([], [], color="k", lw=0.9, ls="--", label="similarity")
    axes[0][0].legend(fontsize=5.5, frameon=False, ncol=2, loc="lower left")
    fig.tight_layout()
    for ext in ["pdf", "png"]:
        fig.savefig(PA / "figures" / f"fig_channels_gpu.{ext}", dpi=200)
    plt.close(fig)
    return PA / "figures" / "fig_channels_gpu.png"


def write_numbers(S):
    # sources actually finished on the main victims
    tl = Ledger(OUT / "traces" / "ledger.jsonl").done
    for ds in PLAN:
        vname = PLAN[ds]["main"]
        per = Counter(r["attack"] for r in tl.values() if r["ds"] == ds and r["victim"] == vname)
        if per:
            NUMS[f"{ds}.nsrc"] = str(min(per.values()))
    if S:
        for ds in list(S):
            t = S[ds].get("TREMOR")
            if not t:
                continue
            NUMS[f"{ds}.tremor.dr"] = fnum(t["dr"], 0) if (t["dr"] is not None and t["dr"] >= 99.95) else fnum(t["dr"])
            NUMS[f"{ds}.tremor.qdet"] = fnum(t["q"], 0)
            if t.get("q90") is not None:
                NUMS[f"{ds}.tremor.q90"] = fnum(t["q90"], 0)
        _sd = [ds for ds in S if S[ds].get("TREMOR")]
        if "c10" in S and S["c10"].get("TREMOR"):
            mx = max(max(S[ds]["TREMOR"][c] for c in ["nr", "vid", "fine", "expl"]) for ds in _sd)
            NUMS["c10.tremor.fprmax"] = fnum(math.floor(mx * 10 + 1e-9) / 10 + 0.1)
            NUMS["c10.piha.vid"] = fnum(max(S[ds][d]["vid"] for ds in _sd for d in ["Blacklight", "PIHA"]))
            NUMS["c10.tremor.opt.users"] = fnum(S["c10"]["TREMOR"]["opt_users"], 0)
    for ds in PLAN:
        nn_ = [len(v) for k, v in active_table().items() if k[0] == ds and k[1] == PLAN[ds]["main"] and k[2] != "None"]
        if nn_:
            NUMS[f"{ds}.nsrc.active"] = str(min(n for n in nn_ if n > 0)) if any(nn_) else "0"
    A = active_table(); L = A.get(("c10", PLAN["c10"]["main"], "TREMOR", "OARS-HSJA"), [])
    for ds in PLAN:      # v27: source counts behind the claim columns and the comparison columns
        vm = PLAN[ds]["main"]
        nt = [len(v) for k, v in A.items() if k[0] == ds and k[1] == vm and k[2] == "TREMOR"]
        no = [len(v) for k, v in A.items() if k[0] == ds and k[1] == vm and k[2] not in ("TREMOR", "None")]
        if nt:
            NUMS[f"{ds}.nsrc.tremor"] = str(min(nt))
        if no:
            NUMS[f"{ds}.nsrc.other"] = str(min(no))
    if L:
        NUMS["c10.adapt.oars.hsja.tremor"] = fnum(100 * np.mean(L), 0)
    for d, key in [("Label-only", "labels"), ("Margin test", "margin")]:
        for a, ak in [("OARS-HSJA", "oars"), ("Sybil+interleave", "sybil"), ("Feature blinding", "blind")]:
            L = A.get(("c10", PLAN["c10"]["main"], d, a), [])
            if L:
                NUMS[f"c10.adapt.{ak}.{key}"] = fnum(100 * np.mean(L), 0)
    if S:
        for ds in S:     # v18.3: only the datasets this run has
            for d, key in [("Label-only", "labels"), ("Margin test", "margin")]:
                t = S[ds].get(d)
                if t:
                    NUMS[f"{ds}.{key}.dr"] = fnum(t["dr"], 0); NUMS[f"{ds}.{key}.expl"] = fnum(t["expl"])
                    NUMS[f"{ds}.{key}.fine"] = fnum(t["fine"]); NUMS[f"{ds}.{key}.vid"] = fnum(t["vid"])
    # noise that OARS-HSJA had to add against each defense (median over sources of the mean query noise)
    led = Ledger(OUT / "active" / "ledger.jsonl").good()
    for d, key in [("TREMOR", "tremor"), ("Blacklight", "bl"), ("AdvQDet-style", "advq")]:
        v = [r.get("sigma_mean", np.nan) for r in led.values() if r["ds"] == "c10" and r["defense"] == d
             and r["adapt"] == "OARS-HSJA" and r["victim"] == PLAN["c10"]["main"]]
        v = [x for x in v if x == x]
        if v:
            NUMS[f"c10.oars.sigma.{key}"] = f"{np.median(v):.2f}"
    c = json.load(open(OUT / "cost.json")) if (OUT / "cost.json").exists() else None
    if c:
        NUMS["cost.lookup.1m"] = f"{c['tremor_' + str(c['store'])]:.2f}"
        NUMS["cost.lookup.100k"] = f"{c['tremor_100000']:.2f}" if "tremor_100000" in c else "--"
        NUMS["cost.advqdet"] = f"{c['advqdet']:.1f}"; NUMS["cost.bl.windows"] = f"{c['bl_windows']:,}"
    for ds in PLAN:
        vname = PLAN[ds]["main"]
        for cat, key in [("NAT_te", "nat"), ("REUP_te", "reup"), ("VID_te", "vid"), ("FINE_te", "fine"), ("EXPL_te", "expl"), ("OPT_te", "opt")]:
            f = OUT / "benign" / f"{ds}_{vname}_{cat}.npz"
            if f.exists():
                NUMS[f"{ds}.bench.{key}"] = f"{len(np.load(f)['lab']):,}"
    lines = ["% Generated by the TREMOR v27 notebook. Each line replaces one blue placeholder of the paper."]
    for k in sorted(NUMS):
        lines.append(r"\expandafter\def\csname gpu@" + k + r"\endcsname{" + NUMS[k] + "}")
    (PA / "gpu2_numbers.tex").write_text("\n".join(lines) + "\n")
    log(f"wrote {len(NUMS)} numbers to gpu2_numbers.tex")


def stage_S8(final=True):
    status("S8_report")
    (PA / "figures").mkdir(parents=True, exist_ok=True)
    out = table_main()
    S = None
    if out is not None:
        S, df = out
        log("Table main (FPR %, DR %, Q):"); print(df.round(2).to_string())
    for ds, fn, lab, cap in [("c10", "tab_adaptive.tex", "tab:adaptive",
                              r"Adaptive attacks on CIFAR-10 (ResNet-20, 5,000 queries, {n} sources). Attack success rate (\%) at $L_2 \le 0.5$ ($L_\infty \le 8/255$ for RayS-based rows) when each defense rejects flagged queries. \sys also quarantines. The base attack is HSJA unless noted. For border replacement, distances count only the center that the attack controls. Lower is better. Best in bold, second in italics."),
                             ("in", "tab_imagenet_adaptive.tex", "tab:imagenet-adaptive",
                              r"Adaptive attacks on the ImageNet subset (ResNet-50, 10,000 queries, {n} sources). Attack success rate (\%) at $L_2 \le 10$ ($L_\infty \le 4/255$ for RayS-based rows). Lower is better. Best in bold, second in italics.")]:
        df = table_adaptive(ds, fn, lab, cap)
        if df is not None:
            log(f"Adaptive ASR (%) {DS_TEX[ds]}:"); print(df.round(0).to_string())
    for fn in [table_bench, table_ablation, table_generality, table_cost, table_kappa_gpu]:
        try:
            df = fn()
            if df is not None:
                log(f"{fn.__name__}:"); print(df.round(3).to_string())
        except Exception as e:
            log(f"{fn.__name__} failed: {e}\n{traceback.format_exc()}", level="WARN")
    for fn in [fig_channels_gpu, fig_floor, fig_frontier_gpu, fig_evidence_gpu, fig_qdet, fig_progress]:
        try:
            p = fn()
            if p is not None:
                show_fig(p)
        except Exception as e:
            log(f"{fn.__name__} failed: {e}\n{traceback.format_exc()}", level="WARN")
    write_numbers(S)
    # v18.3: data for merging the two split runs, and real images for the paper's figures
    for ds in PLAN:
        if not (OUT / f"passive_{ds}_{PLAN[ds]['main']}.json").exists():
            continue
        for fn in (channel_curves, export_evidence):
            try:
                fn(ds)
            except Exception as e:
                log(f"{fn.__name__}({ds}) failed: {e}\n{traceback.format_exc()}", level="WARN")
        if final:
            try:
                export_visuals(ds)
            except Exception as e:
                log(f"export_visuals({ds}) failed, the run is not affected: {e}\n{traceback.format_exc()}", level="WARN")
    # v27: per-cell counts with Wilson intervals, then one bundle with everything the paper needs
    for _fn in (write_cells_json, fig_progress_v27, fig_ci_v27):
        try:
            _p = _fn()
            if _p is not None and str(_p).endswith(".png"):
                show_fig(_p)
        except Exception as e:
            log(f"{_fn.__name__} failed: {e}\n{traceback.format_exc()}", level="WARN")
    _tag = "_".join(ds for ds in PLAN if PLAN[ds]["victims"]) or "none"
    zf = OUT / f"tremor_results_v27_{_tag}{'_final' if final else '_partial'}.zip"
    write_bundle(zf, full=True)
    if final:
        mark_done("S8_report")


# ==============================================================================================
# v18.3 exports. (1) evidence_<ds>.npz: the per-query statistics behind fig_evidence_gpu.
# (2) visuals/<ds>/: real images for the paper. Both are recomputed from the run's own files and
# models, are written once, and never stop the run (S8 wraps them in try/except).
# ==============================================================================================
def export_evidence(ds):
    f = OUT / f"evidence_{ds}.npz"
    if f.exists():
        return f
    vname = PLAN[ds]["main"]; P = passive_of(ds, vname); tau = P["tau_mem"]; Z = {}
    for cat in ["NAT_te", "REUP_te", "VID_te", "FINE_te", "EXPL_te"]:
        s_ = benign_sig(ds, vname, cat); c = cat.split("_")[0]
        Z["sim_" + c] = stat_for("TREMOR", s_, 0, ds, tau, ABLATIONS["no label condition"])[:, 0]
        Z["wit_" + c] = stat_for("TREMOR", s_, 0, ds, tau, ABLATIONS["TREMOR"])[:, 4]
    hist = slice_sig(benign_sig(ds, vname, "NAT_te"), HIST_N)
    for a in ["HSJA", "Boundary"]:
        A, B = [], []
        for fp in [p for p in sorted(glob.glob(str(OUT / "traces" / f"{ds}_{vname}_{a}_*.npz"))) if ".tmp" not in p]:   # v27: all runs
            full = concat_sig(hist, load_sigs(fp))
            A.append(stat_for("TREMOR", full, HIST_N, ds, tau, ABLATIONS["no label condition"])[:, 0])
            B.append(stat_for("TREMOR", full, HIST_N, ds, tau, ABLATIONS["TREMOR"])[:, 4])
        if A:
            Z["sim_" + a] = np.concatenate(A); Z["wit_" + a] = np.concatenate(B)
    Z["thr_vsim"] = np.float64(P["dets"]["no label condition"]["thr"]); Z["thr_tremor"] = np.float64(P["dets"]["TREMOR"]["thr"])
    np.savez_compressed(f, **{k: np.asarray(v, dtype=np.float32) for k, v in Z.items()})
    log(f"exported {f.name}")
    return f


def _jpg(u8, path):
    Image.fromarray(np.ascontiguousarray(u8)).save(path, format="JPEG", quality=95, subsampling=0)


class _RecVictim:
    """Records what the service received: labels and margins of every query, the first images."""

    def __init__(self, base, keep):
        self.base, self.keep, self.lab, self.mar, self.X, self.nx = base, keep, [], [], [], 0

    def parts(self, xs):
        out = self.base.parts(xs)
        self.lab.append(out[0].argmax(1).cpu().to(torch.int16)); self.mar.append(margins_t(out[0]).float().cpu())
        if self.nx < self.keep:
            k = min(self.keep - self.nx, xs.shape[0]); self.X.append(t_to_u8(xs[:k])); self.nx += k
        return out

    def __getattr__(self, k):
        return getattr(self.__dict__["base"], k)


class _RecTremor(OnlineTremor):
    """The online TREMOR of the adaptive runs, plus a record of each query's witness count."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw); self.rec_c = []

    @torch.no_grad()
    def observe(self, xs, out, accts):
        vv = self._sketch(xs, out); y = out[0].argmax(1); B = vv.shape[0]
        keep = margins_t(out[0]) <= self.tau
        tri = torch.tril(torch.ones(B, B, dtype=torch.bool, device=DEV), -1) & keep[None, :]
        c1 = ((self.V @ vv.T >= self.rho) & (self.L[:, None] != y[None, :])).sum(0)
        c2 = (((vv @ vv.T) >= self.rho) & tri & (y[:, None] != y[None, :])).sum(1)
        self.rec_c.append((c1 + c2).cpu())
        return super().observe(xs, out, accts)


class _RecDef:
    def __init__(self, d):
        self.d, self.rec_ok = d, []

    def observe(self, xs, out, accts):
        ok = self.d.observe(xs, out, accts); self.rec_ok.append(ok.clone()); return ok

    def __getattr__(self, k):
        return getattr(self.__dict__["d"], k)


class _Track:
    """Proxy oracle: the attacker's best adversarial example after each batch of queries."""

    def __init__(self, base, inner, checks):
        self.base, self.inner, self.checks, self.snap, self.curve = base, inner, checks, {}, []

    def __getattr__(self, k):
        return getattr(self.__dict__["inner"], k)

    def ask(self, x):
        r = self.inner.ask(x); b = self.base
        self.curve.append((b.n, b.best_adv, b.rejected))
        for c in self.checks:
            if c not in self.snap and b.n >= c and b.best_x is not None:
                self.snap[c] = (t_to_u8(b.best_x[None])[0], b.best_adv, b.rejected)
        return r


def export_visuals(ds, nsrc=2):
    VD = OUT / "visuals" / ds; VD.mkdir(parents=True, exist_ok=True)
    if (VD / "DONE").exists():
        return
    vname = PLAN[ds]["main"]; P = passive_of(ds, vname); hist = slice_sig(benign_sig(ds, vname, "NAT_te"), HIST_N)
    src = attack_sources(ds, vname, PLAN[ds]["nsrc"]); v = victim_of(ds, vname); budget = PLAN[ds]["budget"]
    checks = sorted(set([25, 50, 100, 200, 300, 500, 750] + list(range(1000, budget + 1, 250))))
    meta = dict(ds=ds, victim=vname, budget=budget, eps_l2=PLAN[ds]["eps_l2"], rho=P["dets"]["TREMOR"]["thr"],
                tau=P["tau_mem"], k=ABLATIONS["TREMOR"]["k"], runs=[])
    t0 = time.time()
    for j in range(min(nsrc, len(src["idx"]))):
        x0, y0 = source_tensor(ds, src, j); _jpg(t_to_u8(x0[None])[0], VD / f"src{j}.jpg")
        for dname in ["None", "Blacklight", "TREMOR"]:
            tag = f"src{j}_{'HSJA' if dname == 'None' else 'OARS-HSJA'}_{dname}"
            rv = _RecVictim(v, keep=64)
            if dname == "None":
                seed = stable_seed(f"{ds}|{vname}|HSJA|{j}"); dfn = None
                base = Oracle(rv, y0, budget, x0); inner = base
            else:
                seed = stable_seed(f"{ds}|{vname}|{dname}|OARS-HSJA|{j}")
                dfn = (_RecTremor(ds, vname, P["dets"]["TREMOR"]["thr"], k=ABLATIONS["TREMOR"]["k"], tau=P["tau_mem"],
                                  quarantine=True, cfg=None, hist=hist) if dname == "TREMOR"
                       else _RecDef(OnlineBlacklight(ds, P["dets"]["Blacklight"]["thr"], hist)))
                base = Oracle(rv, y0, budget, x0, defense=dfn)
                inner = AdaptiveOracle(base, x0, torch.Generator().manual_seed(seed), cap=4 * PLAN[ds]["eps_l2"], smart=True)
            tr = _Track(base, inner, checks)
            run_attack("HSJA", tr, x0, seed)
            for c in checks:
                if c not in tr.snap and base.best_x is not None:
                    tr.snap[c] = (t_to_u8(base.best_x[None])[0], base.best_adv, base.rejected)
            for q, img in enumerate(np.concatenate(rv.X) if rv.X else []):
                _jpg(img, VD / f"{tag}_q{q:03d}.jpg")
            for c, (img, b, rj) in tr.snap.items():
                _jpg(img, VD / f"{tag}_best{c:05d}.jpg")
            rec = dict(lab=torch.cat(rv.lab).numpy(), mar=torch.cat(rv.mar).numpy(), curve=np.array(tr.curve, dtype=np.float64),
                       snap_q=np.array(sorted(tr.snap)), snap_best=np.array([tr.snap[c][1] for c in sorted(tr.snap)]),
                       snap_rej=np.array([tr.snap[c][2] for c in sorted(tr.snap)]))
            if dname == "TREMOR":
                rec["wit"] = torch.cat(dfn.rec_c).numpy()
            if dfn is not None:
                rec["ok"] = (torch.cat(dfn.rec_ok).numpy() if dname != "TREMOR" else np.array([], bool))
            np.savez_compressed(VD / f"{tag}.npz", **rec)
            meta["runs"].append(dict(tag=tag, src=j, y0=int(y0), src_idx=int(src["idx"][j]), defense=dname,
                                     best=float(base.best_adv), rejected=int(base.rejected), n=int(base.n)))
            log(f"visuals {ds}: {tag} best {base.best_adv:.3f} rejected {base.rejected} ({time.time()-t0:.0f}s)")
    # example users of every LOOKALIKE test category (the streams are rebuilt exactly as in S1)
    def label_fn(u8):
        with torch.no_grad():
            return int(v(u8_to_t(u8[None]).to(DEV)).argmax(1)[0])

    def ref_margin(Xu8):
        L, _, _ = run_parts(v, u8_to_t(Xu8)); return margins_t(L).numpy()
    streams = build_benign(ds, label_fn, ref_margin); meta["bench"] = {}
    for cat in ["NAT_te", "REUP_te", "VID_te", "FINE_te", "EXPL_te", "OPT_te"]:
        items, accts = streams[cat]; users = list(dict.fromkeys(accts.tolist()))[:3]; meta["bench"][cat] = []
        for u in users:
            idx = [i for i, a in enumerate(accts.tolist()) if a == u][:24]
            X = np.stack([items[i] for i in idx]); L, _, _ = run_parts(v, u8_to_t(X))
            for k, i in enumerate(idx):
                _jpg(items[i], VD / f"bench_{cat}_u{u}_{k:02d}.jpg")
            meta["bench"][cat].append(dict(user=int(u), n=len(idx), labels=L.argmax(1).tolist()))
    del streams; gc.collect()
    # one source under growing evasion noise: label, TREMOR sketch cosine, Blacklight windows kept
    x0, y0 = source_tensor(ds, src, 0); sp = spaces_of(ds, vname); d = PLAN[ds]["d"]
    sc = PLAN[ds]["eps_l2"] / 0.5; meta["noise"] = []
    g = torch.Generator().manual_seed(2027)
    for s in [0.0, 0.1, 0.3, 1.0, 2.0, 4.0]:
        sig = s * sc
        n = _unit(torch.randn((16,) + tuple(x0.shape), generator=g)) * sig
        X = (x0[None] + n.to(x0.device)).clamp(0, 1).to(DEV)
        with torch.no_grad():
            Lg, h, e = v.parts(torch.cat([x0[None].to(DEV), X]))
        sk = sk_norm(sp["phi"](h), d).float()
        bl = blacklight_sig(torch.cat([x0[None].to(DEV), X]), BL_W[ds]).numpy()
        b0 = set(int(t) for t in bl[0] if t)
        _jpg(t_to_u8(X[:1])[0], VD / f"noise_{s:g}.jpg")
        meta["noise"].append(dict(norm=sig, label=int(Lg[1].argmax()), flip=float((Lg[1:].argmax(1) != int(y0)).float().mean()),
                                  cos=float((sk[1:] @ sk[0]).median()), bl_kept=float(np.median([len(b0 & set(int(t) for t in r if t)) for r in bl[1:]]))))
    atomic_save_json(meta, VD / "meta.json")
    atomic_save_json(dict(t=time.time()), VD / "DONE")
    log(f"visuals for {ds} written to {VD} ({time.time()-t0:.0f}s)")


# ==============================================================================================
# Cell 18. Runner and plots shown between the stages. A stage that fails is logged with its traceback
# and the notebook moves on, so one bug never stops the night run. Re-running resumes the stage.
# ==============================================================================================
STAGES = list(STAGE_SHARE)      # v27: S0 S1 S2 S3 S3c S3v S4 S4b S5 S6 S4x S7 S8


def run_stage(fn, name):
    t0 = time.time()
    if stage_done(name):
        log(f"{name} was already finished in an earlier session, skipping")
        return
    log(f"---------- {name} starts; {time_left(name)/3600:.2f} h left for it, {time_left()/3600:.2f} h left in total")
    try:
        fn()
        log(f"---------- {name} returned after {(time.time()-t0)/60:.1f} min")
    except Exception as e:
        log(f"{name} failed: {e}\n{traceback.format_exc()}", level="ERROR")
        log(f"{name} will resume from its ledger when the notebook is run again. Moving on.", level="ERROR")
    finally:
        if DEV.type == "cuda":
            torch.cuda.empty_cache()
        gc.collect()


def show_status():
    rows = []
    for s in STAGES:
        f = OUT / f"DONE_{s}"
        rows.append((s, "done" if f.exists() else "open", time.strftime("%m-%d %H:%M", time.localtime(f.stat().st_mtime)) if f.exists() else "",
                     f"{max(0, time_left(s))/3600:.2f} h"))
    print(pd.DataFrame(rows, columns=["stage", "state", "finished", "time left"]).to_string(index=False))
    if (OUT / "status.json").exists():
        print("status.json:", json.load(open(OUT / "status.json")))


def _savefig(fig, name):
    p = OUT / "figures" / f"{name}.png"; fig.tight_layout(); fig.savefig(p, dpi=130); plt.close(fig); show_fig(p)


def viz_lookalike(ds):
    try:
        rng = np.random.default_rng(3); which, pool = benign_pools(ds)["te"]
        x = fetch_images(ds, which, pool[:1])[0]; xk = fetch_images(ds, which, pool[:1], keep=True)[0]
        S = 32 if ds == "c10" else IM_RES
        rows = [("REUP", [edit_once(x, rng) for _ in range(6)]), ("VID", video_burst(xk, rng, S)[::3][:6]),
                ("EXPL", expl_client(x, rng, 4 if ds == "c10" else 8)[::5][:6])]
        fig, axes = plt.subplots(3, 7, figsize=(8, 3.6))
        for r, (name, ims) in enumerate(rows):
            axes[r][0].imshow(x); axes[r][0].set_ylabel(name, fontsize=8)
            for c in range(6):
                if c < len(ims):
                    axes[r][c + 1].imshow(ims[c])
            for ax in axes[r]:
                ax.set_xticks([]); ax.set_yticks([])
        axes[0][0].set_title("source", fontsize=7)
        fig.suptitle(f"LOOKALIKE examples ({DS_TEX[ds]})", fontsize=9)
        _savefig(fig, f"lookalike_{ds}")
    except Exception as e:
        log(f"viz_lookalike({ds}) skipped: {e}", level="WARN")


def viz_traces(ds):
    try:
        vname = PLAN[ds]["main"]; fig, ax = plt.subplots(figsize=(5, 3))
        for a in ATTACK_LIST:
            fs = sorted(glob.glob(str(OUT / "traces" / f"{ds}_{vname}_{a}_*.npz")))[:10]
            curves = []
            for f in fs:
                tr = np.load(f)["trace"]
                if len(tr):
                    grid = np.linspace(1, PLAN[ds]["budget"], 50)
                    curves.append(np.interp(grid, tr[:, 0], tr[:, 1], left=np.nan))
            if curves:
                ax.plot(grid, np.nanmedian(np.array(curves), 0), label=a)
        ax.set_yscale("log"); ax.set_xlabel("queries"); ax.set_ylabel("distance of the current iterate")
        ax.set_title(f"Standard attacks without defense ({DS_TEX[ds]}, {VIC_TEX[vname]}, median over sources)", fontsize=8)
        ax.legend(fontsize=6, ncol=2, frameon=False)
        _savefig(fig, f"traces_{ds}")
    except Exception as e:
        log(f"viz_traces({ds}) skipped: {e}", level="WARN")


def viz_evidence(ds):
    """The pilot's evidence figure on the GPU data. Left, similarity evidence. Right, witness evidence.
    The hypothesis holds if the benign and HSJA histograms overlap on the left and separate on the right."""
    try:
        fig, axes = plt.subplots(1, 2, figsize=(7, 2.6))
        evidence_axes(ds, axes[0], axes[1])
        axes[0].set_xlabel("largest cosine to an earlier query"); axes[1].set_xlabel("5th largest cosine, different label")
        fig.suptitle(f"Similarity evidence versus witness evidence ({DS_TEX[ds]}); dotted lines are the calibrated thresholds", fontsize=8)
        _savefig(fig, f"evidence_{ds}")
    except Exception as e:
        log(f"viz_evidence({ds}) skipped: {e}", level="WARN")


# ==============================================================================================
# v27. Consistency check after S3 (S3c), real images for the paper (S3v), per-cell intervals
# (cells.json), result bundles and two overview figures. Only definitions here; the stage cells below
# call them. Nothing in this cell deletes a file: superseded rows and files go to OUT/superseded/.
# ==============================================================================================
def _wilson27(k, n, z=1.96):
    if n <= 0:
        return (float("nan"), float("nan"))
    p = k / n; den = 1 + z * z / n; c = p + z * z / (2 * n)
    m = z * math.sqrt(max(0.0, p * (1 - p) / n + z * z / (4 * n * n)))
    return (max(0.0, (c - m) / den), min(1.0, (c + m) / den))


def _cell27(k, n, **kw):
    lo, hi = _wilson27(k, n)
    return dict(kw, k=int(k), n=int(n), rate=(100.0 * k / n if n else None),
                lo=(100.0 * lo if n else None), hi=(100.0 * hi if n else None))


def _ledger_filter27(path, drop_fn, tag):
    """Back the ledger up to superseded/, then keep only the rows that drop_fn does not reject.
    Returns the number of rows taken out. Unreadable lines are kept as they are."""
    path = Path(path)
    if not path.exists():
        return 0
    keep, n_drop = [], 0
    for ln in open(path).read().splitlines():
        s = ln.strip()
        if not s:
            continue
        try:
            r = json.loads(s)
        except Exception:
            keep.append(ln); continue
        if drop_fn(r):
            n_drop += 1
        else:
            keep.append(ln)
    if n_drop:
        bdir = OUT / "superseded"; bdir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path, bdir / f"{path.parent.name}_{path.stem}.{tag}.jsonl")
        tmp = path.with_name(path.name + ".v27tmp")
        with open(tmp, "w") as f:
            f.write("\n".join(keep) + ("\n" if keep else ""))
            f.flush(); os.fsync(f.fileno())
        os.replace(tmp, path)
    return n_drop


def _supersede27(names, tag):
    """Move files (paths relative to OUT) into superseded/ so the stage that wrote them runs again."""
    moved = []
    for name in names:
        p = OUT / name
        if p.exists():
            bdir = OUT / "superseded"; bdir.mkdir(parents=True, exist_ok=True)
            shutil.move(str(p), str(bdir / f"{name.replace('/', '__')}.{tag}"))
            moved.append(name)
    return moved


def _pass_sum(P, det):
    R = P["dets"].get(det)
    if R is None:
        return None
    runs = list(R["attacks"].values()); tot = sum(r["n"] for r in runs)
    k = sum(int(round(r["dr"] * r["n"] / 100.0)) for r in runs)
    qs = [q for r in runs for q in r.get("qs", [])]
    return dict(thr=float(R["thr"]), dr=(100.0 * k / tot if tot else None), n=tot,
                q=(float(np.median(qs)) if qs else None))


def stage_S3c():
    """Compare the thresholds S3 just computed with those the earlier adaptive runs used. A run whose
    defense changed its threshold leaves its ledger and runs again. GWAD-style is recomputed once in
    full, because its classifier is trained on attack traces and those grew after v19."""
    if stage_done("S3c_consistency"):
        return
    if not stage_done("S3_passive"):
        log("S3c waits until S3 has finished; it runs on the next start", level="WARN"); return
    status("S3c_consistency")
    tag = time.strftime("%Y%m%d_%H%M%S")
    stale = {}
    rec = json.load(open(OUT / "V27_STALE.json")) if (OUT / "V27_STALE.json").exists() else {"moves": []}
    for mv in rec["moves"]:
        for name in mv["files"]:
            if name.startswith("passive_") and name.endswith(".json"):
                k = name[len("passive_"):-len(".json")]
                if k not in stale and (Path(mv["dir"]) / name).exists():
                    stale[k] = json.load(open(Path(mv["dir"]) / name))
    changed, report = {}, []
    for ds in PLAN:
        for vn in PLAN[ds]["victims"]:
            f = OUT / f"passive_{ds}_{vn}.json"
            if not f.exists():
                continue
            new = json.load(open(f)); old = stale.get(f"{ds}_{vn}")
            ch = set()
            if old is not None:
                if abs(float(new["tau_mem"]) - float(old["tau_mem"])) > 1e-9:
                    ch.add("__tau__")
                for name, R in new["dets"].items():
                    o = old["dets"].get(name)
                    if o is None or abs(float(o["thr"]) - float(R["thr"])) > 1e-12:
                        ch.add(name)
            for name in (DET_ORDER if vn == PLAN[ds]["main"] else ["TREMOR"]):
                a = _pass_sum(old, name) if old is not None else None
                b = _pass_sum(new, name)
                if b is not None:
                    report.append(dict(data=ds, victim=vn, detector=name,
                                       thr_old=None if a is None else a["thr"], thr_new=b["thr"],
                                       DR_old=None if a is None else a["dr"], DR_new=b["dr"],
                                       runs_old=None if a is None else a["n"], runs_new=b["n"],
                                       Q_old=None if a is None else a["q"], Q_new=b["q"]))
            changed[(ds, vn)] = ch
            log(f"S3c {ds}/{vn}: thresholds changed for {sorted(ch) if ch else 'none'}"
                + ("" if old is not None else " (no earlier file to compare)"))
    if report:
        log("S3c earlier passive file vs. recomputed one (threshold, DR %, number of attack runs, median queries to alarm):")
        print(pd.DataFrame(report).to_string(index=False, float_format=lambda v: f"{v:.4g}"))
        atomic_save_json(report, OUT / "V27_S3_COMPARE.json")

    def ch_of(ds, vn):
        return changed.get((ds, vn), set())

    def drop_active(r):
        d = r.get("defense"); c = ch_of(r.get("ds"), r.get("victim"))
        return d == "GWAD-style" or d in c or (d == "TREMOR" and "__tau__" in c)

    def drop_abl(r):
        c = ch_of(r.get("ds"), PLAN.get(r.get("ds"), {}).get("main"))
        v = r.get("variant")
        return v in c or (v == "reject only" and "TREMOR" in c) or "__tau__" in c

    def drop_sur(r):
        p = str(r.get("key", "")).split("|")
        if len(p) < 3:
            return False
        c = ch_of(p[0], p[1])
        return p[2] in c or (p[2] == "TREMOR" and "__tau__" in c)

    n_act = _ledger_filter27(OUT / "active" / "ledger.jsonl", drop_active, tag)
    n_abl = _ledger_filter27(OUT / "ablation" / "ledger.jsonl", drop_abl, tag)
    n_sur = _ledger_filter27(OUT / "surrogate" / "ledger.jsonl", drop_sur, tag)
    moved = []
    if n_act:
        moved += _supersede27(["DONE_S4_active", "DONE_S4x_extend", "DONE_S8_report"], tag)
    if n_abl:
        moved += _supersede27(["DONE_S6_ablation", "DONE_S8_report"], tag)
    if n_sur:
        moved += _supersede27(["DONE_S4b_surrogate", "surrogate/result.json", "DONE_S8_report"], tag)
    cpl = []
    for ds in PLAN:
        if not PLAN[ds]["victims"]:
            continue
        c = ch_of(ds, PLAN[ds]["main"])
        if c & {"TREMOR", "no label condition", "AdvQDet-style", "PIHA", "Blacklight"}:
            cpl += [f"coupling/frontier_{ds}.json", f"coupling/kappa_{ds}.json"]
        if ds == "c10" and "__tau__" in c:
            cpl += ["coupling/floor_ledger.jsonl", "coupling/floor_fpr.json"]
    if cpl:
        moved += _supersede27(cpl + ["DONE_S5_coupling", "DONE_S8_report"], tag)
    log(f"S3c: {n_act} adaptive runs (every GWAD-style row and rows of defenses whose threshold changed), "
        f"{n_abl} ablation runs and {n_sur} surrogate runs left their ledgers and run again. "
        f"Backups in superseded/. Also moved: {moved if moved else 'nothing'}")
    mark_done("S3c_consistency", changed={f"{k[0]}/{k[1]}": sorted(v) for k, v in changed.items()},
              dropped=dict(active=n_act, ablation=n_abl, surrogate=n_sur), moved=moved)


# ---------------------------------------------------------------- S3v: real images for the paper
V27_VIS_RUNS = [("HSJA", "None"), ("OARS-HSJA", "Blacklight"), ("OARS-HSJA", "TREMOR"),
                ("Border replacement", "None"), ("Border replacement", "TREMOR")]
V27_VIS_SOURCES = 3 if not SMOKE else 1


def _vis_tag(j, mode, dname):
    return f"src{j}_{'Border' if mode == 'Border replacement' else mode}_{dname}"


def _record_run(ds, j, mode, dname, VD):
    """Repeat the ledger run of one cell (same seed, same code) and record what the service received:
    the first 64 queries, every label and margin, the attacker's best example over time, and per query the
    witness count (TREMOR) or the accept flag (other defenses)."""
    vname = PLAN[ds]["main"]; P = passive_of(ds, vname); hist = slice_sig(benign_sig(ds, vname, "NAT_te"), HIST_N)
    src = attack_sources(ds, vname, PLAN[ds]["nsrc"]); v = victim_of(ds, vname); budget = PLAN[ds]["budget"]
    checks = sorted(set([25, 50, 100, 200, 300, 500, 750] + list(range(1000, budget + 1, 250))))
    x0, y0 = source_tensor(ds, src, j)
    _jpg(t_to_u8(x0[None])[0], VD / f"src{j}.jpg")
    seed = stable_seed(f"{ds}|{vname}|HSJA|{j}") if mode == "HSJA" else stable_seed(f"{ds}|{vname}|{dname}|{mode}|{j}")
    rv = _RecVictim(v, keep=64)
    if dname == "None":
        dfn = None
    elif dname == "TREMOR":
        dfn = _RecTremor(ds, vname, P["dets"]["TREMOR"]["thr"], k=ABLATIONS["TREMOR"]["k"], tau=P["tau_mem"],
                         quarantine=True, cfg=None, hist=hist)
    else:
        dfn = _RecDef(make_defense(dname, ds, vname, P, hist))
    transform, cmask = None, None
    if mode == "Border replacement":
        transform = border_replace(nat_pool_u8(ds), seed)
        C, H, W = x0.shape; b = max(1, int(round(0.125 * H)))
        cmask = torch.zeros(1, H, W, device=DEV); cmask[:, b:H - b, b:W - b] = 1.0
    base = Oracle(rv, y0, budget, x0, defense=dfn, transform=transform)
    base.dist_mask = cmask
    inner = (AdaptiveOracle(base, x0, torch.Generator().manual_seed(seed), cap=4 * PLAN[ds]["eps_l2"], smart=True)
             if mode.startswith("OARS") else base)
    tr = _Track(base, inner, checks)
    t0 = time.time()
    run_attack("HSJA", tr, x0, seed)
    for c in checks:
        if c not in tr.snap and base.best_x is not None:
            tr.snap[c] = (t_to_u8(base.best_x[None])[0], base.best_adv, base.rejected)
    tag = _vis_tag(j, mode, dname)
    for q, img in enumerate(np.concatenate(rv.X) if rv.X else []):
        _jpg(img, VD / f"{tag}_q{q:03d}.jpg")
    for c, (img, b, rj) in tr.snap.items():
        _jpg(img, VD / f"{tag}_best{c:05d}.jpg")
    rec = dict(lab=(torch.cat(rv.lab).numpy() if rv.lab else np.zeros(0, np.int16)),
               mar=(torch.cat(rv.mar).numpy() if rv.mar else np.zeros(0, np.float32)),
               curve=np.array(tr.curve, dtype=np.float64).reshape(-1, 3),
               snap_q=np.array(sorted(tr.snap)), snap_best=np.array([tr.snap[c][1] for c in sorted(tr.snap)]),
               snap_rej=np.array([tr.snap[c][2] for c in sorted(tr.snap)]))
    if dname == "TREMOR":
        rec["wit"] = torch.cat(dfn.rec_c).numpy() if dfn.rec_c else np.zeros(0, np.int64)
    elif dfn is not None:
        rec["ok"] = torch.cat(dfn.rec_ok).numpy() if dfn.rec_ok else np.zeros(0, bool)
    np.savez_compressed(VD / f"{tag}.npz", **rec)
    return dict(tag=tag, src=j, y0=int(y0), src_idx=int(src["idx"][j]), mode=mode, defense=dname,
                best=float(base.best_adv), succ=bool(base.best_adv <= PLAN[ds]["eps_l2"]),
                rejected=int(base.rejected), n=int(base.n), secs=time.time() - t0)


def stage_S3v():
    """Border replacement against no defense and against TREMOR on three sources, and the third source of
    the HSJA gallery. Runs that the v18.3 export already recorded (visuals/) are not repeated."""
    if stage_done("S3v_visuals"):
        return
    status("S3v_visuals")
    for ds in PLAN:
        vname = PLAN[ds]["main"]
        if not PLAN[ds]["victims"] or not (OUT / f"passive_{ds}_{vname}.json").exists():
            continue
        VD = OUT / "visuals_v27" / ds; VD.mkdir(parents=True, exist_ok=True)
        mf = VD / "meta.json"
        meta = json.load(open(mf)) if mf.exists() else dict(ds=ds, victim=vname, budget=PLAN[ds]["budget"],
                                                               eps_l2=PLAN[ds]["eps_l2"], runs=[])
        have = {r["tag"] for r in meta["runs"]}
        for j in range(V27_VIS_SOURCES):
            for mode, dname in V27_VIS_RUNS:
                tag = _vis_tag(j, mode, dname)
                if tag in have or (OUT / "visuals" / ds / f"{tag}.npz").exists():
                    continue
                if time_left("S3v_visuals") < 0 and time_left() < 6 * 3600:   # a short job; skipped only when time is really short
                    log("S3v budget exhausted; the remaining recordings are skipped", level="WARN"); break
                try:
                    r = _record_run(ds, j, mode, dname, VD)
                    meta["runs"].append(r); atomic_save_json(meta, mf)
                    log(f"visuals_v27 {ds}: {tag} best {r['best']:.3f} success={r['succ']} "
                        f"rejected {r['rejected']} ({r['secs']:.0f}s)")
                except Exception as e:
                    log(f"visuals_v27 {ds}: {tag} failed, the run is not affected: {e}\n{traceback.format_exc()}", level="WARN")
                if DEV.type == "cuda":
                    torch.cuda.empty_cache()
    mark_done("S3v_visuals")


# ---------------------------------------------------------------- per-cell counts and Wilson intervals
def write_cells_json():
    """Every rate the paper reports, with k, n and a Wilson 95% interval, plus the failed runs that were
    left out of the tables. The paper's numbers and error bars are made from this file."""
    out = dict(generated=time.strftime("%Y-%m-%d %H:%M:%S"), adaptive=[], ablation=[], surrogate=[], floor=[],
               passive=[], errors={})
    A = active_table()
    for (ds, vn, d, a), L in sorted(A.items()):
        out["adaptive"].append(_cell27(sum(bool(x) for x in L), len(L), ds=ds, victim=vn, defense=d, adapt=a,
                                       main=bool(vn == PLAN[ds]["main"]),
                                       source=("S2 traces" if (d == "None" and a not in NONE_RUN) else "S4")))
    act = Ledger(OUT / "active" / "ledger.jsonl").good()
    abl = Ledger(OUT / "ablation" / "ledger.jsonl").good()
    for ds in PLAN:
        if not PLAN[ds]["victims"]:
            continue
        vm = PLAN[ds]["main"]
        L = [bool(r["succ"]) for r in act.values() if r["ds"] == ds and r["victim"] == vm and r["defense"] == "TREMOR"
             and r["adapt"] == "OARS-HSJA" and r["src"] < N_ABL[ds]]
        out["ablation"].append(_cell27(sum(L), len(L), ds=ds, variant="TREMOR"))
        for var in ABL_ACTIVE:
            L = [bool(r["succ"]) for r in abl.values() if r["ds"] == ds and r["variant"] == var]
            out["ablation"].append(_cell27(sum(L), len(L), ds=ds, variant=var))
        for vn in PLAN[ds]["victims"]:
            f = OUT / f"passive_{ds}_{vn}.json"
            if not f.exists():
                continue
            P = json.load(open(f))
            for det, R in P["dets"].items():
                runs = list(R["attacks"].values()); tot = sum(r["n"] for r in runs)
                k = sum(int(round(r["dr"] * r["n"] / 100.0)) for r in runs)
                out["passive"].append(_cell27(k, tot, ds=ds, victim=vn, detector=det, thr=float(R["thr"]),
                                              fpr=dict(R["fpr"]), users=dict(R.get("users", {})),
                                              per_attack={a: dict(n=r["n"], dr=r["dr"], q_med=r["q_med"])
                                                          for a, r in R["attacks"].items()}))
    groups = defaultdict(list)
    for r in Ledger(OUT / "surrogate" / "ledger.jsonl").good().values():
        p = r["key"].split("|")
        if len(p) >= 5:
            groups[(p[0], p[1], p[2], p[3])].append(r)
    for (ds, vn, dn, md), rr in sorted(groups.items()):
        out["surrogate"].append(_cell27(sum(bool(x["succ"]) for x in rr), len(rr), ds=ds, victim=vn, defense=dn, mode=md,
                                        dist_med=float(np.median([x["best"] for x in rr])),
                                        sigma_med=float(np.nanmedian([x.get("sigma_mean", np.nan) for x in rr])),
                                        agree=rr[0].get("agree")))
    fl = Ledger(OUT / "coupling" / "floor_ledger.jsonl").good()
    for w in sorted({r["width"] for r in fl.values()}):
        rr = [r for r in fl.values() if r["width"] == w]; b = [r["best"] for r in rr]
        out["floor"].append(_cell27(sum(bool(r["succ"]) for r in rr), len(rr), width=w, median=float(np.median(b)),
                                    q1=float(np.percentile(b, 25)), q3=float(np.percentile(b, 75))))
    for name, path in [("active", OUT / "active" / "ledger.jsonl"), ("ablation", OUT / "ablation" / "ledger.jsonl"),
                       ("surrogate", OUT / "surrogate" / "ledger.jsonl"), ("floor", OUT / "coupling" / "floor_ledger.jsonl")]:
        E = Ledger(path).errors()
        out["errors"][name] = dict(count=len(E), keys=sorted(E)[:300],
                                   messages=sorted({str(r.get("error", ""))[:160] for r in E.values()})[:30])
    atomic_save_json(out, PA / "cells.json")
    lines = [f"{'ds':4s} {'victim':16s} {'defense':14s} {'attack':25s} {'k/n':>9s} {'ASR%':>6s}  95% CI"]
    for c in out["adaptive"]:
        if c["n"]:
            lines.append(f"{c['ds']:4s} {c['victim'][:16]:16s} {c['defense'][:14]:14s} {c['adapt'][:25]:25s} "
                         f"{c['k']:4d}/{c['n']:<4d} {c['rate']:6.1f}  [{c['lo']:5.1f}, {c['hi']:5.1f}]")
    (PA / "ci_table.txt").write_text("\n".join(lines) + "\n")
    log(f"cells.json: {len(out['adaptive'])} adaptive cells, {len(out['ablation'])} ablation cells, "
        f"{len(out['surrogate'])} surrogate cells; runs left out after failing: "
        + ", ".join(f"{k} {v['count']}" for k, v in out["errors"].items()))
    return PA / "cells.json"


# ---------------------------------------------------------------- bundles
BUNDLE_RAW = ["passive_*.json", "cost.json", "coupling/*.json*", "active/ledger.jsonl", "ablation/ledger.jsonl",
              "surrogate/*.json*", "traces/ledger.jsonl", "logs/run_log.txt", "run_meta.json", "status.json",
              "DONE_*", "V27_*.json", "superseded/*", "stale_cache_*/*", "cache/sources_*.json"]
BUNDLE_FULL = BUNDLE_RAW + ["channels_*.json", "evidence_*.npz", "bench_*.json", "visuals/*/*", "visuals_v27/*/*",
                            "figures/*.png"]


def write_bundle(zf, full=True):
    tmp = zf.with_name(zf.name + ".tmp")
    seen = set()
    with zipfile.ZipFile(tmp, "w", zipfile.ZIP_DEFLATED) as z:
        if full:
            for p in sorted(PA.rglob("*")):
                if p.is_file() and ".tmp" not in p.name:
                    z.write(p, p.relative_to(OUT)); seen.add(p)
        for pat in (BUNDLE_FULL if full else BUNDLE_RAW):
            for p in sorted(OUT.glob(pat)):
                if p.is_file() and p not in seen and ".tmp" not in p.name:
                    z.write(p, p.relative_to(OUT)); seen.add(p)
    os.replace(tmp, zf)
    log(f"results bundle: {zf}  ({zf.stat().st_size/1e6:.1f} MB, {len(seen)} files)")
    return zf


def bundle_raw(tag):
    try:
        write_bundle(OUT / f"tremor_results_v27_raw_{tag}.zip", full=False)
    except Exception as e:
        log(f"raw bundle {tag} failed, the run is not affected: {e}", level="WARN")


# ---------------------------------------------------------------- overview figures for the notebook
def fig_progress_v27():
    """Attack success per cell on both main victims, with the number of runs behind each cell."""
    A = active_table(); have = [ds for ds in PLAN if PLAN[ds]["victims"]]
    if not have:
        return None
    fig, axes = plt.subplots(1, len(have), figsize=(6.6 * len(have), 4.4), squeeze=False)
    for ax, ds in zip(axes[0], have):
        vm = PLAN[ds]["main"]
        M = np.full((len(ADAPT), len(DEFS)), np.nan); N = np.zeros((len(ADAPT), len(DEFS)), int)
        for i, a in enumerate(ADAPT):
            for jj, d in enumerate(DEFS):
                L = A.get((ds, vm, d, a), [])
                N[i, jj] = len(L)
                if L:
                    M[i, jj] = 100.0 * np.mean(L)
        ax.imshow(np.nan_to_num(M, nan=-10), cmap="Blues", vmin=-10, vmax=100, aspect="auto")
        ax.set_xticks(range(len(DEFS)))
        ax.set_xticklabels(["TREMOR" if d == "TREMOR" else DEF_SHORT[d] for d in DEFS], rotation=30, ha="right", fontsize=7)
        ax.set_yticks(range(len(ADAPT))); ax.set_yticklabels(ADAPT, fontsize=7)
        for i in range(M.shape[0]):
            for jj in range(M.shape[1]):
                if np.isfinite(M[i, jj]):
                    ax.text(jj, i, f"{M[i, jj]:.0f}\nn={N[i, jj]}", ha="center", va="center", fontsize=5.5,
                            color="white" if M[i, jj] > 60 else "black")
                else:
                    ax.text(jj, i, "-", ha="center", va="center", fontsize=6)
        ax.set_title(f"{DS_TEX[ds]} ({VIC_TEX[vm]}): attack success %, lower is better", fontsize=9)
    fig.tight_layout()
    p = OUT / "figures" / "progress_adaptive_v27.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p


def fig_ci_v27():
    """Attack success with Wilson 95% intervals for no defense, two similarity defenses and TREMOR."""
    A = active_table(); have = [ds for ds in PLAN if PLAN[ds]["victims"]]
    if not have:
        return None
    show = [("None", "#718096", "no defense"), ("Blacklight", "#dd6b20", "Blacklight"),
            ("AdvQDet-style", "#38a169", "AdvQDet-style"), ("TREMOR", "#2b6cb0", "TREMOR")]
    fig, axes = plt.subplots(1, len(have), figsize=(5.4 * len(have), 3.8), squeeze=False)
    for ax, ds in zip(axes[0], have):
        vm = PLAN[ds]["main"]
        for k, (d, col, lab) in enumerate(show):
            ys, xs, lo, hi = [], [], [], []
            for i, a in enumerate(ADAPT):
                L = A.get((ds, vm, d, a), [])
                if not L:
                    continue
                kk, n = sum(bool(x) for x in L), len(L); l, h = _wilson27(kk, n); r = 100.0 * kk / n
                ys.append(i + (k - 1.5) * 0.18); xs.append(r); lo.append(r - 100 * l); hi.append(100 * h - r)
            if ys:
                ax.errorbar(xs, ys, xerr=[lo, hi], fmt="o", ms=3, lw=0.9, capsize=1.5, color=col, label=lab)
        ax.set_yticks(range(len(ADAPT))); ax.set_yticklabels(ADAPT, fontsize=7); ax.invert_yaxis()
        ax.set_xlim(-3, 103); ax.set_xlabel("attack success rate (%), 95% Wilson interval", fontsize=8)
        ax.set_title(f"{DS_TEX[ds]} ({VIC_TEX[vm]})", fontsize=9); ax.grid(axis="x", lw=0.3, alpha=0.5)
    h, l = axes[0][0].get_legend_handles_labels()
    if h:
        fig.legend(h, l, loc="lower center", ncol=len(h), fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0.07, 1, 1))      # the legend sits below the panels, never on the data
    p = OUT / "figures" / "ci_adaptive_v27.png"; fig.savefig(p, dpi=150); plt.close(fig)
    return p


print("[v27] 정의 완료: S3c 임계값 확인, S3v 실제 이미지, cells.json, 결과 zip, 진행 그림")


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
