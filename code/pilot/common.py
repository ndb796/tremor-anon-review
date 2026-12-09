"""Shared code for the TREMOR sandbox study (CPU, CIFAR-10 test set, pretrained CIFAR models).

Downloads are treated as data: weights are loaded with torch.load(weights_only=True) and the
architectures below are written here, not imported from the downloaded repository.
"""
import os, glob, json, math, time
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

torch.set_num_threads(2)
DATA_DIR = "./data/cifar_test"
W_DIR = "./weights"
CACHE = "./cache"
OUT = "./out"
os.makedirs(CACHE, exist_ok=True); os.makedirs(OUT, exist_ok=True)
CLASSES = ['airplane', 'automobile', 'bird', 'cat', 'deer', 'dog', 'frog', 'horse', 'ship', 'truck']
MEAN = (0.4914, 0.4822, 0.4465)
STD = (0.2023, 0.1994, 0.2010)


def log(*a):
    s = time.strftime("%H:%M:%S") + " | " + " ".join(str(x) for x in a)
    print(s, flush=True)
    with open(os.path.join(OUT, "toy_log.txt"), "a") as f:
        f.write(s + "\n")


# ----------------------------------------------------------------------------- data
def load_cifar_test():
    cache = os.path.join(CACHE, "cifar_test_u8.npz")
    if os.path.exists(cache):
        d = np.load(cache)
        return d["x"], d["y"]
    xs, ys = [], []
    for ci, c in enumerate(CLASSES):
        files = sorted(glob.glob(os.path.join(DATA_DIR, c, "*")))
        for f in files:
            im = Image.open(f).convert("RGB")
            if im.size != (32, 32):
                im = im.resize((32, 32), Image.BILINEAR)
            xs.append(np.asarray(im, dtype=np.uint8))
            ys.append(ci)
    x = np.stack(xs)
    y = np.array(ys, dtype=np.int64)
    np.savez_compressed(cache, x=x, y=y)
    return x, y


def to_t(x_u8):
    """uint8 HWC numpy -> float CHW torch in [0,1]"""
    return torch.from_numpy(x_u8).permute(0, 3, 1, 2).float().div(255.0)


# ----------------------------------------------------------------------------- models
def conv3x3(i, o, s=1):
    return nn.Conv2d(i, o, 3, s, 1, bias=False)


def conv1x1(i, o, s=1):
    return nn.Conv2d(i, o, 1, s, bias=False)


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, inplanes, planes, stride=1, downsample=None):
        super().__init__()
        self.conv1 = conv3x3(inplanes, planes, stride)
        self.bn1 = nn.BatchNorm2d(planes)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = conv3x3(planes, planes)
        self.bn2 = nn.BatchNorm2d(planes)
        self.downsample = downsample

    def forward(self, x):
        idt = x
        out = self.relu(self.bn1(self.conv1(x)))
        out = self.bn2(self.conv2(out))
        if self.downsample is not None:
            idt = self.downsample(x)
        return self.relu(out + idt)


class CifarResNet(nn.Module):
    def __init__(self, layers, num_classes=10):
        super().__init__()
        self.inplanes = 16
        self.conv1 = conv3x3(3, 16)
        self.bn1 = nn.BatchNorm2d(16)
        self.relu = nn.ReLU(inplace=True)
        self.layer1 = self._make(16, layers[0])
        self.layer2 = self._make(32, layers[1], 2)
        self.layer3 = self._make(64, layers[2], 2)
        self.avgpool = nn.AdaptiveAvgPool2d((1, 1))
        self.fc = nn.Linear(64, num_classes)

    def _make(self, planes, blocks, stride=1):
        ds = None
        if stride != 1 or self.inplanes != planes:
            ds = nn.Sequential(conv1x1(self.inplanes, planes, stride), nn.BatchNorm2d(planes))
        L = [BasicBlock(self.inplanes, planes, stride, ds)]
        self.inplanes = planes
        for _ in range(1, blocks):
            L.append(BasicBlock(planes, planes))
        return nn.Sequential(*L)

    def forward_all(self, x):
        x = self.relu(self.bn1(self.conv1(x)))
        x = self.layer3(self.layer2(self.layer1(x)))
        h = torch.flatten(self.avgpool(x), 1)
        return self.fc(h), h


VGG_CFG = {"vgg13": [64, 64, 'M', 128, 128, 'M', 256, 256, 'M', 512, 512, 'M', 512, 512, 'M']}


class VGG(nn.Module):
    def __init__(self, cfg, num_classes=10):
        super().__init__()
        L, c = [], 3
        for v in cfg:
            if v == 'M':
                L.append(nn.MaxPool2d(2, 2))
            else:
                L += [nn.Conv2d(c, v, 3, padding=1), nn.BatchNorm2d(v), nn.ReLU(inplace=True)]
                c = v
        self.features = nn.Sequential(*L)
        self.classifier = nn.Sequential(nn.Linear(512, 512), nn.ReLU(True), nn.Dropout(),
                                        nn.Linear(512, 512), nn.ReLU(True), nn.Dropout(),
                                        nn.Linear(512, num_classes))

    def forward_all(self, x):
        h = torch.flatten(self.features(x), 1)
        return self.classifier(h), h


class Net(nn.Module):
    """Input in [0,1] -> (logits, features). Normalisation inside."""

    def __init__(self, core):
        super().__init__()
        self.core = core
        self.register_buffer("mean", torch.tensor(MEAN).view(1, 3, 1, 1))
        self.register_buffer("std", torch.tensor(STD).view(1, 3, 1, 1))

    def forward_all(self, x):
        return self.core.forward_all((x - self.mean) / self.std)

    def forward(self, x):
        return self.forward_all(x)[0]


def load_model(name):
    if name == "resnet20":
        core = CifarResNet([3, 3, 3])
    elif name == "resnet56":
        core = CifarResNet([9, 9, 9])
    elif name == "vgg13_bn":
        core = VGG(VGG_CFG["vgg13"])
    else:
        raise ValueError(name)
    sd = torch.load(os.path.join(W_DIR, f"cifar10_{name}.pt"), map_location="cpu", weights_only=True)
    core.load_state_dict(sd)
    net = Net(core).eval()
    for p in net.parameters():
        p.requires_grad_(False)
    return net


@torch.no_grad()
def run_model(net, x, bs=500):
    """x: float tensor [N,3,32,32] in [0,1] -> logits np, feats np"""
    Ls, Hs = [], []
    for i in range(0, x.shape[0], bs):
        l, h = net.forward_all(x[i:i + bs])
        Ls.append(l.numpy())
        Hs.append(h.numpy())
    return np.concatenate(Ls), np.concatenate(Hs)


def margins_of(logits):
    s = np.sort(logits, axis=1)
    return s[:, -1] - s[:, -2]


# ----------------------------------------------------------------------------- signatures
class Sketch:
    """Centered, L2-normalised features followed by a keyed random projection (JL).
    For cosine similarity a square orthogonal key changes nothing. It matters when it reduces
    dimension (production sketches) and for keyed LSH buckets."""

    def __init__(self, feats_calib, out_dim=None, seed=1234):
        self.mu = feats_calib.mean(0, keepdims=True)
        d = feats_calib.shape[1]
        out_dim = out_dim or d
        g = np.random.default_rng(seed)
        P = g.standard_normal((d, out_dim)).astype(np.float32)
        if out_dim == d:
            P, _ = np.linalg.qr(P)
        self.P = P.astype(np.float32)

    def __call__(self, feats):
        z = feats - self.mu
        z = z / (np.linalg.norm(z, axis=1, keepdims=True) + 1e-8)
        v = z @ self.P
        return (v / (np.linalg.norm(v, axis=1, keepdims=True) + 1e-8)).astype(np.float32)


def blacklight_sig(x_float, q=50, w=20, top=50, seed=7):
    """Blacklight-style probabilistic fingerprint: quantise pixels (0..255) with step q, slide a
    window of w values (stride 1) over the flattened HWC image, hash each window, keep the top
    `top` distinct hashes. Hash = random linear form over uint64 (wraparound), a cheap stand-in
    for SHA-256 that preserves the exact-match semantics."""
    g = np.random.default_rng(seed)
    a = g.integers(1, 2**62, size=w, dtype=np.uint64) | np.uint64(1)
    b = g.integers(1, 2**62, size=w, dtype=np.uint64) | np.uint64(1)
    u8 = np.clip(np.round(x_float.permute(0, 2, 3, 1).numpy() * 255.0), 0, 255).astype(np.uint64)
    qv = (u8 // np.uint64(q)).reshape(u8.shape[0], -1)
    out = np.zeros((qv.shape[0], top), dtype=np.uint64)
    from numpy.lib.stride_tricks import sliding_window_view
    for i in range(qv.shape[0]):
        win = sliding_window_view(qv[i], w)  # (L-w+1, w)
        h1 = (win * a).sum(1)
        h2 = (win * b).sum(1)
        h = h1 ^ (h2 >> np.uint64(17)) ^ (h2 << np.uint64(29))
        u = np.unique(h)
        out[i] = u[-top:] if u.shape[0] >= top else np.pad(u, (top - u.shape[0], 0))
    return out


def phash_sig(x_float):
    """64-bit perceptual hash (DCT of 32x32 grey image, 8x8 low band, median threshold)."""
    from scipy.fft import dctn
    xg = (0.299 * x_float[:, 0] + 0.587 * x_float[:, 1] + 0.114 * x_float[:, 2]).numpy()
    C = dctn(xg, axes=(1, 2), norm="ortho")[:, :8, :8].reshape(xg.shape[0], 64)
    med = np.median(C[:, 1:], axis=1, keepdims=True)
    bits = (C > med).astype(np.uint64)
    w = (np.uint64(1) << np.arange(64, dtype=np.uint64))
    return (bits * w).sum(1).astype(np.uint64)
