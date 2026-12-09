"""Benign traffic generators for the sandbox study (LOOKALIKE-style categories)."""
import io
import numpy as np
from PIL import Image, ImageEnhance, ImageFilter


def _pil(u8):
    return Image.fromarray(u8)


def _arr(im):
    return np.asarray(im.convert("RGB"), dtype=np.uint8)


def benign_edit(u8, rng):
    """One re-upload: 1-3 random benign edits (JPEG, crop-resize, colour, flip, rotate, blur)."""
    im = _pil(u8)
    ops = rng.choice(6, size=rng.integers(1, 4), replace=False)
    for op in ops:
        if op == 0:
            buf = io.BytesIO()
            im.save(buf, format="JPEG", quality=int(rng.integers(50, 96)))
            im = Image.open(io.BytesIO(buf.getvalue())).convert("RGB")
        elif op == 1:
            s = rng.uniform(0.85, 1.0)
            w = int(round(32 * s))
            x0 = int(rng.integers(0, 32 - w + 1)); y0 = int(rng.integers(0, 32 - w + 1))
            im = im.crop((x0, y0, x0 + w, y0 + w)).resize((32, 32), Image.BICUBIC)
        elif op == 2:
            im = ImageEnhance.Brightness(im).enhance(rng.uniform(0.9, 1.1))
            im = ImageEnhance.Contrast(im).enhance(rng.uniform(0.9, 1.1))
        elif op == 3:
            im = im.transpose(Image.FLIP_LEFT_RIGHT)
        elif op == 4:
            im = im.rotate(rng.uniform(-8, 8), resample=Image.BILINEAR)
        elif op == 5:
            im = im.filter(ImageFilter.GaussianBlur(radius=rng.uniform(0.2, 0.6)))
    return _arr(im)


def video_burst(u8, rng, n=16, up=48, win=40):
    """Smooth camera pan and zoom over an upsampled frame, rendered back to 32x32."""
    big = _pil(u8).resize((up, up), Image.BICUBIC)
    p = rng.uniform(0, up - win, size=2)
    v = rng.uniform(-0.8, 0.8, size=2)
    z = rng.uniform(-0.25, 0.25)
    frames = []
    for t in range(n):
        w = float(np.clip(win + z * t, 30, up))
        px = float(np.clip(p[0] + v[0] * t, 0, up - w)); py = float(np.clip(p[1] + v[1] * t, 0, up - w))
        fr = big.crop((px, py, px + w, py + w)).resize((32, 32), Image.BICUBIC)
        fr = ImageEnhance.Brightness(fr).enhance(1.0 + 0.02 * np.sin(0.7 * t + rng.uniform(0, 6)))
        frames.append(_arr(fr))
    return frames


def occlusion_client(u8, patch=8, stride=4, fill=128):
    out = []
    for i in range(0, 32 - patch + 1, stride):
        for j in range(0, 32 - patch + 1, stride):
            a = u8.copy(); a[i:i + patch, j:j + patch] = fill
            out.append(a)
    return out


def lime_client(u8, rng, n=150, cell=8):
    """LIME-style random superpixel masks (grid cells as superpixels), off cells set to the mean colour."""
    g = 32 // cell
    meanc = u8.reshape(-1, 3).mean(0).astype(np.uint8)
    out = []
    for _ in range(n):
        keep = rng.random((g, g)) < 0.5
        a = u8.copy()
        for i in range(g):
            for j in range(g):
                if not keep[i, j]:
                    a[i * cell:(i + 1) * cell, j * cell:(j + 1) * cell] = meanc
        out.append(a)
    return out


def jpeg(u8, q):
    buf = io.BytesIO(); _pil(u8).save(buf, format="JPEG", quality=int(q))
    return _arr(Image.open(io.BytesIO(buf.getvalue())))


def brightness(u8, f):
    return _arr(ImageEnhance.Brightness(_pil(u8)).enhance(float(f)))
