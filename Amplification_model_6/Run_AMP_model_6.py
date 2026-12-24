import re
from pathlib import Path

import h5py
import numpy as np
import pandas as pd
from scipy.special import ndtr, softmax

ROOT = Path(__file__).resolve().parent

def read(name):
    d = pd.read_excel(ROOT / name).set_index(["Motion_ID", "Event", "Station"])
    return d[sorted(d, key=lambda c: float(re.sub(r"[^\d.]", "", c)))]

def load(path):
    w = {}
    with h5py.File(path) as f:
        f.visititems(lambda k, v: w.update({k.replace("\\", "/").replace("/vars", ""): v[()]}) if hasattr(v, "shape") else None)
    return w

def forward(w, x, site):
    def find(*names):
        return [p for n in names for p in (n, *(f"{n}_{i}" for i in range(1, 8))) if any(k.startswith(p + "/") for k in w)]

    def dense(p, x):
        return x @ w[p + "/0"] + w[p + "/1"]

    def adaln(p, x):
        h = (x - x.mean(-1, keepdims=True)) / np.sqrt(x.var(-1, keepdims=True) + 1e-5)
        g, b = np.split(dense(p + "/proj", e)[:, None], 2, -1)
        return (h * w[p + "/norm/0"] + w[p + "/norm/1"]) * (1 + g) + b

    def block(p, x):
        h = adaln(p + "/adaln1", x)
        r = w[p + "/spectral/0"] + 1j * w[p + "/spectral/1"]
        s = np.einsum("bmi,iom->bmo", np.fft.rfft(h, axis=1)[:, :r.shape[2]], r, optimize=True)
        g = softmax(dense(p + "/gate", h), -1)
        x = x + g[..., :1] * np.fft.irfft(s, x.shape[1], 1) + g[..., 1:] * dense(p + "/pointwise", h)
        h = dense(p + "/ffn/layers/dense", adaln(p + "/adaln2", x))
        return x + dense(p + "/ffn/layers/dense_1", h * ndtr(h))

    blocks = find("encoders/uno_block", "bottleneck", "decoders/uno_block", "layers/uno_block")
    lift, *skips, out = find("lifting", "layers/dense", "skip_projs/dense", "projection")
    enc = find("site_encoder", "layers/sequential")[0] + "/layers/dense"
    e = dense(enc + "_2", np.maximum(dense(enc + "_1", np.maximum(dense(enc, site), 0)), 0))
    x, hs, n = dense(lift, x), [], len(skips)
    for p in blocks[:n]:
        hs.append(block(p, x))
        x = np.pad(hs[-1], ((0, 0), (0, hs[-1].shape[1] % 2), (0, 0)))
        x = (x[:, ::2] + x[:, 1::2]) / 2
    x = block(blocks[n], x)
    for p, q in zip(blocks[n + 1:], skips):
        h = hs.pop()
        x = block(p, dense(q, np.concatenate([x.repeat(2, 1)[:, :h.shape[1]], h], -1)))
    return dense(out, x)[..., 0]

def predict_fold(k):
    s = pd.read_csv(ROOT / f"trained_models/scaler_fold_{k}.csv")[["location", "scale"]].values.astype("f4")
    x = (X - s[:, 0]) / s[:, 1]
    site, x = x[:, :-len(t)], np.stack([x[:, -len(t):], np.broadcast_to(t, (len(x), len(t)))], -1)
    w = load(ROOT / f"trained_models/fold_{k}.weights.h5")
    return np.concatenate([forward(w, x[i:i + 500], site[i:i + 500]) for i in range(0, len(x), 500)])

hvsr = read("HVSR_new.xlsx")
vs = read("Vs_profile_new.xlsx")
psa = read("PSAref_new.xlsx")
X = np.hstack([hvsr, vs.loc[hvsr.index], psa.loc[hvsr.index]]).astype("f4")
t = np.log([float(c[4:]) for c in psa])
t = (t - t[0]) / (t[-1] - t[0])
pred = np.mean([predict_fold(k) for k in range(1, 6)], 0)
pd.DataFrame(pred, hvsr.index, psa.columns.str.replace("ln_S", "ln_AF_T")).reset_index().to_excel(ROOT / "predictions.xlsx", index=False)