from pathlib import Path

import h5py
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent

def read(name):
    return pd.read_excel(ROOT / name).set_index(["Motion_ID", "Event", "Station"])

def predict_fold(k):
    s = pd.read_csv(ROOT / f"trained_models/scaler_fold_{k}.csv")
    x, w = (X - s["location"].values) / s["scale"].values, []
    with h5py.File(ROOT / f"trained_models/fold_{k}.weights.h5") as f:
        f.visititems(lambda n, v: w.append(v[()]) if hasattr(v, "shape") and not n.startswith(("optimizer", "metrics")) else None)
    for i in range(0, len(w) - 2, 2):
        x = x @ w[i] + w[i + 1]
        x = 1.05070098 * (np.maximum(x, 0) + 1.67326324 * np.expm1(np.minimum(x, 0)))
    return x @ w[-2] + w[-1]

site = read("Site_new.xlsx")[["Vs30", "Cs"]]
psa = read("PSAref_new.xlsx")
psa = psa[sorted(psa, key=lambda c: float(c[4:]))]
X = np.hstack([site, psa.loc[site.index]])
pred = np.mean([predict_fold(k) for k in range(1, 6)], 0)
pd.DataFrame(pred, site.index, psa.columns.str.replace("ln_S", "ln_AF_T")).reset_index().to_excel(ROOT / "predictions.xlsx", index=False)