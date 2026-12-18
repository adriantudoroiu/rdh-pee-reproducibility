"""Modelled (E2, E3) versus real-bitstream (E6b) gains (Section 5.7).

Usage:  python experiments/e6b_table.py
Output: results/e6b_real_vs_model.csv
"""
import os

import numpy as np
import pandas as pd

import common

rng = np.random.RandomState(0)
R = common.result_path


def gain(w, a, b):
    s = w[[a, b]].dropna()
    g = (s[a] - s[b]).values
    if len(g) < 2:
        return np.nan, np.nan, np.nan, len(g)
    bs = [rng.choice(g, len(g)).mean() for _ in range(2000)]
    return g.mean(), np.percentile(bs, 2.5), np.percentile(bs, 97.5), len(g)


def piv(d):
    return d.pivot_table(index=["image", "payload"], columns="method", values="psnr")


def load(coll):
    if coll == "kodak_sipi":
        m2 = pd.read_csv(R("e2_twolayer_kodak_sipi.csv"), dtype={"image": str})
        r2 = pd.concat([pd.read_csv(R(f"e6_real_twolayer_{d}.csv"), dtype={"image": str}) for d in ("kodak", "sipi")])
        mm = pd.read_csv(R("e3_ma_kodak_sipi.csv"), dtype={"image": str})
        rm = pd.concat([pd.read_csv(R(f"e6_real_ma_{d}.csv"), dtype={"image": str}) for d in ("kodak", "sipi")])
    else:
        m2 = pd.read_csv(R(f"e2_twolayer_{coll}.csv"), dtype={"image": str})
        r2 = pd.read_csv(R(f"e6_real_twolayer_{coll}.csv"), dtype={"image": str})
        mm = pd.read_csv(R(f"e3_ma_{coll}.csv"), dtype={"image": str})
        rm = pd.read_csv(R(f"e6_real_ma_{coll}.csv"), dtype={"image": str})
    mm, rm = mm.assign(payload=pd.to_numeric(mm.payload)), rm.assign(payload=pd.to_numeric(rm.payload))
    nomap = m2.pivot_table(index=["image", "payload"], columns="method", values="lm_bits")
    nomap = nomap[(nomap.fillna(1) == 0).all(axis=1)].index
    return dict(nomap=nomap, m2=piv(m2), r2=piv(r2), mm=piv(mm), rm=piv(rm))


ROWS = [("Two-layer: optimized tau - rhombus", "2", "10000b", "COND-OPT", "MEAN"),
        ("Two-layer: optimized tau - rhombus", "2", "0.3bpp", "COND-OPT", "MEAN"),
        ("Two-layer: optimized tau - rhombus", "2", "0.5bpp", "COND-OPT", "MEAN"),
        ("Two-layer: optimized tau - rhombus", "2", "0.7bpp", "COND-OPT", "MEAN"),
        ("Two-layer: optimized tau - best single per layer", "2", "0.1bpp", "COND-OPT", "BEST-SINGLE"),
        ("Two-layer: optimized tau - best single per layer", "2", "0.3bpp", "COND-OPT", "BEST-SINGLE"),
        ("Two-layer: optimized tau - best single per layer", "2", "0.7bpp", "COND-OPT", "BEST-SINGLE"),
        ("Two-layer: tau = 25 - rhombus", "2", "0.5bpp", "COND-25", "MEAN"),
        ("Ma et al.: alternative fixed set", "m", 10000.0, "fixed-set", "Ma2015"),
        ("Ma et al.: alternative fixed set", "m", 20000.0, "fixed-set", "Ma2015"),
        ("Ma et al.: alternative fixed set", "m", 0.1, "fixed-set", "Ma2015"),
        ("Ma et al.: per-image adaptive set", "m", 10000.0, "adaptive-set", "Ma2015")]
rows = []
for coll, label in (("boss", "BOSSbase (first 1000)"), ("bossR", "BOSSbase (random 1000)"), ("kodak_sipi", "Kodak + USC-SIPI")):
    L = load(coll)
    for lab, scheme, pl, a, b in ROWS:
        wm, wr = (L["m2"], L["r2"]) if scheme == "2" else (L["mm"], L["rm"])
        sm, sr = wm.xs(pl, level="payload"), wr.xs(pl, level="payload")
        gm, gr = gain(sm, a, b), gain(sr, a, b)
        rows.append(dict(collection=label, comparison=lab, payload=pl, model=gm[0], model_lo=gm[1], model_hi=gm[2], n_model=gm[3],
                         real=gr[0], real_lo=gr[1], real_hi=gr[2], n_real=gr[3]))
        if scheme == "2":
            keep = [i for (i, p) in L["nomap"] if p == pl]
            gm0 = gain(sm.loc[sm.index.intersection(keep)], a, b)
            gr0 = gain(sr.loc[sr.index.intersection(keep)], a, b)
            rows.append(dict(collection=label, comparison=lab + " (no location map)", payload=pl, model=gm0[0], model_lo=gm0[1],
                             model_hi=gm0[2], n_model=gm0[3], real=gr0[0], real_lo=gr0[1], real_hi=gr0[2], n_real=gr0[3]))
t = pd.DataFrame(rows)
t.to_csv(R("e6b_real_vs_model.csv"), index=False)
print(t.round(3).to_string(index=False))
