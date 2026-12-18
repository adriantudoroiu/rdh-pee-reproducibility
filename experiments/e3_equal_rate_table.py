"""E3c: gain of the alternative predictor set at equal rate (bpp) and at fixed bits, per collection (Section 5.3).

Usage:  python experiments/e3_equal_rate_table.py      (after e3_ma_predictor_sets.py)
Output: results/e3_equal_rate.csv
"""
import numpy as np
import pandas as pd

import common

rng = np.random.RandomState(0)
parts = {}
ks = pd.read_csv(common.result_path("e3_ma_kodak_sipi.csv"))
parts["Kodak"], parts["USC-SIPI"] = ks[ks.dataset == "kodak"], ks[ks.dataset == "sipi"]
parts["BOSSbase (first 1000)"] = pd.read_csv(common.result_path("e3_ma_boss.csv"))
parts["BOSSbase (random 1000)"] = pd.read_csv(common.result_path("e3_ma_bossR.csv"))
rows = []
for coll, d in parts.items():
    total = d.image.nunique()
    w = d.pivot_table(index=["image", "payload"], columns="method", values="psnr").reset_index()
    w["payload"] = pd.to_numeric(w.payload)
    w = w.set_index(["image", "payload"])
    for pl in (0.05, 0.1, 10000.0, 20000.0):
        s = w.xs(pl, level="payload").dropna()
        for variant, col in (("fixed set", "fixed-set"), ("adaptive set", "adaptive-set")):
            g = (s[col] - s["Ma2015"]).values
            bs = [rng.choice(g, len(g)).mean() for _ in range(2000)]
            rows.append(dict(collection=coll, payload=(f"{int(pl)} bits" if pl >= 1 else f"{pl:.2f} bpp"), variant=variant,
                             n_eligible=len(s), n_total=total, ma_psnr=s["Ma2015"].mean(), gain=g.mean(),
                             ci_lo=np.percentile(bs, 2.5), ci_hi=np.percentile(bs, 97.5), pct_better=100 * (g > 0.005).mean()))
t = pd.DataFrame(rows)
t.to_csv(common.result_path("e3_equal_rate.csv"), index=False)
print(t.round(3).to_string(index=False))
