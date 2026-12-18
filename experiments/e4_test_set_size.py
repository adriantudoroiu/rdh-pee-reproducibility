"""E4: spread of the mean gain measured on k images drawn from 1000 BOSSbase images (Section 5.4).

Usage:  python experiments/e4_test_set_size.py
Output: results/e4_test_set_size.csv
"""
import numpy as np
import pandas as pd

import common

DRAWS = 10000
SIZES = (6, 8, 24, 100)


def resample(diff, label, rng):
    d = diff.dropna().values
    true = d.mean()
    print(f"\n{label}: population mean {true:+.3f} dB (n = {len(d)})")
    rows = []
    for k in SIZES:
        means = np.array([rng.choice(d, k, replace=False).mean() for _ in range(DRAWS)])
        lo, hi = np.percentile(means, [2.5, 97.5])
        row = dict(comparison=label, n_population=len(d), true_gain=true, k=k, lo95=lo, hi95=hi,
                   p_at_least_double=(means >= 2 * true).mean(), p_wrong_sign=(np.sign(means) != np.sign(true)).mean())
        rows.append(row)
        print(f"  {k:>3} images: 95% of reported means in [{lo:+.2f}, {hi:+.2f}] dB; "
              f"P(>= 2x true) = {row['p_at_least_double'] * 100:.1f}%; P(wrong sign) = {row['p_wrong_sign'] * 100:.1f}%")
    return rows


if __name__ == "__main__":
    rng = np.random.default_rng(0)
    rows = []

    ma = pd.read_csv(common.result_path("e3_ma_boss.csv"), dtype={"payload": str})
    w = ma.pivot_table(index=["image", "payload"], columns="method", values="psnr").dropna()
    for pl in ("10000", "20000"):
        s = w.xs(pl, level="payload")
        rows += resample(s["fixed-set"] - s["Ma2015"], f"Ma et al., fixed set vs. original, {pl} bits", rng)

    tl = pd.read_csv(common.result_path("e2_twolayer_boss.csv"))
    w2 = tl.pivot_table(index=["image", "payload"], columns="method", values="psnr").dropna()
    for pl in ("0.5bpp", "0.7bpp"):
        s = w2.xs(pl, level="payload")
        rows += resample(s["COND-OPT"] - s["MEAN"], f"two-layer, COND-OPT vs. MEAN, {pl}", rng)

    pd.DataFrame(rows).to_csv(common.result_path("e4_test_set_size.csv"), index=False)
