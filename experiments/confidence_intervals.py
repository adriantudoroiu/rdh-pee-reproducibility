"""Paired gains with 95% bootstrap confidence intervals (10,000 resamples of images).

Also reports the share of images that improve or degrade by more than 0.005 dB, Holm-adjusted Wilcoxon p-values
and, where recorded, SSIM differences.

Usage:  python experiments/confidence_intervals.py boss|bossR
Output: results/ci_<sample>.csv, results/ssim_<sample>.csv
"""
import os
import sys

import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

import common

DRAWS = 10000
E2_PAYLOADS = ["10000b", "20000b", "0.1bpp", "0.2bpp", "0.3bpp", "0.5bpp", "0.7bpp"]


def bootstrap_ci(d, rng):
    d = np.asarray(d, float)
    means = d[rng.integers(0, len(d), (DRAWS, len(d)))].mean(axis=1)
    return np.percentile(means, 2.5), np.percentile(means, 97.5)


def holm(p):
    """Holm-Bonferroni adjusted p-values."""
    p = np.asarray(p)
    order = np.argsort(p)
    adjusted = np.empty(len(p))
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, min(1.0, (len(p) - rank) * p[i]))
        adjusted[i] = running
    return adjusted


if __name__ == "__main__":
    sample = sys.argv[1] if len(sys.argv) > 1 else "boss"
    rng = np.random.default_rng(2026)
    rows, ssim_rows = [], []

    def add(exp, payload, comparison, d, **extra):
        d = pd.Series(d).dropna()
        lo, hi = bootstrap_ci(d, rng)
        rows.append(dict(exp=exp, payload=payload, comparison=comparison, n=len(d), mean=d.mean(), ci_lo=lo,
                         ci_hi=hi, median=d.median(), better_pct=(d > 0.005).mean() * 100,
                         worse_pct=(d < -0.005).mean() * 100,
                         p_raw=wilcoxon(d).pvalue if (d != 0).any() else 1.0, **extra))

    def add_ssim(exp, payload, comparison, d_psnr, d_ssim):
        j = pd.concat([d_psnr.rename("p"), d_ssim.rename("s")], axis=1).dropna()
        nz = j[j.p.abs() > 0.005]
        lo, hi = bootstrap_ci(j.s, rng)
        ssim_rows.append(dict(exp=exp, payload=payload, comparison=comparison, n=len(j), d_psnr=j.p.mean(),
                              d_ssim=j.s.mean(), ssim_lo=lo, ssim_hi=hi,
                              sign_agree_pct=(np.sign(nz.p) == np.sign(nz.s)).mean() * 100 if len(nz) else np.nan))

    # E1, raster PEE
    r = pd.read_csv(common.result_path(f"e1_raster_{sample}.csv"))
    w = r.pivot_table(index=["image", "bpp", "stop"], columns="predictor", values="psnr").dropna()
    for b in (0.10, 0.25):
        for stop in (True, False):
            s = w.xs((b, stop), level=["bpp", "stop"])
            rule = "stop" if stop else "no stop"
            add("E1 raster", f"{b:.2f} bpp", f"COND-MED ({rule})", s.COND - s.MED)
            add("E1 raster", f"{b:.2f} bpp", f"COND-GAP ({rule})", s.COND - s.GAP)
            # stronger baselines: the causal mean and the best single predictor chosen per image
            add("E1 raster", f"{b:.2f} bpp", f"COND-CMEAN ({rule})", s.COND - s.CMEAN)
            add("E1 raster", f"{b:.2f} bpp", f"COND-BEST ({rule})", s.COND - s[["MED", "GAP", "CMEAN"]].max(axis=1))
    a = r.pivot_table(index=["image", "bpp", "predictor"], columns="stop", values="psnr").dropna()
    for b in (0.10, 0.25):
        for p in ("MED", "COND"):
            add("E1 raster", f"{b:.2f} bpp", f"stop - no stop ({p})",
                (a[True] - a[False]).xs((b, p), level=["bpp", "predictor"]))

    # E2, two-layer PEE
    t = pd.read_csv(common.result_path(f"e2_twolayer_{sample}.csv"))
    w2 = t.pivot_table(index=["image", "payload"], columns="method", values="psnr").dropna()
    for pl in E2_PAYLOADS:
        s = w2.xs(pl, level="payload")
        add("E2 two-layer", pl, "COND-OPT - MEAN", s["COND-OPT"] - s["MEAN"])
        add("E2 two-layer", pl, "COND-25 - MEAN", s["COND-25"] - s["MEAN"])
        add("E2 two-layer", pl, "COND-OPT - BEST-SINGLE", s["COND-OPT"] - s["BEST-SINGLE"])

    # E3, predictor set of Ma et al.
    m = pd.read_csv(common.result_path(f"e3_ma_{sample}.csv"), dtype={"payload": str})
    w3 = m.pivot_table(index=["image", "payload"], columns="method", values="psnr").dropna()
    for pl in sorted(w3.index.get_level_values("payload").unique(), key=float):
        s = w3.xs(pl, level="payload")
        label = f"{int(float(pl))} bits" if float(pl) > 1 else f"{float(pl):g} bpp"
        for variant in ("fixed-set", "adaptive-set"):
            add("E3 Ma", label, f"{variant} - Ma2015", s[variant] - s["Ma2015"], base_psnr=s["Ma2015"].mean())

    df = pd.DataFrame(rows)
    df["p_holm"] = holm(df.p_raw.values)
    df.to_csv(common.result_path(f"ci_{sample}.csv"), index=False)
    print(df[["exp", "payload", "comparison", "n", "mean", "ci_lo", "ci_hi", "better_pct", "p_holm"]]
          .round({"mean": 3, "ci_lo": 3, "ci_hi": 3, "better_pct": 1}).to_string(index=False))

    # SSIM, where it was recorded
    if "ssim" in r.columns and r.ssim.notna().any():
        ws = r.pivot_table(index=["image", "bpp", "stop"], columns="predictor", values="ssim").dropna()
        for b in (0.10, 0.25):
            for stop in (True, False):
                s, ss = w.xs((b, stop), level=["bpp", "stop"]), ws.xs((b, stop), level=["bpp", "stop"])
                add_ssim("E1 raster", f"{b:.2f} bpp", f"COND-MED ({'stop' if stop else 'no stop'})",
                         s.COND - s.MED, ss.COND - ss.MED)
    if "ssim" in t.columns and t.ssim.notna().any():
        ws2 = t.pivot_table(index=["image", "payload"], columns="method", values="ssim").dropna()
        for pl in ("10000b", "0.1bpp", "0.3bpp", "0.5bpp", "0.7bpp"):
            s, ss = w2.xs(pl, level="payload"), ws2.xs(pl, level="payload")
            add_ssim("E2 two-layer", pl, "COND-OPT - MEAN", s["COND-OPT"] - s["MEAN"], ss["COND-OPT"] - ss["MEAN"])
    if ssim_rows:
        sd = pd.DataFrame(ssim_rows)
        sd.to_csv(common.result_path(f"ssim_{sample}.csv"), index=False)
        print("\nSSIM:\n" + sd.round(5).to_string(index=False))
