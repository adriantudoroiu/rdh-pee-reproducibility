"""Two checks on the BOSSbase results (Sections 5.1, 5.2).

1. The comparisons restricted to image-payload pairs with an empty location map for every method.
2. The predictor and tau chosen by the optimized conditional predictor in each layer.

Usage:  python experiments/saturation_and_tau.py boss|bossR
"""
import sys

import pandas as pd

import common

E2_PAYLOADS = ["10000b", "20000b", "0.1bpp", "0.2bpp", "0.3bpp", "0.5bpp", "0.7bpp"]
PRED_NAMES = {0: "MEAN", 1: "DIR", 2: "MEDIAN4", 3: "GRAD"}

if __name__ == "__main__":
    sample = sys.argv[1] if len(sys.argv) > 1 else "boss"

    # raster PEE
    e1 = pd.read_csv(common.result_path(f"e1_raster_{sample}.csv"))
    w = e1.pivot_table(index=["image", "bpp", "stop"], columns="predictor", values="psnr").dropna().reset_index()
    lm = e1.groupby(["image", "bpp", "stop"]).lm.max().rename("lm_max").reset_index()
    w = w.merge(lm, on=["image", "bpp", "stop"])
    print("Raster PEE, COND - MED (dB):")
    for subset, label in ((w, "all images"), (w[w.lm_max == 0], "no saturation")):
        for (bpp, stop), g in subset.groupby(["bpp", "stop"]):
            print(f"  {label:<14} {bpp} bpp, stop={stop}: n={len(g)}  {(g.COND - g.MED).mean():+.2f}")

    # two-layer PEE
    e2 = pd.read_csv(common.result_path(f"e2_twolayer_{sample}.csv"))
    w2 = e2.pivot_table(index=["image", "payload"], columns="method", values="psnr").dropna().reset_index()
    lm2 = e2.groupby(["image", "payload"]).lm_bits.max().rename("lm_max").reset_index()
    w2 = w2.merge(lm2, on=["image", "payload"])
    print("\nTwo-layer PEE (dB):")
    for subset, label in ((w2, "all images"), (w2[w2.lm_max == 0], "no saturation")):
        for pl in E2_PAYLOADS:
            g = subset[subset.payload == pl]
            print(f"  {label:<14} {pl:>7}: n={len(g)}  COND-OPT - BEST-SINGLE "
                  f"{(g['COND-OPT'] - g['BEST-SINGLE']).mean():+.3f}  COND-25 - MEAN {(g['COND-25'] - g['MEAN']).mean():+.3f}")

    # choices of the optimized conditional predictor
    co = e2[(e2.method == "COND-OPT") & e2.psnr.notna()].copy()
    for layer in ("1", "2"):
        spec = co[f"pred{layer}"].str.strip("()").str.split(", ")
        co[f"alt{layer}"] = spec.str[3].astype(int).map(PRED_NAMES)
        co[f"tau0_{layer}"] = co[f"tau{layer}"] == 0
        print(f"\nLayer {layer}: tau = 0 in {co[f'tau0_{layer}'].mean() * 100:.1f}% of all cases")
        alone = co[co[f"tau0_{layer}"]][f"alt{layer}"].value_counts() / len(co) * 100
        print("  alternative used alone (tau = 0), % of all cases: "
              + ", ".join(f"{k} {v:.0f}%" for k, v in alone.items()))
        print("  alternative overall: " + ", ".join(
            f"{k} {v:.0f}%" for k, v in (co[f"alt{layer}"].value_counts(normalize=True) * 100).items()))
        for pl in E2_PAYLOADS:
            g = co[co.payload == pl]
            print(f"  {pl:>7}: tau = 0 in {g[f'tau0_{layer}'].mean() * 100:5.1f}%, median tau {g[f'tau{layer}'].median():.0f}")
