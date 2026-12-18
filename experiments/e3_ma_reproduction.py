"""E3a: reproduction of Ma et al. (2015), Tables 5 and 6, on the USC-SIPI images (Section 5.3).

Usage:  python experiments/e3_ma_reproduction.py
Output: results/e3_ma_reproduction.csv
"""
import numpy as np
import pandas as pd

import common
from rdh import ma2015 as ma

# PSNR (dB) at 10,000 and 20,000 bits reported by Ma et al. (2015), Tables 5 and 6
PUBLISHED = {"peppers": (57.63, 54.15), "boat": (57.62, 53.54), "airplane": (64.01, 60.46), "baboon": (56.81, 52.38)}
SEED = 7

if __name__ == "__main__":
    rows = []
    for name, published in PUBLISHED.items():
        img = common.load_gray(f"{common.DATA}/sipi/{name}.png")
        pre = ma.premodify(img)
        _, cap, _, type4 = ma.analyze(pre, ma.set_mask(ma.MA_SET))
        for k, nbits in enumerate((10000, 20000)):
            payload = np.random.RandomState(SEED).randint(0, 2, nbits).astype(np.int32)
            value, ok, _ = ma.run(img, payload)
            rows.append(dict(image=name, payload_bits=nbits, published=published[k], ours=value, reversible=ok,
                             capacity=int(cap.sum()), type4=type4))
            shown = f"{value:.2f} dB (reversible: {ok})" if value else "capacity not reached"
            print(f"{name:<9} {nbits:>6} bits: ours {shown}, published {published[k]:.2f} dB, "
                  f"total capacity {int(cap.sum())}")
    pd.DataFrame(rows).to_csv(common.result_path("e3_ma_reproduction.csv"), index=False)
