"""Capacity of the Ma et al. scheme on six gray versions of Baboon (Section 5.3).

Usage:  python experiments/baboon_versions.py <path to the color file 4.2.03>
Output: results/baboon_versions.csv
"""
import sys

import numpy as np
import pandas as pd
from PIL import Image

import common
from rdh import ma2015 as ma

a = np.asarray(Image.open(sys.argv[1]).convert("RGB"), dtype=np.float64)
CONV = {
    "BT.601 (PIL L)": lambda a: np.asarray(Image.fromarray(a.astype(np.uint8)).convert("L"), dtype=np.int64),
    "BT.709": lambda a: np.round(0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]).astype(np.int64),
    "mean RGB": lambda a: np.round(a.mean(-1)).astype(np.int64),
    "green channel": lambda a: a[..., 1].astype(np.int64),
    "red channel": lambda a: a[..., 0].astype(np.int64),
    "blue channel": lambda a: a[..., 2].astype(np.int64),
}
rows = []
for name, fn in CONV.items():
    g = np.clip(fn(a), 0, 255)
    est = ma.estimate(g, 10000)
    _, cap, _, _ = ma.analyze(ma.premodify(g), ma.set_mask(ma.MA_SET))
    rows.append(dict(conversion=name, capacity=int(cap.sum()), psnr_10000=round(est["psnr"], 2) if est else np.nan))
df = pd.DataFrame(rows)
df.to_csv(common.result_path("baboon_versions.csv"), index=False)
print(df.to_string(index=False))
