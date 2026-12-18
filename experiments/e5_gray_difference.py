"""E5b: effect of the gray conversion on the difference between two methods (Section 5.5).

Ma2015 and fixed-set on the 24 Kodak images converted with BT.601, BT.709 and the RGB mean.

Usage:  python experiments/e5_gray_difference.py      (needs data/kodak_color)
Output: results/e5_gray_difference.csv
"""
import glob
import math
import os

import numpy as np
import pandas as pd
from PIL import Image

import common
from rdh import ma2015 as ma

CONV = {
    "BT.601": lambda a: np.asarray(Image.fromarray(a.astype(np.uint8)).convert("L"), dtype=np.int64),
    "BT.709": lambda a: np.round(0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]).astype(np.int64),
    "mean RGB": lambda a: np.round(a.mean(-1)).astype(np.int64),
}


def psnr_pair(img, nbits):
    pre = ma.premodify(img)
    preds, ac, x = ma.all_predictions(pre)
    order = np.argsort(ac, kind="stable")
    shift = ma.premod_shift(img)
    need = nbits + ma.location_map_size(img) + ma.header_size(img)
    out = []
    for s in (ma.MA_SET, ma.ALT_SET):
        d = ma.expected_distortion(*ma.set_capacity_cost(preds, x, s, shift), order, ac, need)
        out.append(np.nan if d is None else ma.psnr_from_distortion(img, d))
    return out


rows = []
for f in sorted(glob.glob(os.path.join(common.DATA, "kodak_color", "*.png"))):
    a = np.asarray(Image.open(f).convert("RGB"), dtype=np.float64)
    for cname, fn in CONV.items():
        g = np.clip(fn(a), 0, 255)
        for pl in (10000, 20000, 0.1):
            n = int(pl) if pl >= 1 else int(pl * g.size)
            m, p = psnr_pair(g, n)
            rows.append(dict(image=common.image_name(f), conversion=cname, payload=str(pl), ma=m, alt=p, diff=p - m))
df = pd.DataFrame(rows)
df.to_csv(common.result_path("e5_gray_difference.csv"), index=False)
for pl in ("10000", "20000", "0.1"):
    d = df[df.payload == pl]
    w = d.pivot_table(index="image", columns="conversion", values="diff").dropna()
    a = d.pivot_table(index="image", columns="conversion", values="ma").dropna()
    sd, sa = w.max(axis=1) - w.min(axis=1), a.max(axis=1) - a.min(axis=1)
    flips = int(((w > 0).any(axis=1) & (w < 0).any(axis=1)).sum())
    print(f"payload {pl}: n={len(w)} mean gain per conversion {w.mean().round(3).to_dict()} | spread of the gain across conversions: "
          f"mean {sd.mean():.3f}, max {sd.max():.3f} dB | spread of Ma's PSNR: mean {sa.mean():.3f}, max {sa.max():.3f} dB | ranking reversals: {flips}")
