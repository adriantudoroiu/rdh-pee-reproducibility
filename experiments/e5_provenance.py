"""E5: PSNR of Ma et al. at 10,000 bits on differently converted Kodak images (Section 5.5).

Usage:  python experiments/e5_provenance.py      (needs data/kodak_color)
Output: results/e5_provenance.csv
"""
import os

import numpy as np
import pandas as pd
from PIL import Image

import common
from rdh import ma2015 as ma

CONVERSIONS = {
    "PIL L (BT.601)": lambda a: np.asarray(Image.fromarray(a.astype(np.uint8)).convert("L"), dtype=np.int64),
    "BT.601": lambda a: np.round(0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]).astype(np.int64),
    "BT.709": lambda a: np.round(0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]).astype(np.int64),
    "mean RGB": lambda a: np.round(a.mean(-1)).astype(np.int64),
    "green channel": lambda a: a[..., 1].astype(np.int64),
}
MAIN = ["BT.601", "BT.709", "mean RGB"]

if __name__ == "__main__":
    rows = []
    for i in range(1, 25):
        name = f"kodim{i:02d}"
        rgb = np.asarray(Image.open(os.path.join(common.DATA, "kodak_color", f"{name}.png")).convert("RGB"),
                         dtype=np.float64)
        for conv, fn in CONVERSIONS.items():
            gray = np.clip(fn(rgb), 0, 255)
            est = ma.estimate(gray, 10000)
            _, cap, _, _ = ma.analyze(ma.premodify(gray), ma.set_mask(ma.MA_SET))
            rows.append(dict(image=name, conversion=conv, capacity=int(cap.sum()),
                             psnr_10k=round(est["psnr"], 2) if est else np.nan))
    df = pd.DataFrame(rows)
    df.to_csv(common.result_path("e5_provenance.csv"), index=False)

    t = df.pivot_table(index="image", columns="conversion", values="psnr_10k")[MAIN].dropna()
    spread = t.max(axis=1) - t.min(axis=1)
    c = df.pivot_table(index="image", columns="conversion", values="capacity")[MAIN]
    cap_spread = (c.max(axis=1) / c.min(axis=1) - 1) * 100
    print(f"PSNR spread across {MAIN} (n = {len(t)} images reaching 10,000 bits): mean {spread.mean():.2f} dB, "
          f"median {spread.median():.2f} dB, max {spread.max():.2f} dB ({spread.idxmax()})")
    print(f"Capacity spread: mean {cap_spread.mean():.1f}%, max {cap_spread.max():.1f}%")
