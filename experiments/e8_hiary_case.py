"""E8: the multi-predictor scheme of Hiary et al. (2017) and its uncounted predictor map (Section 5.9).

Capacity with the multi-predictor rule and with each single predictor, lower bounds on the predictor map, and PSNR at
0.05-0.3 bpp against the rhombus two-layer scheme (predictor map not charged, as in the original paper).

Usage:  python experiments/e8_hiary_case.py sipi|kodak
        python experiments/e8_hiary_case.py table
Output: results/e8_hiary_<set>.csv, results/e8_hiary_table.csv
"""
import os
import sys

import numpy as np
import pandas as pd

import common
from rdh import hiary as H
from rdh import twolayer as tl
from rdh.common import psnr

BPPS = [0.05, 0.1, 0.2, 0.3]


def run_image(path):
    img = common.load_gray(path).astype(np.int64)
    name = os.path.splitext(os.path.basename(path))[0]
    size = img.size
    rows = []
    for fixed, lab in ((-1, "HIARY-multi"), (0, "MPE-Median"), (1, "MPE-WES"), (2, "MPE-A4N"), (3, "MPE-MED")):
        st = img.astype(np.int32).copy()
        bits = np.random.RandomState(3).randint(0, 2, size).astype(np.int32)
        nemb, li, lj, pm = H.hiary_embed(st, bits, fixed)
        rec = st.copy()
        ext = H.hiary_extract(rec, pm, li, lj, fixed)
        ok = bool(np.array_equal(rec, img) and np.array_equal(ext, bits[:nemb]))
        nsk = int(((img == 0) | (img == 255)).sum())
        rows.append(dict(image=name, method=lab, bpp=nemb / size, mode="max", psnr=psnr(img, st), ok=ok,
                         **H.pm_bits(pm, li, lj, fixed < 0), loc_bits=nsk * int(np.ceil(np.log2(size)))))
    for bpp in BPPS:
        n = int(bpp * size)
        payload = np.random.RandomState(7).randint(0, 2, n).astype(np.int32)
        st0, _ = tl.embed(img, payload, [("single", tl.MEAN)])
        rows.append(dict(image=name, method="MEAN", bpp=bpp, mode="fixed", psnr=psnr(img, st0) if st0 is not None else np.nan,
                         ok=st0 is not None))
        st3 = img.astype(np.int32).copy()
        nemb, li, lj, pm = H.hiary_embed(st3, payload, -1)
        if nemb < n:
            rows.append(dict(image=name, method="HIARY-multi", bpp=bpp, mode="fixed", psnr=np.nan, ok=False))
        else:
            rec = st3.copy(); ext = H.hiary_extract(rec, pm, li, lj, -1)
            rows.append(dict(image=name, method="HIARY-multi", bpp=bpp, mode="fixed", psnr=psnr(img, st3),
                             ok=bool(np.array_equal(rec, img) and np.array_equal(ext, payload)), **H.pm_bits(pm, li, lj, True)))
    return rows


def table():
    out = []
    for ds, lab in (("sipi", "USC-SIPI"), ("kodak", "Kodak")):
        d = pd.read_csv(common.result_path(f"e8_hiary_{ds}.csv"))
        N = 512 * 512 if ds == "sipi" else 768 * 512
        mx = d[(d.method == "HIARY-multi") & (d["mode"] == "max")]
        raw = mx.bpp * N
        net = raw - mx.pm_ctx - mx.loc_bits.fillna(0)
        r = dict(set=lab, n=len(mx), cap_multi_bpp=mx.bpp.mean(),
                 cap_best_single_bpp=max(d[(d.method == m) & (d["mode"] == "max")].bpp.mean() for m in ("MPE-Median", "MPE-WES", "MPE-A4N", "MPE-MED")),
                 psnr_at_cap=mx.psnr.mean(), pm_ratio_median=(mx.pm_ctx / raw).median(), pm_ratio_min=(mx.pm_ctx / raw).min(),
                 pm_ratio_max=(mx.pm_ctx / raw).max(), net_positive=int((net > 0).sum()))
        fx = d[d["mode"] == "fixed"].pivot_table(index=["image", "bpp"], columns="method", values="psnr").reset_index()
        for b in (0.05, 0.1, 0.3):
            s = fx[np.isclose(fx.bpp, b)][["HIARY-multi", "MEAN"]].dropna()
            dd = s["HIARY-multi"] - s["MEAN"]
            r[f"dpsnr_unpaid_{b}"] = dd.mean(); r[f"dpsnr_unpaid_med_{b}"] = dd.median(); r[f"n_{b}"] = len(s)
        out.append(r)
    t = pd.DataFrame(out); t.to_csv(common.result_path("e8_hiary_table.csv"), index=False)
    print(t.round(3).T.to_string())


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(); sys.exit()
    ds = sys.argv[1]
    rows = []
    for f in common.dataset_files(ds):
        rows += run_image(f)
    df = pd.DataFrame(rows)
    df.to_csv(common.result_path(f"e8_hiary_{ds}.csv"), index=False)
    print(ds, "decoded exactly:", int(df.ok.sum()), "/", int(df.psnr.notna().sum()))
