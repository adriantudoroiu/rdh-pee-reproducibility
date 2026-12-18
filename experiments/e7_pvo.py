"""E7: PVO (Li et al. 2013) and IPVO (Peng et al. 2014) at 10,000 and 20,000 bits (Section 5.8).

Usage:  python experiments/e7_pvo.py kodak|sipi|boss|bossR
        python experiments/e7_pvo.py table      (also needs results/e2_twolayer_<set>.csv)
Output: results/e7_pvo_<set>.csv, results/e7_pvo_table.csv, results/e7_pvo_validation.csv
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common
from rdh import pvo

PAYLOADS = (10000, 20000)
B = 10000
# published PSNR at 10,000 bits as tabulated by Wahed and Nyeem (PLOS ONE 2022, Table 3) for PVO [Li 2013] and IPVO [Peng 2014]
PUB = {"airplane": (62.00, 62.96), "baboon": (53.52, 53.55), "peppers": (58.87, 58.98), "boat": (58.11, 58.27)}


def work(path):
    img = common.load_gray(path, np.int64)
    name = common.image_name(path)
    rows = []
    for nb in PAYLOADS:
        for mode, mname in ((pvo.PVO, "PVO"), (pvo.IPVO, "IPVO")):
            r = pvo.run(img, nb, mode)
            if r is None:
                rows.append(dict(image=name, nbits=nb, method=mname, psnr=np.nan)); continue
            rows.append(dict(image=name, nbits=nb, method=mname, psnr=r["psnr"], psnr_expected=r["psnr_expected"],
                             psnr_nostop_expected=r["psnr_nostop_expected"], exact=r["exact"], n1=r["n1"], n2=r["n2"],
                             T=r["T"], lm_bits=r["lm"], nblocks=r["nblocks"]))
    return rows


def boot(x, seed=2026):
    x = np.asarray(x, float); x = x[~np.isnan(x)]
    if len(x) == 0:
        return (np.nan,) * 3 + (0, np.nan, np.nan)
    m = np.random.default_rng(seed).choice(x, (B, len(x)), replace=True).mean(1)
    return x.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5), len(x), (x > 0.005).mean() * 100, (x < -0.005).mean() * 100


def load(ds):
    d = pd.read_csv(common.result_path(f"e7_pvo_{ds}.csv")); d["image"] = d.image.astype(str)
    return d.pivot_table(index=["image", "nbits"], columns="method", values="psnr").reset_index()


def twolayer(ds):
    """Rhombus two-layer PEE, mean predictor, modelled engine."""
    if ds in ("kodak", "sipi"):
        d = pd.read_csv(common.result_path("e2_twolayer_kodak_sipi.csv")); d = d[d.dataset == ds]
    else:
        d = pd.read_csv(common.result_path(f"e2_twolayer_{ds}.csv"))
    d = d[d.payload.isin(["10000b", "20000b"]) & (d.method == "MEAN")].copy()
    d["nbits"] = d.payload.str.replace("b", "").astype(int); d["image"] = d.image.astype(str)
    return d[["image", "nbits", "psnr"]].rename(columns={"psnr": "MEAN"})


def twolayer_real(ds):
    """Rhombus two-layer PEE, mean predictor, real-bitstream engine."""
    d = pd.read_csv(common.result_path(f"e6_real_twolayer_{ds}.csv"))
    d = d[d.payload.isin(["10000b", "20000b"]) & (d.method == "MEAN")].copy()
    d["nbits"] = d.payload.str.replace("b", "").astype(int); d["image"] = d.image.astype(str)
    return d[["image", "nbits", "psnr"]].rename(columns={"psnr": "RHOMBUS_REAL"})


def saturation():
    """Number of pixels equal to 0 or 255 per image (cached in results/saturation_counts.csv)."""
    f = common.result_path("saturation_counts.csv")
    try:
        s = pd.read_csv(f, dtype={"image": str}); return dict(zip(s.image, s.n_sat))
    except FileNotFoundError:
        pass
    out = {}
    for ds in ("kodak", "sipi", "boss", "bossR"):
        for p in common.dataset_files(ds):
            a = common.load_gray(p)
            out[common.image_name(p)] = int(((a == 0) | (a == 255)).sum())
    pd.DataFrame(dict(image=list(out), n_sat=list(out.values()))).to_csv(f, index=False)
    return out


def table():
    s = load("sipi")
    val = [dict(image=im, pvo_pub=p, pvo_ours=s[(s.image == im) & (s.nbits == 10000)].PVO.iloc[0], ipvo_pub=q,
                ipvo_ours=s[(s.image == im) & (s.nbits == 10000)].IPVO.iloc[0]) for im, (p, q) in PUB.items()]
    pd.DataFrame(val).to_csv(common.result_path("e7_pvo_validation.csv"), index=False)
    SAT = saturation()
    rows = []
    for g, dss in {"Kodak + USC-SIPI": ["kodak", "sipi"], "BOSSbase, first 1000": ["boss"], "BOSSbase, random 1000": ["bossR"]}.items():
        P = pd.concat([load(x).merge(twolayer(x), on=["image", "nbits"], how="left").merge(twolayer_real(x), on=["image", "nbits"], how="left") for x in dss])
        P["sat"] = P.image.map(SAT)
        raw = pd.concat([pd.read_csv(common.result_path(f"e7_pvo_{x}.csv")) for x in dss])
        for nb in PAYLOADS:
            q = P[P.nbits == nb]; both = q.dropna(subset=["PVO", "IPVO"])
            r = dict(group=g, nbits=nb, n_total=len(q), n_fit=len(both), ipvo_pvo_median=(both.IPVO - both.PVO).median())
            for k, col in (("ipvo_pvo", both.IPVO - both.PVO), ("pvo_rhombus", (q.PVO - q.MEAN).dropna()),
                           ("ipvo_rhombus", (q.IPVO - q.MEAN).dropna()),
                           ("pvo_rhreal", (q.PVO - q.RHOMBUS_REAL).dropna()), ("ipvo_rhreal", (q.IPVO - q.RHOMBUS_REAL).dropna()),
                           ("ipvo_pvo_nosat", (both.IPVO - both.PVO)[both.sat == 0]),
                           ("ipvo_rhreal_nosat", (q.IPVO - q.RHOMBUS_REAL)[q.sat == 0].dropna())):
                m, lo, hi, n, up, dn = boot(col)
                r.update({k: m, f"{k}_lo": lo, f"{k}_hi": hi, f"{k}_n": n, f"{k}_better": up, f"{k}_worse": dn})
            rr = raw[(raw.nbits == nb) & raw.psnr.notna()]
            for mth in ("PVO", "IPVO"):
                x = rr[rr.method == mth]
                r[f"stop_effect_{mth.lower()}"] = (x.psnr_expected - x.psnr_nostop_expected).mean()
            r["exact"] = int(rr.exact.sum()); r["decoded"] = len(rr)
            if g.startswith("BOSSbase, first") and nb == 10000:
                x = (both.IPVO - both.PVO).values
                rng = np.random.default_rng(0)
                m6 = np.array([rng.choice(x, 6, replace=False).mean() for _ in range(B)])
                r["six_lo"], r["six_hi"] = np.percentile(m6, [2.5, 97.5])
            rows.append(r)
    t = pd.DataFrame(rows); t.to_csv(common.result_path("e7_pvo_table.csv"), index=False)
    print(t.round(3).T.to_string())


if __name__ == "__main__":
    if sys.argv[1] == "table":
        table(); sys.exit()
    ds = sys.argv[1]
    files = common.dataset_files(ds)
    t0 = time.time(); rows = []
    with Pool(common.workers()) as pool:
        for r in pool.imap_unordered(work, files, chunksize=4):
            rows += r
    df = pd.DataFrame(rows).sort_values(["image", "nbits", "method"])
    df.to_csv(common.result_path(f"e7_pvo_{ds}.csv"), index=False)
    ok = df[df.psnr.notna()]
    print(ds, "fit:", len(ok), "of", len(df), "| exact:", int(ok.exact.sum()), "/", len(ok), f"| {time.time() - t0:.0f}s")
