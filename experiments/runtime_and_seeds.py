"""Running time and payload-seed sensitivity (added in the revision).

time:   encoder (with the parameter search) and decoder of each engine, one process, 20 BOSSbase images, after a
        warm-up run for the Numba compilation.
seeds:  two-layer (MEAN, BEST-SINGLE, COND-OPT) and PVO / IPVO on Kodak and USC-SIPI with five payloads (seeds
        100-104); change of the PSNR and of the gains with the payload bits.

Usage:  python experiments/runtime_and_seeds.py time | seeds
Output: results/runtime.csv, results/payload_seeds.csv
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common
from e2_two_layer import METHODS as TL_METHODS
from rdh import ma2015 as ma
from rdh import pvo, real_ma, real_raster, real_twolayer
from rdh import twolayer as tl
from rdh.common import psnr

TL_NAMES = list(TL_METHODS)
TL_CANDS = [TL_METHODS[k] for k in TL_NAMES]


def timed(f, *a):
    t = time.perf_counter()
    out = f(*a)
    return out, time.perf_counter() - t


def time_image(img):
    rows = []
    n = img.size
    p10 = np.random.RandomState(7).randint(0, 2, int(0.1 * n)).astype(np.int32)
    p30 = np.random.RandomState(7).randint(0, 2, int(0.3 * n)).astype(np.int32)
    p10k = np.random.RandomState(7).randint(0, 2, 10000).astype(np.int32)

    (st, info), te = timed(real_raster.encode, img, p10, real_raster.COND)
    if st is not None:
        (rec, pl), td = timed(real_raster.decode, st)
        rows.append(("Raster PEE, COND (real bitstream)", "0.1 bpp", te, td, np.array_equal(rec, img)))
    for m in ("MEAN", "COND-OPT"):
        (st, info), te = timed(real_twolayer.embed, img, p30, TL_NAMES.index(m), TL_METHODS[m])
        if st is not None:
            (rec, pl), td = timed(real_twolayer.decode, st, TL_CANDS)
            rows.append((f"Two-layer, {m} (real bitstream)", "0.3 bpp", te, td, np.array_equal(rec, img)))
    img64 = img.astype(np.int64)
    (st, info), te = timed(real_ma.encode, img64, p10k, ma.MA_SET)
    if st is not None:
        (rec, pl), td = timed(real_ma.decode, st)
        rows.append(("Ma et al. [8] (real bitstream)", "10,000 bits", te, td, np.array_equal(rec, img64)))
    for mode, name in ((pvo.PVO, "PVO"), (pvo.IPVO, "IPVO")):
        r, tt = timed(pvo.run, img64, 10000, mode, 7, True)
        if r is not None:
            rows.append((f"{name} (encoder + decoder)", "10,000 bits", tt, np.nan, bool(r["exact"])))
    return rows


def run_time():
    files = common.dataset_files("boss")[:20]
    time_image(common.load_gray(files[0]))          # warm-up (Numba)
    out = []
    for f in files:
        for r in time_image(common.load_gray(f)):
            out.append(dict(image=common.image_name(f), engine=r[0], payload=r[1], enc_s=r[2], dec_s=r[3], exact=r[4]))
    df = pd.DataFrame(out)
    df.to_csv(common.result_path("runtime.csv"), index=False)
    print(df.groupby(["engine", "payload"])[["enc_s", "dec_s"]].agg(["median", "max"]).round(3).to_string())
    print("exact:", df.exact.all(), len(df))


def seeds_image(path):
    img = common.load_gray(path)
    rows = []
    for seed in range(5):
        for bpp in (0.1, 0.5):
            pl = np.random.RandomState(100 + seed).randint(0, 2, int(bpp * img.size)).astype(np.int32)
            for m in ("MEAN", "BEST-SINGLE", "COND-OPT"):
                st, _ = tl.embed(img, pl, TL_METHODS[m])
                rows.append(dict(image=common.image_name(path), seed=seed, payload=f"{bpp} bpp", method=m,
                                 psnr=psnr(img, st) if st is not None else np.nan))
        for mode, name in ((pvo.PVO, "PVO"), (pvo.IPVO, "IPVO")):
            r = pvo.run(img.astype(np.int64), 10000, mode, 100 + seed, False)
            rows.append(dict(image=common.image_name(path), seed=seed, payload="10,000 bits", method=name,
                             psnr=r["psnr"] if r is not None else np.nan))
    return rows


def run_seeds():
    files = common.dataset_files("kodak") + common.dataset_files("sipi")
    with Pool(common.workers()) as pool:
        df = pd.DataFrame([r for rows in pool.imap(seeds_image, files) for r in rows])
    df.to_csv(common.result_path("payload_seeds.csv"), index=False)
    w = df.pivot_table(index=["image", "payload", "seed"], columns="method", values="psnr")
    spread = df.groupby(["image", "payload", "method"]).psnr.agg(lambda s: s.max() - s.min())
    print("PSNR range over five payloads (dB), mean / max:")
    print(spread.groupby(level=["payload", "method"]).agg(["mean", "max"]).round(4).to_string())
    gains = {"COND-OPT - MEAN": w["COND-OPT"] - w["MEAN"], "COND-OPT - BEST-SINGLE": w["COND-OPT"] - w["BEST-SINGLE"],
             "IPVO - PVO": w["IPVO"] - w["PVO"]}
    for k, g in gains.items():
        g = g.dropna()
        sp = g.groupby(level=["image", "payload"]).agg(lambda s: s.max() - s.min())
        mean_by_seed = g.groupby(level=["payload", "seed"]).mean()
        print(f"{k}: per-image range of the gain mean {sp.mean():.4f} max {sp.max():.4f}; "
              f"mean gain per seed {mean_by_seed.round(4).to_dict()}")


if __name__ == "__main__":
    run_time() if sys.argv[1] == "time" else run_seeds()
