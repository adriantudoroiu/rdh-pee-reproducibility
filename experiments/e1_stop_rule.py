"""E1: raster PEE with and without stopping after the last payload bit (Section 5.1).

Payloads 0.10, 0.25, 0.50 bpp; predictors MED, GAP, CMEAN, COND (tau = 25). T is the smallest threshold at which
the payload and location map fit with the stop rule, and the same T is used for both rules.

Usage:  python experiments/e1_stop_rule.py boss|bossR|kodak|sipi
Output: results/e1_raster_<dataset>.csv
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common
from rdh import raster
from rdh.common import psnr

PAYLOADS_BPP = (0.1, 0.25, 0.5)
TAU = 25.0
SEED = 42


def find_threshold(img, pid, nbits):
    """Smallest T, searched upwards from the cover-image estimate, at which the payload fits."""
    t0, _ = raster.initial_threshold(img, pid, TAU, nbits)
    if t0 is None:
        return None, None
    # the estimate uses cover predictions; the encoder predicts from marked pixels, so it can be optimistic
    for t in range(t0, min(t0 + 8, 51)):
        lm = raster.location_map_size(img, t)
        bits = np.random.RandomState(SEED).randint(0, 2, size=nbits + lm).astype(np.int32)
        _, n = raster.embed(img, pid, TAU, t, bits, True)
        if n >= len(bits):
            return t, lm
    return None, None


def process(path):
    from skimage.metrics import structural_similarity

    img = common.load_gray(path)
    name = common.image_name(path)
    rows = []
    for bpp in PAYLOADS_BPP:
        nbits = int(bpp * img.size)
        for pname, pid in raster.PREDICTORS.items():
            T, lm = find_threshold(img, pid, nbits)
            for stop in (False, True):
                row = dict(image=name, bpp=bpp, predictor=pname, stop=stop, T=T, lm=lm, psnr=np.nan, ssim=np.nan)
                if T is not None:
                    bits = np.random.RandomState(SEED).randint(0, 2, size=nbits + lm).astype(np.int32)
                    st, n = raster.embed(img, pid, TAU, T, bits, stop)
                    if n >= len(bits):
                        row["psnr"] = psnr(img, st)
                        row["ssim"] = structural_similarity(img.astype(np.uint8), st.astype(np.uint8),
                                                            data_range=255)
                rows.append(row)
    return rows


def summary(df):
    w = df.pivot_table(index=["image", "bpp", "stop"], columns="predictor", values="psnr").dropna()
    print("Mean PSNR (dB), images reached by all predictors:")
    print(w.groupby(level=["stop", "bpp"]).mean().round(2).to_string())
    for stop in (False, True):
        for bpp in PAYLOADS_BPP:
            try:
                s = w.xs((bpp, stop), level=["bpp", "stop"])
            except KeyError:
                continue
            print(f"  stop={stop} {bpp} bpp: n={len(s)}  COND-MED {(s.COND - s.MED).mean():+.2f} dB  "
                  f"COND-GAP {(s.COND - s.GAP).mean():+.2f} dB")
    print(f"Location map: {df.lm.mean():.0f} bits on average, at most {df.lm.max():.0f}")


if __name__ == "__main__":
    dataset = sys.argv[1] if len(sys.argv) > 1 else "kodak"
    files = common.dataset_files(dataset)
    rows, t0 = [], time.time()
    with Pool(common.workers()) as pool:
        for k, r in enumerate(pool.imap_unordered(process, files, chunksize=4), 1):
            rows += r
            if k % 200 == 0:
                print(f"  {k}/{len(files)} images, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows).sort_values(["image", "bpp", "predictor", "stop"])
    df.to_csv(common.result_path(f"e1_raster_{dataset}.csv"), index=False)
    summary(df)
