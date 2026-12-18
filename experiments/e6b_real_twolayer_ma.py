"""E6b: real-bitstream two-layer engine and Ma et al. scheme (Sections 4.5, 5.7).

Usage:  python experiments/e6b_real_twolayer_ma.py twolayer|ma kodak|sipi|boss|bossR
Output: results/e6_real_twolayer_<set>.csv, results/e6_real_ma_<set>.csv
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common
from rdh import ma2015 as ma
from rdh import real_ma, real_twolayer
from rdh.common import psnr

USE = ["MEAN", "BEST-SINGLE", "COND-25", "COND-OPT"]


def work_twolayer(path):
    from e2_two_layer import METHODS, PAYLOADS
    names = list(METHODS); cand_lists = [METHODS[k] for k in names]
    img = common.load_gray(path)
    rows = []
    for kind, val in PAYLOADS:
        nbits = int(val) if kind == "bits" else int(val * img.size)
        payload = np.random.RandomState(7).randint(0, 2, size=nbits).astype(np.int32)
        label = f"{val}{'b' if kind == 'bits' else 'bpp'}"
        for m in USE:
            st, info = real_twolayer.embed(img, payload, names.index(m), METHODS[m])
            if st is None:
                rows.append(dict(image=common.image_name(path), payload=label, method=m, psnr=np.nan, exact=None))
                continue
            rec, p = real_twolayer.decode(st, cand_lists)
            rows.append(dict(image=common.image_name(path), payload=label, method=m, psnr=psnr(img, st),
                             exact=bool(np.array_equal(rec, img) and np.array_equal(p, payload)), T1=info["T1"], T2=info["T2"]))
    return rows


def work_ma(path):
    img = common.load_gray(path, np.int64)
    pre = ma.premodify(img)
    preds, ac, x = ma.all_predictions(pre)
    order = np.argsort(ac, kind="stable")
    capcost = {s: ma.set_capacity_cost(preds, x, s, ma.premod_shift(img)) for s in ma.ALL_SETS}
    rows = []
    for pl in (10000, 20000, 0.05, 0.1):
        nbits = int(pl) if pl >= 1 else int(pl * img.size)
        payload = np.random.RandomState(7).randint(0, 2, nbits).astype(np.int32)
        need = nbits + ma.location_map_size(img) + ma.header_size(img)
        best = None
        for s in ma.ALL_SETS:
            d = ma.expected_distortion(*capcost[s], order, ac, need + ma.SET_ID_BITS)
            if d is not None and (best is None or d < best[0]):
                best = (d, s)
        for method, s in (("Ma2015", ma.MA_SET), ("fixed-set", ma.ALT_SET), ("adaptive-set", best[1] if best else None)):
            st = None if s is None else real_ma.encode(img, payload, s)[0]
            if st is None:
                rows.append(dict(image=common.image_name(path), payload=str(pl), method=method, psnr=np.nan, exact=None))
                continue
            rec, p = real_ma.decode(st)
            rows.append(dict(image=common.image_name(path), payload=str(pl), method=method, psnr=psnr(img, st),
                             exact=bool(np.array_equal(rec, img) and np.array_equal(p, payload))))
    return rows


if __name__ == "__main__":
    scheme, ds = sys.argv[1], sys.argv[2]
    work = work_twolayer if scheme == "twolayer" else work_ma
    files = common.dataset_files(ds)
    t0, rows = time.time(), []
    with Pool(common.workers()) as pool:
        for n, r in enumerate(pool.imap_unordered(work, files, chunksize=2), 1):
            rows += r
            if n % 100 == 0:
                print(f"  {n}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(common.result_path(f"e6_real_{scheme}_{ds}.csv"), index=False)
    fit = df[df.psnr.notna()]
    print(scheme, ds, "fit:", len(fit), "of", len(df), "| exact from the marked image alone:", int(fit.exact.sum()), "/", len(fit))
