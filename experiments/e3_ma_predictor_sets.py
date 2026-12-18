"""E3b: changing the predictor set of Ma et al. (2015) (Section 5.3).

Variants: Ma2015 {MED, GAP, Jiang, AGSP}; fixed-set {MED, AGSP, CMEAN, (N + W)/2}; adaptive-set, the best subset of
the six predictors per image (6 extra bits). PSNR comes from the exact expected distortion; for the first 30 images
Ma2015 and fixed-set are also embedded and decoded.

Usage:  python experiments/e3_ma_predictor_sets.py kodak,sipi | boss | bossR
Output: results/e3_ma_<datasets>.csv, results/e3_ma_stats_<datasets>.csv
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common
from rdh import ma2015 as ma

PAYLOADS = (10000, 20000, 0.05, 0.1)
N_VERIFY = 30


def process(job):
    k, dataset, path = job
    img = common.load_gray(path, np.int64)
    name = common.image_name(path)
    pre = ma.premodify(img)
    preds, ac, x = ma.all_predictions(pre)
    order = np.argsort(ac, kind="stable")
    shift = ma.premod_shift(img)
    capcost = {s: ma.set_capacity_cost(preds, x, s, shift) for s in ma.ALL_SETS}

    stats = []
    smooth = order[: len(order) // 10]
    for label, s in (("Ma2015", ma.MA_SET), ("fixed-set", ma.ALT_SET)):
        sub = preds[list(s)]
        lo, hi = sub.min(0), sub.max(0)
        stats.append(dict(dataset=dataset, image=name, method=label,
                          type4=float(np.mean((lo != hi) & (x > lo) & (x < hi))),
                          capacity=int(capcost[s][0].sum()), interval=float(np.mean(hi - lo)),
                          capacity_smooth10=float(capcost[s][0][smooth].mean())))

    rows = []
    for pl in PAYLOADS:
        nbits = int(pl) if pl >= 1 else int(pl * img.size)
        need = nbits + ma.location_map_size(img) + ma.header_size(img)
        results = {"Ma2015": (ma.expected_distortion(*capcost[ma.MA_SET], order, ac, need), ma.MA_SET),
                   "fixed-set": (ma.expected_distortion(*capcost[ma.ALT_SET], order, ac, need), ma.ALT_SET)}
        best = (None, None)
        for s in ma.ALL_SETS:
            d = ma.expected_distortion(*capcost[s], order, ac, need + ma.SET_ID_BITS)
            if d is not None and (best[0] is None or d < best[0]):
                best = (d, s)
        results["adaptive-set"] = best
        for method, (dist, s) in results.items():
            ok = None
            if k < N_VERIFY and dist is not None and method != "adaptive-set":
                payload = np.random.RandomState(k).randint(0, 2, nbits).astype(np.int32)
                _, ok, _ = ma.run(img.astype(np.int32), payload, s, check=True)
            rows.append(dict(dataset=dataset, image=name, payload=str(pl), method=method,
                             psnr=np.nan if dist is None else ma.psnr_from_distortion(img, dist), ok=ok,
                             set="+".join(ma.NAMES[p] for p in s) if s else None))
    return rows, stats


if __name__ == "__main__":
    datasets = sys.argv[1].split(",") if len(sys.argv) > 1 else ["kodak", "sipi"]
    jobs = [(k, ds, f) for ds in datasets for k, f in enumerate(common.dataset_files(ds))]
    tag = "_".join(datasets)
    rows, stats, t0 = [], [], time.time()
    with Pool(common.workers()) as pool:
        for n, (r, s) in enumerate(pool.imap_unordered(process, jobs, chunksize=4), 1):
            rows += r
            stats += s
            if n % 100 == 0 or n == len(jobs):
                print(f"  {n}/{len(jobs)} images, {time.time() - t0:.0f} s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(common.result_path(f"e3_ma_{tag}.csv"), index=False)
    pd.DataFrame(stats).to_csv(common.result_path(f"e3_ma_stats_{tag}.csv"), index=False)

    print(f"Reversible ({N_VERIFY} images per data set, decoded): "
          f"{df.ok.dropna().astype(bool).mean() * 100:.1f}% of {df.ok.notna().sum()}")
    w = df.pivot_table(index=["dataset", "image", "payload"], columns="method", values="psnr").dropna()
    for m in ("fixed-set", "adaptive-set"):
        d = w[m] - w["Ma2015"]
        g = d.groupby(level="payload").agg(["mean", "size"])
        print(f"{m} - Ma2015: " + "  ".join(f"{p}: {r['mean']:+.3f} dB (n={int(r['size'])})" for p, r in g.iterrows()))
