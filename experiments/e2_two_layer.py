"""E2: predictor switching in the two-layer rhombus scheme with sorting (Section 5.2).

Methods: MEAN (Sachnev et al.), DIR, MEDIAN4, GRAD, COND-25, BEST-SINGLE (best single predictor per layer) and
COND-OPT (tau and alternative predictor optimized). T and the predictor are chosen per layer by minimum expected
distortion. Every embedding is decoded and checked.

Usage:  python experiments/e2_two_layer.py kodak,sipi | boss | bossR
Output: results/e2_twolayer_<datasets>.csv
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common
from rdh import twolayer as tl
from rdh.common import psnr

TAUS = [0, 2, 5, 10, 15, 25, 40, 60, 100, 150, 250, 400, 1e9]
METHODS = {
    "MEAN": [("single", tl.MEAN)],
    "DIR": [("single", tl.DIR)],
    "MEDIAN4": [("single", tl.MEDN)],
    "GRAD": [("single", tl.GRAD)],
    "COND-25": [("cond", 25.0, tl.MEAN, tl.DIR)],
    "BEST-SINGLE": [("single", p) for p in (tl.MEAN, tl.DIR, tl.MEDN, tl.GRAD)],
    "COND-OPT": [("cond", float(t), tl.MEAN, hi) for t in TAUS for hi in (tl.DIR, tl.GRAD, tl.MEDN)],
}
PAYLOADS = [("bits", 10000), ("bits", 20000), ("bpp", 0.1), ("bpp", 0.2), ("bpp", 0.3), ("bpp", 0.5), ("bpp", 0.7)]
PAYLOAD_ORDER = ["10000b", "20000b", "0.1bpp", "0.2bpp", "0.3bpp", "0.5bpp", "0.7bpp"]
SEED = 7


def process(job):
    from skimage.metrics import structural_similarity

    dataset, path = job
    img = common.load_gray(path)
    name = common.image_name(path)
    rows = []
    for kind, value in PAYLOADS:
        nbits = int(value) if kind == "bits" else int(value * img.size)
        label = f"{value}{'b' if kind == 'bits' else 'bpp'}"
        payload = np.random.RandomState(SEED).randint(0, 2, size=nbits).astype(np.int32)
        for method, candidates in METHODS.items():
            st, info = tl.embed(img, payload, candidates)
            row = dict(dataset=dataset, image=name, payload=label, nbits=nbits, method=method, psnr=np.nan)
            if st is not None:
                rec, extracted = tl.extract(st, info)
                layers = info["layers"]
                row.update(
                    psnr=psnr(img, st),
                    ssim=structural_similarity(img.astype(np.uint8), st.astype(np.uint8), data_range=255),
                    ok=bool(np.array_equal(rec, img) and np.array_equal(extracted[:nbits], payload)),
                    overhead=info["overhead_bits"], lm_bits=sum(lay["lm_bits"] for lay in layers),
                    T1=layers[0]["T"], T2=layers[1]["T"],
                    tau1=layers[0]["pred"][1] if layers[0]["pred"][0] == "cond" else None,
                    tau2=layers[1]["pred"][1] if layers[1]["pred"][0] == "cond" else None,
                    pred1=str(layers[0]["pred"]), pred2=str(layers[1]["pred"]))
            rows.append(row)
    return rows


def summary(df):
    print(f"Reversible: {df.ok.dropna().astype(bool).mean() * 100:.2f}% of {df.ok.notna().sum()} embeddings; "
          f"payload not reached: {df.psnr.isna().sum()}")
    w = df.pivot_table(index=["dataset", "image", "payload"], columns="method", values="psnr").dropna()
    print("Mean gain over MEAN (dB), images reached by all methods:")
    for m in METHODS:
        if m != "MEAN":
            g = (w[m] - w["MEAN"]).groupby(level="payload").mean()
            print(f"  {m:<12} " + "  ".join(f"{p}: {g[p]:+.3f}" for p in PAYLOAD_ORDER if p in g.index))


if __name__ == "__main__":
    datasets = sys.argv[1].split(",") if len(sys.argv) > 1 else ["kodak", "sipi"]
    jobs = [(ds, f) for ds in datasets for f in common.dataset_files(ds)]
    out = common.result_path(f"e2_twolayer_{'_'.join(datasets)}.csv")
    rows, t0 = [], time.time()
    with Pool(common.workers()) as pool:
        for k, r in enumerate(pool.imap_unordered(process, jobs, chunksize=2), 1):
            rows += r
            if k % 25 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} images, {time.time() - t0:.0f} s", flush=True)
                pd.DataFrame(rows).to_csv(out, index=False)  # checkpoint for long runs
    df = pd.DataFrame(rows)
    df.to_csv(out, index=False)
    summary(df)
