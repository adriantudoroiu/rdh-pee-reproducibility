"""E6: real-bitstream raster PEE (rdh/real_raster.py) versus the modelled engine (Sections 4.5, 5.7).

Each marked image is decoded from the image alone; cover and payload must be recovered exactly.

Usage:  python experiments/e6_real_bitstream.py kodak|sipi|boss|bossR
        python experiments/e6_real_bitstream.py table
Output: results/e6_real_raster_<set>.csv, results/e6_real_vs_model.csv
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

import common
from rdh.real_raster import encode, decode, MED, GAP, CMEAN, COND
from rdh.common import psnr

BPP = (0.1, 0.25)


def work(path):
    img = common.load_gray(path)
    name = common.image_name(path)
    rows = []
    for b in BPP:
        payload = np.random.RandomState(7).randint(0, 2, int(b * img.size)).astype(np.int32)
        for pname, pid in (("MED", MED), ("GAP", GAP), ("CMEAN", CMEAN), ("COND", COND)):
            st, info = encode(img, payload, pid)
            if st is None:
                rows.append(dict(image=name, bpp=b, predictor=pname, fits=False))
                continue
            rec, pl = decode(st)
            rows.append(dict(image=name, bpp=b, predictor=pname, fits=True,
                             exact=bool(np.array_equal(rec, img) and np.array_equal(pl, payload)), psnr=psnr(img, st),
                             T=info["T"], lm_bits=info["lm_bits"], n_flagged=info["n_flagged"], hdr_bits=info["hdr_bits"]))
    return rows


def run(ds):
    files = common.dataset_files(ds)
    t0, rows = time.time(), []
    with Pool(common.workers()) as pool:
        for n, r in enumerate(pool.imap_unordered(work, files, chunksize=4), 1):
            rows += r
            if n % 100 == 0:
                print(f"  {n}/{len(files)} {time.time() - t0:.0f}s", flush=True)
    df = pd.DataFrame(rows)
    df.to_csv(common.result_path(f"e6_real_raster_{ds}.csv"), index=False)
    fit = df[df.fits == True]
    print(ds, "encodings that fit:", len(fit), "of", len(df), "| exact from the marked image alone:", int(fit.exact.sum()), "/", len(fit))


def boot(g, rng):
    g = np.asarray(g)
    b = [rng.choice(g, len(g)).mean() for _ in range(2000)]
    return np.percentile(b, 2.5), np.percentile(b, 97.5)


def table():
    rng = np.random.RandomState(0)
    rows = []
    for ds, label in (("kodak", "Kodak"), ("sipi", "USC-SIPI"), ("boss", "BOSSbase (first 1000)"), ("bossR", "BOSSbase (random 1000)")):
        real = pd.read_csv(common.result_path(f"e6_real_raster_{ds}.csv"), dtype={"image": str})
        mod = pd.read_csv(common.result_path(f"e1_raster_{ds}.csv"), dtype={"image": str})
        mod = mod[mod.stop == True]
        for b in BPP:
            r, m = real[real.bpp == b], mod[mod.bpp == b]
            wr = r.pivot_table(index="image", columns="predictor", values="psnr")
            wm = m.pivot_table(index="image", columns="predictor", values="psnr")
            both = wr.dropna().index.intersection(wm.dropna().index)
            wr, wm = wr.loc[both], wm.loc[both]
            out = dict(collection=label, bpp=b, n_images=r.image.nunique(),
                       reached_model=int(m.dropna(subset=["psnr"]).groupby("image").size().eq(4).sum()),
                       reached_real=int(r[r.fits == True].groupby("image").size().eq(4).sum()), n_both=len(both),
                       exact=f"{int(r[r.fits == True].exact.sum())}/{int((r.fits == True).sum())}")
            lm_m = m[(m.predictor == "COND") & (m.lm > 0)].set_index("image").lm
            lm_r = r[(r.predictor == "COND") & (r.lm_bits > 0)].set_index("image").lm_bits
            com = lm_m.index.intersection(lm_r.index)
            out.update(lm_model_median_common=lm_m.loc[com].median(), lm_real_median_common=lm_r.loc[com].median(), n_lm_common=len(com))
            for nm, w in (("model", wm), ("real", wr)):
                best = w[["MED", "GAP", "CMEAN"]].max(axis=1)
                for ref, v in (("MED", w["MED"]), ("best_single", best)):
                    g = (w["COND"] - v).values
                    lo, hi = boot(g, rng)
                    out[f"{nm}_COND_minus_{ref}"] = g.mean()
                    out[f"{nm}_COND_minus_{ref}_lo"], out[f"{nm}_COND_minus_{ref}_hi"] = lo, hi
            out["psnr_real_minus_model_COND"] = (wr["COND"] - wm["COND"]).mean()
            rows.append(out)
    t = pd.DataFrame(rows)
    t.to_csv(common.result_path("e6_real_vs_model.csv"), index=False)
    print(t.round(3).T.to_string())


if __name__ == "__main__":
    arg = sys.argv[1] if len(sys.argv) > 1 else "kodak"
    table() if arg == "table" else run(arg)
