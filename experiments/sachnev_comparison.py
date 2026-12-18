"""Comparison with Sachnev et al. (2009) (Section 4.3).

(a) PSNR of the rhombus predictor on Airplane and Baboon, against Fig. 8 of Sachnev et al.
(b) Sorting by the variance of the four neighbours (our engine) versus Eq. (12) of Sachnev et al.

Usage:  python experiments/sachnev_comparison.py
Output: results/sachnev_sort_sensitivity.csv
"""
import os, sys, time
from multiprocessing import Pool
import numpy as np, pandas as pd
from PIL import Image
from numba import njit
sys.stdout.reconfigure(encoding="utf-8")
import common
from rdh import twolayer as tl
from rdh.common import psnr, location_map_bits


@njit(cache=True)
def sachnev_key(img, rows, cols):
    n = rows.shape[0]
    out = np.empty(n, np.float64)
    for k in range(n):
        i = rows[k]; j = cols[k]
        w = img[i, j - 1]; nn = img[i - 1, j]; e = img[i, j + 1]; s = img[i + 1, j]
        v1 = abs(w - nn); v2 = abs(nn - e); v3 = abs(e - s); v4 = abs(s - w)
        m = (v1 + v2 + v3 + v4) / 4.0
        out[k] = ((v1 - m) ** 2 + (v2 - m) ** 2 + (v3 - m) ** 2 + (v4 - m) ** 2) / 4.0
    return out


def layer(img, parity, mode):
    h, w = img.shape
    rows, cols = tl.layer_coords(h, w, parity)
    var, preds = tl.features(img, rows, cols)
    key = var if mode == "neighbours" else sachnev_key(img, rows, cols)
    return rows, cols, var, preds, np.argsort(key, kind="stable")


def embed(img, payload, candidates, mode):
    st = img.astype(np.int32).copy()
    halves = [len(payload) // 2, len(payload) - len(payload) // 2]
    info, pos = [], 0
    for L, parity in enumerate((0, 1)):
        rows, cols, var, preds, order = layer(st, parity, mode)
        need = halves[L] + tl.HEADER_BITS // 2
        x_sorted = st[rows, cols][order]
        errs = [(sp, (st[rows, cols] - tl.predict(var, preds, sp))[order].astype(np.int64)) for sp in candidates]
        best = None
        for T in range(1, 21):
            valid = (x_sorted >= T) & (x_sorted <= 255 - T)
            lm = location_map_bits(len(x_sorted), int(np.count_nonzero(~valid)))
            for sp, e in errs:
                d, k = tl.expected_cost(e, valid, need + lm, T)
                if k > 0 and (best is None or d < best[0]):
                    best = (d, sp, T, lm, valid)
        if best is None:
            return None, None
        _, sp, T, lm, valid = best
        pred = tl.predict(var, preds, sp)
        npad = tl.HEADER_BITS // 2 + lm
        bits = np.concatenate([payload[pos:pos + halves[L]], np.random.RandomState(L).randint(0, 2, npad)]).astype(np.int32)
        nproc, nemb, over = tl.embed_layer(st, rows, cols, order, pred, T, bits, valid)
        if nemb < len(bits) or len(over):
            return None, None
        info.append(dict(parity=parity, sp=sp, T=T, nproc=int(nproc), valid=valid, npad=int(npad)))
        pos += halves[L]
    return st, info


def extract(st, info, mode):
    rec = st.astype(np.int32).copy()
    parts = []
    for lay in reversed(info):
        rows, cols, var, preds, order = layer(rec, lay["parity"], mode)
        pred = tl.predict(var, preds, lay["sp"])
        b = tl.extract_layer(rec, rows, cols, order, pred, lay["T"], lay["nproc"], ~lay["valid"][:lay["nproc"]])
        parts.append(b[:-lay["npad"]] if lay["npad"] else b)
    return rec, np.concatenate(list(reversed(parts)))


TAUS = [0, 2, 5, 10, 15, 25, 40, 60, 100, 150, 250, 400, 1e9]
METHODS = {"MEAN": [("single", tl.MEAN)],
           "BEST-SINGLE": [("single", p) for p in (tl.MEAN, tl.DIR, tl.MEDN, tl.GRAD)],
           "COND-OPT": [("cond", float(t), tl.MEAN, hi) for t in TAUS for hi in (tl.DIR, tl.GRAD, tl.MEDN)]}


def job(args):
    path, bpp, method, mode = args
    img = np.asarray(Image.open(path).convert("L"), dtype=np.int32)
    nb = int(bpp * img.size)
    pay = np.random.RandomState(7).randint(0, 2, nb).astype(np.int32)
    st, info = embed(img, pay, METHODS[method], mode)
    if st is None:
        return dict(image=os.path.basename(path), bpp=bpp, method=method, mode=mode, psnr=np.nan, ok=None)
    rec, ext = extract(st, info, mode)
    return dict(image=os.path.basename(path), bpp=bpp, method=method, mode=mode, psnr=psnr(img, st),
                ok=bool(np.array_equal(rec, img) and np.array_equal(ext[:nb], pay)))


if __name__ == "__main__":
    t0 = time.time()
    # (a) Airplane and Baboon, rhombus mean, both sorting measures
    A = [(os.path.join(common.DATA, "sipi", f"{n}.png"), b, "MEAN", m) for n in ("airplane", "baboon")
         for b in (0.05, 0.1, 0.2, 0.3, 0.5, 0.7) for m in ("neighbours", "sachnev")]
    files = common.dataset_files("kodak") + common.dataset_files("sipi")
    B = [(f, b, me, mo) for f in files for b in (0.1, 0.3, 0.5) for me in METHODS for mo in ("neighbours", "sachnev")]
    with Pool(common.workers()) as pool:
        ra = pool.map(job, A)
        rb = pool.map(job, B, chunksize=2)
    a = pd.DataFrame(ra)
    print("(a) PSNR rhombus mean (dB):")
    print(a.pivot_table(index=["image", "bpp"], columns="mode", values="psnr").round(2).to_string())
    b = pd.DataFrame(rb)
    b.to_csv(common.result_path("sachnev_sort_sensitivity.csv"), index=False)
    print(f"\n(b) Kodak+SIPI, {b.image.nunique()} images; reversible: {b.ok.dropna().astype(bool).mean()*100:.1f}% of {b.ok.notna().sum()}")
    w = b.pivot_table(index=["image", "bpp"], columns=["mode", "method"], values="psnr").dropna()
    for bpp in (0.1, 0.3, 0.5):
        s = w.xs(bpp, level="bpp")
        line = [f"{bpp} bpp n={len(s)}"]
        for mo in ("neighbours", "sachnev"):
            line.append(f"[{mo}] COND-OPT-MEAN {(s[(mo,'COND-OPT')]-s[(mo,'MEAN')]).mean():+.3f} "
                        f"COND-OPT-BEST {(s[(mo,'COND-OPT')]-s[(mo,'BEST-SINGLE')]).mean():+.3f}")
        line.append(f"MEAN sachnev-neighbours {(s[('sachnev','MEAN')]-s[('neighbours','MEAN')]).mean():+.3f}")
        print("  " + " | ".join(line))
    print(f"time {time.time()-t0:.0f} s")
