"""Two-layer engine closer to Sachnev et al. (2009) (added in the revision).

Two changes against our engine (Section 4.3): cells are sorted by Eq. (12) of Sachnev et al., and the expansion
interval is [Tn, Tp], with Tn and Tp chosen per layer (Tn = -T, Tp = T - 1 is the symmetric rule). Location map and
header as in our engine. Every embedding is decoded and checked.

Usage:  python experiments/sachnev_closer.py kodak,sipi | boss200
Output: results/sachnev_closer_<sets>.csv
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from numba import njit

import common
from rdh import twolayer as tl
from rdh.common import location_map_bits, psnr
from sachnev_comparison import sachnev_key

TAUS = [0, 2, 5, 10, 15, 25, 40, 60, 100, 150, 250, 400, 1e9]
METHODS = {
    "MEAN": [("single", tl.MEAN)],
    "BEST-SINGLE": [("single", p) for p in (tl.MEAN, tl.DIR, tl.MEDN, tl.GRAD)],
    "COND-OPT": [("cond", float(t), tl.MEAN, hi) for t in TAUS for hi in (tl.DIR, tl.GRAD, tl.MEDN)],
}
BPP = (0.1, 0.3, 0.5)
TMAX = 8          # |Tn| and Tp + 1 in 1..TMAX
SEED = 7


@njit(cache=True)
def cost_asym(e_sorted, valid_sorted, need, tn, tp):
    cap = 0
    dist = 0.0
    for k in range(e_sorted.shape[0]):
        if not valid_sorted[k]:
            continue
        e = e_sorted[k]
        if tn <= e <= tp:
            cap += 1
            dist += e * e + e + 0.5
        elif e > tp:
            dist += (tp + 1) * (tp + 1)
        else:
            dist += tn * tn
        if cap >= need:
            return dist, k + 1
    return np.inf, -1


@njit(cache=True)
def embed_asym(img, rows, cols, order, pred, tn, tp, bits, valid_sorted):
    nb = bits.shape[0]
    n = order.shape[0]
    idx = 0
    k = 0
    bad = 0
    while idx < nb and k < n:
        if not valid_sorted[k]:
            k += 1
            continue
        q = order[k]
        i = rows[q]
        j = cols[q]
        p = pred[q]
        e = img[i, j] - p
        if tn <= e <= tp:
            nv = p + 2 * e + bits[idx]
            idx += 1
        elif e > tp:
            nv = p + e + tp + 1
        else:
            nv = p + e + tn
        if nv < 0 or nv > 255:
            bad += 1
        img[i, j] = nv
        k += 1
    return k, idx, bad


@njit(cache=True)
def extract_asym(img, rows, cols, order, pred, tn, tp, n_processed, skip):
    bits = np.empty(n_processed, np.int32)
    nb = 0
    for k in range(n_processed):
        if skip[k]:
            continue
        q = order[k]
        i = rows[q]
        j = cols[q]
        p = pred[q]
        e2 = img[i, j] - p
        if 2 * tn <= e2 <= 2 * tp + 1:
            bits[nb] = e2 & 1
            nb += 1
            img[i, j] = p + (e2 >> 1)
        elif e2 > 2 * tp + 1:
            img[i, j] = p + e2 - tp - 1
        else:
            img[i, j] = p + e2 - tn
    return bits[:nb]


def layer_geometry(img, parity):
    h, w = img.shape
    rows, cols = tl.layer_coords(h, w, parity)
    var, preds = tl.features(img, rows, cols)
    order = np.argsort(sachnev_key(img, rows, cols), kind="stable")
    return rows, cols, var, preds, order


def embed(img, payload, candidates):
    st = img.astype(np.int32).copy()
    halves = [len(payload) // 2, len(payload) - len(payload) // 2]
    info, pos = [], 0
    for layer, parity in enumerate((0, 1)):
        rows, cols, var, preds, order = layer_geometry(st, parity)
        need = halves[layer] + tl.HEADER_BITS // 2
        x_sorted = st[rows, cols][order]
        errs = [(sp, (st[rows, cols] - tl.predict(var, preds, sp))[order].astype(np.int64)) for sp in candidates]
        best = None
        for a in range(1, TMAX + 1):            # tn = -a
            for b in range(1, TMAX + 1):        # tp = b - 1
                valid = (x_sorted >= a) & (x_sorted <= 255 - b)
                lm = location_map_bits(len(x_sorted), int(np.count_nonzero(~valid)))
                for sp, e in errs:
                    d, k = cost_asym(e, valid, need + lm, -a, b - 1)
                    if k > 0 and (best is None or d < best[0]):
                        best = (d, sp, -a, b - 1, lm, valid)
        if best is None:
            return None, None
        _, sp, tn, tp, lm, valid = best
        pred = tl.predict(var, preds, sp)
        npad = tl.HEADER_BITS // 2 + lm
        bits = np.concatenate([payload[pos:pos + halves[layer]],
                               np.random.RandomState(layer).randint(0, 2, npad)]).astype(np.int32)
        nproc, nemb, bad = embed_asym(st, rows, cols, order, pred, tn, tp, bits, valid)
        if nemb < len(bits) or bad:
            return None, None
        info.append(dict(parity=parity, sp=sp, tn=tn, tp=tp, nproc=int(nproc), valid=valid, npad=int(npad)))
        pos += halves[layer]
    return st, info


def extract(st, info):
    rec = st.astype(np.int32).copy()
    parts = []
    for lay in reversed(info):
        rows, cols, var, preds, order = layer_geometry(rec, lay["parity"])
        pred = tl.predict(var, preds, lay["sp"])
        skip = ~lay["valid"][:lay["nproc"]]
        bits = extract_asym(rec, rows, cols, order, pred, lay["tn"], lay["tp"], lay["nproc"], skip)
        parts.append(bits[:-lay["npad"]] if lay["npad"] else bits)
    return rec, np.concatenate(list(reversed(parts)))


def process(path):
    img = common.load_gray(path)
    rows = []
    for bpp in BPP:
        nbits = int(bpp * img.size)
        payload = np.random.RandomState(SEED).randint(0, 2, nbits).astype(np.int32)
        for method, cand in METHODS.items():
            for engine in ("ours", "closer"):
                if engine == "ours":
                    st, info = tl.embed(img, payload, cand)
                    ok = st is not None and (lambda r: np.array_equal(r[0], img) and np.array_equal(r[1][:nbits], payload))(tl.extract(st, info))
                else:
                    st, info = embed(img, payload, cand)
                    ok = st is not None and (lambda r: np.array_equal(r[0], img) and np.array_equal(r[1][:nbits], payload))(extract(st, info))
                rows.append(dict(image=common.image_name(path), bpp=bpp, method=method, engine=engine,
                                 psnr=psnr(img, st) if st is not None else np.nan, exact=bool(ok) if st is not None else None))
    return rows


if __name__ == "__main__":
    arg = sys.argv[1]
    if arg == "boss200":
        files = common.dataset_files("boss")[:200]
    else:
        files = [f for d in arg.split(",") for f in common.dataset_files(d)]
    t0 = time.time()
    with Pool(common.workers()) as pool:
        out = [r for rows in pool.imap(process, files) for r in rows]
    df = pd.DataFrame(out)
    df.to_csv(common.result_path(f"sachnev_closer_{arg.replace(',', '_')}.csv"), index=False)
    print(f"{len(files)} images, {time.time() - t0:.0f} s; exact: {df.exact.sum()} / {df.exact.notna().sum()}")
    w = df.pivot_table(index=["image", "bpp", "engine"], columns="method", values="psnr").dropna()
    w["sw_best"] = w["COND-OPT"] - w["BEST-SINGLE"]
    w["sw_mean"] = w["COND-OPT"] - w["MEAN"]
    print(w.groupby(level=["bpp", "engine"])[["MEAN", "sw_best", "sw_mean"]].agg(["mean", "size"]).round(3).to_string())
