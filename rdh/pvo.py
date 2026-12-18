"""PVO (Li, Li, Yang and Zeng 2013) and IPVO (Peng, Li and Yang 2014), reimplemented from the papers.

Blocks of n1 x n2 (2..5) in raster order. A block is used if its context complexity (right column and bottom row,
restored before it at the decoder) is below T; blocks with a 0 or 255 are skipped and go into the location map.
The largest pixel is predicted by the second largest, the smallest by the second smallest.
PVO:  d = x_max - x_second; d = 1 carries a bit, d > 1 is shifted, d = 0 unchanged.
IPVO: d = x_u - x_v, u/v the lower/higher position of the two; d in {0, 1} carries a bit, others are shifted.
Embedding stops after the last bit. Block size and T are chosen per image by minimum expected distortion.
"""
import math
import numpy as np
from numba import njit

PVO, IPVO = 0, 1
SIZES = [(a, b) for a in (2, 3, 4, 5) for b in (2, 3, 4, 5)]
HEADER_BITS = 3 + 3 + 12 + 18 + 1          # n1, n2, T, index of the last block, flag for its min side


@njit(cache=True)
def _order(vals, n):
    """Stable ascending order of vals[:n] (by value, then position)."""
    idx = np.arange(n)
    for a in range(1, n):
        k = idx[a]; v = vals[k]; b = a - 1
        while b >= 0 and vals[idx[b]] > v:
            idx[b + 1] = idx[b]; b -= 1
        idx[b + 1] = k
    return idx


@njit(cache=True)
def _context_nl(img, i0, j0, n1, n2):
    s = 0
    c = j0 + n2
    for i in range(i0, i0 + n1):                       # right column, vertical differences (down to the corner)
        s += abs(img[i + 1, c] - img[i, c])
    r = i0 + n1
    for j in range(j0, j0 + n2):                       # bottom row, horizontal differences (up to the corner)
        s += abs(img[r, j + 1] - img[r, j])
    return s


@njit(cache=True)
def _sides(vals, n, mode):
    """Returns (kind_max, kind_min, pmax, pmin): kind 0 = unchanged, 1 = carries a bit, 2 = shifted."""
    o = _order(vals, n)
    pmax = o[n - 1]; psec = o[n - 2]; pmin = o[0]; ps2 = o[1]
    if mode == 0:
        d = vals[pmax] - vals[psec]
        km = 1 if d == 1 else (2 if d > 1 else 0)
        d = vals[ps2] - vals[pmin]
        kn = 1 if d == 1 else (2 if d > 1 else 0)
    else:
        u = min(pmax, psec); v = max(pmax, psec)
        d = vals[u] - vals[v]
        km = 1 if (d == 0 or d == 1) else 2
        s = min(pmin, ps2); t = max(pmin, ps2)
        d = vals[s] - vals[t]
        kn = 1 if (d == 0 or d == 1) else 2
    return km, kn, pmax, pmin


@njit(cache=True)
def block_stats(img, n1, n2, mode):
    """Per block with a full context, in raster order: complexity, capacity (0-2 bits), expected squared error, overflow flag."""
    h, w = img.shape
    nbr = (h - 1) // n1; nbc = (w - 1) // n2
    nb = nbr * nbc
    NL = np.empty(nb, np.int64); cap = np.zeros(nb, np.int64); dist = np.zeros(nb, np.float64); flag = np.zeros(nb, np.bool_)
    dmax_first = np.zeros(nb, np.float64)
    vals = np.empty(n1 * n2, np.int64)
    k = 0
    for bi in range(nbr):
        for bj in range(nbc):
            i0 = bi * n1; j0 = bj * n2
            NL[k] = _context_nl(img, i0, j0, n1, n2)
            q = 0; mx = 0; mn = 255
            for a in range(n1):
                for b in range(n2):
                    v = img[i0 + a, j0 + b]; vals[q] = v; q += 1
                    mx = max(mx, v); mn = min(mn, v)
            if mx == 255 or mn == 0:
                flag[k] = True
            else:
                km, kn, _, _ = _sides(vals, n1 * n2, mode)
                cap[k] = (km == 1) + (kn == 1)
                dmax_first[k] = 0.5 if km == 1 else (1.0 if km == 2 else 0.0)
                dist[k] = dmax_first[k] + (0.5 if kn == 1 else (1.0 if kn == 2 else 0.0))
            k += 1
    return NL, cap, dist, flag


def lm_bits(n_total, n_marked):
    if n_marked == 0:
        return 0
    p = n_marked / n_total
    return int(math.ceil(n_total * (-p * math.log2(p) - (1 - p) * math.log2(1 - p)))) + 2 * int(math.log2(n_total) + 1)


def plan(img, nbits, mode, sizes=SIZES, nT=120):
    """Choose (n1, n2, T) with minimum expected squared error for nbits plus auxiliary bits.

    Returns a dict (also with the error without stop rule) or None.
    """
    img = img.astype(np.int64)
    best = None
    for (n1, n2) in sizes:
        NL, cap, dist, flag = block_stats(img, n1, n2, mode)
        if len(NL) == 0:
            continue
        Ts = np.unique(np.quantile(NL, np.linspace(0, 1, nT)).astype(np.int64) + 1)
        for T in Ts:
            use = NL < T
            ok = use & ~flag
            cc = np.cumsum(np.where(ok, cap, 0))
            if cc[-1] < nbits:
                continue
            need = nbits + HEADER_BITS
            for _ in range(3):
                e = int(np.searchsorted(cc, need))
                if e >= len(cc):
                    break
                need2 = nbits + HEADER_BITS + lm_bits(int(use[:e + 1].sum()), int((use & flag)[:e + 1].sum()))
                if need2 == need:
                    break
                need = need2
            e = int(np.searchsorted(cc, need))
            if e >= len(cc):
                continue
            D = float(np.sum(np.where(ok[:e + 1], dist[:e + 1], 0.0)))
            if best is None or D < best["D"]:
                Dall = float(np.sum(np.where(ok, dist, 0.0) - np.where(ok, 0.5 * cap, 0.0))) + 0.5 * float(np.sum(np.where(ok[:e + 1], cap[:e + 1], 0)))
                best = dict(n1=n1, n2=n2, T=int(T), D=D, D_nostop=Dall, need=need, last=e,
                            lm=need - nbits - HEADER_BITS, nblocks=int(use[:e + 1].sum()))
    return best


@njit(cache=True)
def embed(img, n1, n2, mode, T, bits, flag):
    """Embeds bits (stop rule). Returns (stego, n embedded, index of last block, min side of last block used)."""
    h, w = img.shape
    st = img.copy()
    nbr = (h - 1) // n1; nbc = (w - 1) // n2
    n = n1 * n2
    vals = np.empty(n, np.int64)
    p = 0; nb = bits.shape[0]; last = -1; minused = False
    k = -1
    for bi in range(nbr):
        for bj in range(nbc):
            k += 1
            if p >= nb:
                return st, p, last, minused
            i0 = bi * n1; j0 = bj * n2
            if _context_nl(st, i0, j0, n1, n2) >= T or flag[k]:
                continue
            q = 0
            for a in range(n1):
                for b in range(n2):
                    vals[q] = st[i0 + a, j0 + b]; q += 1
            km, kn, pmax, pmin = _sides(vals, n, mode)
            last = k; minused = False
            if km == 1:
                vals[pmax] += bits[p]; p += 1
            elif km == 2:
                vals[pmax] += 1
            if p < nb:
                minused = True
                if kn == 1:
                    vals[pmin] -= bits[p]; p += 1
                elif kn == 2:
                    vals[pmin] -= 1
            q = 0
            for a in range(n1):
                for b in range(n2):
                    st[i0 + a, j0 + b] = vals[q]; q += 1
    return st, p, last, minused


@njit(cache=True)
def _decode_max(vals, n, mode):
    o = _order(vals, n)
    pmax = o[n - 1]; psec = o[n - 2]
    if mode == 0:
        d = vals[pmax] - vals[psec]
        if d == 1:
            return 0
        if d == 2:
            vals[pmax] -= 1; return 1
        if d > 2:
            vals[pmax] -= 1
        return -1
    if pmax < psec:
        d = vals[pmax] - vals[psec]
        if d == 1:
            return 0
        if d == 2:
            vals[pmax] -= 1; return 1
        vals[pmax] -= 1; return -1
    d = vals[psec] - vals[pmax]
    if d == 0:
        return 0
    if d == -1:
        vals[pmax] -= 1; return 1
    vals[pmax] -= 1; return -1


@njit(cache=True)
def _decode_min(vals, n, mode):
    o = _order(vals, n)
    pmin = o[0]; ps2 = o[1]
    if mode == 0:
        d = vals[ps2] - vals[pmin]
        if d == 1:
            return 0
        if d == 2:
            vals[pmin] += 1; return 1
        if d > 2:
            vals[pmin] += 1
        return -1
    if pmin < ps2:
        d = vals[pmin] - vals[ps2]
        if d == 0:
            return 0
        if d == -1:
            vals[pmin] += 1; return 1
        vals[pmin] += 1; return -1
    d = vals[ps2] - vals[pmin]
    if d == 1:
        return 0
    if d == 2:
        vals[pmin] += 1; return 1
    vals[pmin] += 1; return -1


@njit(cache=True)
def decode(st, n1, n2, mode, T, last, minused, flag):
    """Decodes given the auxiliary information (block size, T, last block, its min-side flag, overflow map)."""
    h, w = st.shape
    rec = st.copy()
    nbc = (w - 1) // n2
    n = n1 * n2
    vals = np.empty(n, np.int64)
    out = np.empty(2 * (last + 1) + 2, np.int64); m = 0
    for k in range(last, -1, -1):
        bi = k // nbc; bj = k % nbc
        i0 = bi * n1; j0 = bj * n2
        if _context_nl(rec, i0, j0, n1, n2) >= T or flag[k]:
            continue
        q = 0
        for a in range(n1):
            for b in range(n2):
                vals[q] = rec[i0 + a, j0 + b]; q += 1
        if k != last or minused:
            r = _decode_min(vals, n, mode)
            if r >= 0:
                out[m] = r; m += 1
        r = _decode_max(vals, n, mode)
        if r >= 0:
            out[m] = r; m += 1
        q = 0
        for a in range(n1):
            for b in range(n2):
                rec[i0 + a, j0 + b] = vals[q]; q += 1
    return rec, out[:m][::-1].copy()


def run(img, nbits, mode, seed=7, check=True):
    """Plans, embeds nbits random payload bits plus auxiliary bits, decodes. Returns dict with PSNR and exactness."""
    img = img.astype(np.int64)
    pl = plan(img, nbits, mode)
    if pl is None:
        return None
    NL, cap, dist, flag = block_stats(img, pl["n1"], pl["n2"], mode)
    bits = np.random.RandomState(seed).randint(0, 2, pl["need"]).astype(np.int64)   # payload + auxiliary bits (modelled)
    st, p, last, minused = embed(img, pl["n1"], pl["n2"], mode, pl["T"], bits, flag)
    if p < len(bits):
        return None
    mse = float(np.mean((st - img) ** 2))
    res = dict(pl, psnr=10 * math.log10(255 ** 2 / mse) if mse > 0 else float("inf"),
               psnr_expected=10 * math.log10(255 ** 2 * img.size / pl["D"]),
               psnr_nostop_expected=10 * math.log10(255 ** 2 * img.size / pl["D_nostop"]))
    if check:
        rec, out = decode(st, pl["n1"], pl["n2"], mode, pl["T"], last, minused, flag)
        res["exact"] = bool(np.array_equal(rec, img) and np.array_equal(out, bits))
    return res
