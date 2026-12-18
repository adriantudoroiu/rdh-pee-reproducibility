"""Multi-predictor MPE of Hiary, Jafar and Hiary (2017), reimplemented from the paper.

Predictors Median (8 neighbours), WES, A4N, MED; per pixel the first one with prediction error in {0, -1} is used and
its index goes into the predictor map PM. Floor rounding for all averaging predictors (printed only for WES).
The original paper does not count PM in the capacity; pm_bits() gives lower bounds on its size.
"""
import numpy as np
from numba import njit


@njit(cache=True)
def _preds(img, i, j):
    N = img[i - 1, j]; S = img[i + 1, j]; W = img[i, j - 1]; E = img[i, j + 1]
    NW = img[i - 1, j - 1]; NE = img[i - 1, j + 1]; SW = img[i + 1, j - 1]; SE = img[i + 1, j + 1]
    v = np.array([N, S, W, E, NW, NE, SW, SE])
    v.sort()
    p0 = (v[3] + v[4]) // 2
    d1 = abs(S - W) + abs(E - W) + abs(N - W)
    d2 = abs(W - S) + abs(E - S) + abs(N - S)
    d3 = abs(W - E) + abs(S - E) + abs(N - E)
    d4 = abs(W - N) + abs(E - N) + abs(S - N)
    if d1 == 0 or d2 == 0 or d3 == 0 or d4 == 0:
        sm = 0.0; c = 0
        if d1 == 0: sm += W; c += 1
        if d2 == 0: sm += S; c += 1
        if d3 == 0: sm += E; c += 1
        if d4 == 0: sm += N; c += 1
        p1 = int(np.floor(sm / c))
    else:
        u1 = 1.0 / d1; u2 = 1.0 / d2; u3 = 1.0 / d3; u4 = 1.0 / d4
        p1 = int(np.floor((u1 * W + u2 * S + u3 * E + u4 * N) / (u1 + u2 + u3 + u4)))
    p2 = (N + S + W + E) // 4
    mx = max(W, N); mn = min(W, N)
    if NW >= mx:
        p3 = mn
    elif NW <= mn:
        p3 = mx
    else:
        p3 = W + N - NW
    return p0, p1, p2, p3


@njit(cache=True)
def hiary_embed(img, bits, fixed):
    """Embeds in place. fixed < 0: multi-predictor with PM; fixed in 0..3: that predictor only.

    Returns (nemb, last_i, last_j, PM).
    """
    h, w = img.shape
    nb = bits.shape[0]
    pm = -np.ones((h, w), np.int8)
    idx = 0
    li = -1; lj = -1
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            if idx >= nb:
                return idx, li, lj, pm
            x = img[i, j]
            if x == 0 or x == 255:
                continue
            p0, p1, p2, p3 = _preds(img, i, j)
            if fixed >= 0:
                k = fixed
            else:
                k = 0
                if (x - p0 == 0) or (x - p0 == -1):
                    k = 0
                elif (x - p1 == 0) or (x - p1 == -1):
                    k = 1
                elif (x - p2 == 0) or (x - p2 == -1):
                    k = 2
                elif (x - p3 == 0) or (x - p3 == -1):
                    k = 3
            p = p0 if k == 0 else p1 if k == 1 else p2 if k == 2 else p3
            pe = x - p
            pm[i, j] = k
            if pe == -1:
                pe2 = pe - bits[idx]; idx += 1
            elif pe == 0:
                pe2 = pe + bits[idx]; idx += 1
            elif pe < -1:
                pe2 = pe - 1
            else:
                pe2 = pe + 1
            img[i, j] = p + pe2
            li = i; lj = j
    return idx, li, lj, pm


@njit(cache=True)
def hiary_extract(img, pm, li, lj, fixed):
    h, w = img.shape
    out = np.empty(h * w, np.int32); nb = 0
    if li < 0:
        return out[:0]
    for i in range(li, 0, -1):
        jstart = lj if i == li else w - 2
        for j in range(jstart, 0, -1):
            k = pm[i, j]
            if k < 0:
                continue
            p0, p1, p2, p3 = _preds(img, i, j)
            p = p0 if k == 0 else p1 if k == 1 else p2 if k == 2 else p3
            pe2 = img[i, j] - p
            if pe2 < -2:
                pe = pe2 + 1
            elif pe2 == -2:
                pe = pe2 + 1; out[nb] = 1; nb += 1
            elif pe2 == -1 or pe2 == 0:
                pe = pe2; out[nb] = 0; nb += 1
            elif pe2 == 1:
                pe = pe2 - 1; out[nb] = 1; nb += 1
            else:
                pe = pe2 - 1
            img[i, j] = p + pe
    return out[:nb][::-1].copy()


def pm_bits(pm, li, lj, multi):
    """Lower bounds on the size of the predictor map: 2 bits raw, order-0 entropy, entropy given (left, up) symbols."""
    if not multi or li < 0:
        return dict(pm_raw=0, pm_h0=0.0, pm_ctx=0.0)
    h, w = pm.shape
    m = pm.copy().astype(np.int64)
    flat = np.zeros(m.shape, bool); flat[1:li, 1:w - 1] = True; flat[li, 1:lj + 1] = True
    flat &= (m >= 0)
    sym = m[flat]
    cnt = np.bincount(sym, minlength=4).astype(float)
    pr = cnt[cnt > 0] / cnt.sum()
    h0 = float(-(pr * np.log2(pr)).sum() * len(sym))
    left = np.where(np.roll(m, 1, axis=1) < 0, 0, np.roll(m, 1, axis=1))[flat]
    up = np.where(np.roll(m, 1, axis=0) < 0, 0, np.roll(m, 1, axis=0))[flat]
    ctx = left * 4 + up
    hc = 0.0
    for c in np.unique(ctx):
        s = sym[ctx == c]
        cc = np.bincount(s, minlength=4).astype(float); q = cc[cc > 0] / cc.sum()
        hc += -(q * np.log2(q)).sum() * len(s)
    return dict(pm_raw=2 * len(sym), pm_h0=h0, pm_ctx=float(hc))
