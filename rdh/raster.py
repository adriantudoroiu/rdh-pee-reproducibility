"""Single-pass raster prediction-error expansion.

Pixels in raster order (no first row, first or last column); e = x - p is expanded to 2e + b if -T <= e < T and
shifted by T otherwise. Pixels with x < T or x > 255 - T are skipped and recorded in a location map.

stop=True   embedding stops after the last payload bit
stop=False  remaining pixels are still shifted (as in implementations that always scan the whole image)

Predictors: MED, GAP, CMEAN = (N + W + NW + NE) / 4, and COND (CMEAN if var{N, W, NW, NE} <= tau, else MED).
"""
import numpy as np
from numba import njit

from .common import location_map_bits

MED, GAP, CMEAN, COND = 0, 1, 2, 3
PREDICTORS = {"MED": MED, "GAP": GAP, "CMEAN": CMEAN, "COND": COND}


@njit(cache=True)
def _round_clip(v):
    """Round half to even (as Python's round()) and clip to [0, 255]."""
    f = np.floor(v)
    d = v - f
    if d > 0.5:
        r = f + 1
    elif d < 0.5:
        r = f
    else:
        r = f if f % 2 == 0 else f + 1
    return min(255, max(0, int(r)))


@njit(cache=True)
def predict(img, i, j, pid, tau):
    """Prediction of pixel (i, j) from its causal neighbourhood."""
    width = img.shape[1]
    n = img[i - 1, j]
    w = img[i, j - 1]
    nw = img[i - 1, j - 1]
    ne = img[i - 1, min(j + 1, width - 1)]

    if pid == COND:
        mu = (n + w + nw + ne) / 4.0
        var = ((n - mu) ** 2 + (w - mu) ** 2 + (nw - mu) ** 2 + (ne - mu) ** 2) / 4.0
        if var <= tau:
            return _round_clip(mu)
        pid = MED

    if pid == MED:
        if nw >= max(n, w):
            return min(n, w)
        if nw <= min(n, w):
            return max(n, w)
        return _round_clip(float(n + w - nw))

    if pid == CMEAN:
        return _round_clip((n + w + nw + ne) / 4.0)

    # GAP (Wu and Memon, CALIC)
    nn = img[max(i - 2, 0), j]
    ww = img[i, max(j - 2, 0)]
    nne = img[max(i - 2, 0), min(j + 1, width - 1)]
    dh = abs(w - ww) + abs(n - nw) + abs(n - ne)
    dv = abs(w - nw) + abs(n - nn) + abs(ne - nne)
    if dv - dh > 80:
        p = float(w)
    elif dv - dh < -80:
        p = float(n)
    else:
        p = (n + w) / 2.0 + (ne - nw) / 4.0
        if dv - dh > 32:
            p = (p + w) / 2
        elif dv - dh > 8:
            p = (3 * p + w) / 4
        elif dv - dh < -32:
            p = (p + n) / 2
        elif dv - dh < -8:
            p = (3 * p + n) / 4
    return _round_clip(p)


@njit(cache=True)
def prediction_errors(img, pid, tau):
    """Prediction errors of the cover image, in raster order (used to choose T before embedding)."""
    h, w = img.shape
    out = np.empty((h - 1) * (w - 2), np.int32)
    k = 0
    for i in range(1, h):
        for j in range(1, w - 1):
            out[k] = img[i, j] - predict(img, i, j, pid, tau)
            k += 1
    return out


@njit(cache=True)
def embed(img, pid, tau, T, bits, stop):
    """Embed bits with threshold T, skipping location-map pixels. Returns (marked image, bits embedded)."""
    h, w = img.shape
    st = img.copy()
    idx = 0
    nb = bits.shape[0]
    for i in range(1, h):
        for j in range(1, w - 1):
            if stop and idx >= nb:
                return st, idx
            x0 = img[i, j]
            if x0 < T or x0 > 255 - T:
                continue
            p = predict(st, i, j, pid, tau)
            e = st[i, j] - p
            if -T <= e < T:
                if idx < nb:
                    st[i, j] = p + 2 * e + bits[idx]
                    idx += 1
                else:
                    # no stop rule: keep shifting after the last bit
                    st[i, j] = p + (e + T if e >= 0 else e - T)
            else:
                st[i, j] = p + (e + T if e >= T else e - T)
    return st, idx


def decode(st, valid, pid, tau, T, last_i, last_j):
    """Decode in reverse raster order from the stop position. Returns (recovered image, bits)."""
    h, w = st.shape
    rec = st.copy()
    out = []
    started = False
    for i in range(h - 1, 0, -1):
        for j in range(w - 2, 0, -1):
            if not started:
                if (i, j) != (last_i, last_j):
                    continue
                started = True
            if not valid[i, j]:
                continue
            p = predict(rec, i, j, pid, tau)
            e2 = int(rec[i, j]) - p
            if -2 * T <= e2 < 2 * T:
                out.append(e2 & 1)
                rec[i, j] = p + (e2 >> 1)
            elif e2 >= 2 * T:
                rec[i, j] = p + e2 - T
            else:
                rec[i, j] = p + e2 + T
    return rec, np.array(out[::-1], np.int32)


def location_map_size(img, T):
    """Size in bits of the compressed location map for threshold T."""
    x = img[1:, 1:-1]
    return location_map_bits(x.size, int(np.count_nonzero((x < T) | (x > 255 - T))))


def initial_threshold(img, pid, tau, nbits):
    """Smallest T (up to 50) whose estimated capacity covers payload and location map.

    Returns (T, location-map bits) or (None, None).
    """
    e = prediction_errors(img, pid, tau)
    x = img[1:, 1:-1].reshape(-1)
    for t in range(1, 51):
        valid = (x >= t) & (x <= 255 - t)
        lm = location_map_bits(x.size, int(np.count_nonzero(~valid)))
        if np.count_nonzero(valid & (e >= -t) & (e < t)) >= nbits + lm:
            return t, lm
    return None, None
