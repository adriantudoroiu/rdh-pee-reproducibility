"""Multi-predictor sorting-and-selecting scheme of Ma, Pan, Hu and Wang, JVCIR 28 (2015) 71-82.

Per pixel, the predictors give xmin and xmax:
  type 1  xmin == xmax   histogram shifting around bins 0 and -1
  type 2  x <= xmin      e = x - xmin; e = 0 carries a bit, e < 0 shifted by -1
  type 3  x >= xmax      e = x - xmax; e = 0 carries a bit, e > 0 shifted by +1
  type 4  otherwise      unchanged

Pixels with complexity AC <= T_AC are used in raster order, with the stop rule. 0 and 255 are premodified to 1 and
254 (location map). Header and location map are counted in the payload.

Predictors 0-3: MED, GAP, Jiang et al., AGSP (Ma et al.); 4-5: CMEAN = (N + W + NW + NE) / 4, AVG2 = (N + W) / 2.
"""
import itertools
import math

import numpy as np
from numba import njit

from .common import location_map_bits

MED, GAP, JIANG, AGSP, CMEAN, AVG2 = 0, 1, 2, 3, 4, 5
NAMES = ["MED", "GAP", "Jiang", "AGSP", "CMEAN4", "AVG(n,w)"]
N_PRED = 6

MA_SET = (MED, GAP, JIANG, AGSP)            # original set of Ma et al.
ALT_SET = (MED, AGSP, CMEAN, AVG2)          # alternative fixed set studied in the paper
ALL_SETS = [s for r in (1, 2, 3, 4) for s in itertools.combinations(range(N_PRED), r)]
SET_ID_BITS = 6                              # side information when the set is chosen per image


@njit(cache=True)
def _round(v):
    return int(np.floor(v + 0.5))


@njit(cache=True)
def pixel_predictions(img, i, j, out):
    """Fill out[0..N_PRED-1] with the predictions of pixel (i, j); return its complexity AC."""
    width = img.shape[1]
    n = img[i - 1, j]
    w = img[i, j - 1]
    nw = img[i - 1, j - 1]
    nn = img[i - 2, j]
    ww = img[i, j - 2]
    nnw = img[i - 2, j - 1]
    nww = img[i - 1, j - 2]
    if j + 1 < width:
        ne = img[i - 1, j + 1]
        nne = img[i - 2, j + 1]
    else:
        ne = n
        nne = nn

    # MED
    if nw >= max(n, w):
        out[MED] = min(n, w)
    elif nw <= min(n, w):
        out[MED] = max(n, w)
    else:
        out[MED] = n + w - nw

    # GAP, Eq. (6) of Ma et al.
    dv = abs(w - nw) + abs(n - nn) + abs(ne - nne)
    dh = abs(w - ww) + abs(n - nw) + abs(n - ne)
    x0 = (n + w) / 2.0 + (ne - nw) / 4.0
    d = dv - dh
    if d > 80:
        g = float(w)
    elif d > 32:
        g = (x0 + w) / 2.0
    elif d > 8:
        g = (3 * x0 + w) / 4.0
    elif d >= -8:
        g = x0
    elif d >= -32:
        g = (3 * x0 + n) / 4.0
    elif d >= -80:
        g = (x0 + n) / 2.0
    else:
        g = float(n)
    out[GAP] = _round(g)

    # Jiang et al. (2000), a refinement of MED.
    # As printed in Ma et al. (Sec. 2.2.3) both special branches are unreachable, so this equals MED
    # (tests/test_jiang_equals_med.py); sign-corrected versions change the PSNR by < 0.02 dB.
    if nw >= max(n, w):
        if nw - min(n, w) > 10 and nw < n and w - n >= 5:
            out[JIANG] = _round((nw + min(n, w)) / 2.0)
        else:
            out[JIANG] = min(n, w)
    elif nw <= min(n, w):
        if 10 <= nw - n <= 50 and abs(n - w) <= 10 and min(n, w) - nw >= 5:
            out[JIANG] = _round((nw + max(n, w)) / 2.0)
        else:
            out[JIANG] = max(n, w)
    else:
        out[JIANG] = n + w - nw

    # AGSP, Eqs. (8)-(14) of Ma et al.: weighted mean of the two candidates with the smallest gradients
    a1 = 2 * abs(w - ww) + 2 * abs(n - nw) + 2 * abs(n - ne) + abs(nn - nnw) + abs(nn - nne) + abs(nw - nww)
    a2 = 2 * abs(w - ww) + 2 * abs(n - nn) + abs(ne - nne) + abs(ww - nww) + abs(nw - nww)
    a3 = 2 * abs(w - n) + 2 * abs(n - nne) + abs(ww - nw) + abs(nw - nn)
    a4 = 2 * abs(w - nww) + 2 * abs(n - nnw) + abs(ne - nn)
    grads = (a1 / 9.0 + 1, a2 / 7.0 + 1, a3 / 6.0 + 1, a4 / 5.0 + 1)
    cands = (n, w, ne, nw)
    i1 = 0
    for t in range(1, 4):
        if grads[t] < grads[i1]:
            i1 = t
    i2 = 1 if i1 == 0 else 0
    for t in range(4):
        if t != i1 and grads[t] < grads[i2]:
            i2 = t
    out[AGSP] = _round((grads[i1] * cands[i2] + grads[i2] * cands[i1]) / (grads[i1] + grads[i2]))

    # additional averaging predictors
    out[CMEAN] = _round((n + w + nw + ne) / 4.0)
    out[AVG2] = _round((n + w) / 2.0)
    return a1 + a2 + a3 + a4


@njit(cache=True)
def _min_max(pred, mask):
    lo = 1 << 30
    hi = -1
    for p in range(N_PRED):
        if mask[p]:
            lo = min(lo, pred[p])
            hi = max(hi, pred[p])
    return lo, hi


@njit(cache=True)
def analyze(img, mask):
    """Per usable pixel in raster order: complexity AC, capacity (0/1), expected squared change.

    Also returns the fraction of type-4 pixels.
    """
    h, w = img.shape
    n_pix = (h - 3) * (w - 2)
    ac = np.empty(n_pix, np.int64)
    cap = np.zeros(n_pix, np.int8)
    cost = np.zeros(n_pix, np.float64)
    n_type4 = 0
    pred = np.empty(N_PRED, np.int64)
    k = 0
    for i in range(3, h):
        for j in range(2, w):
            ac[k] = pixel_predictions(img, i, j, pred)
            lo, hi = _min_max(pred, mask)
            x = img[i, j]
            if lo == hi:
                e = x - lo
                if e == 0 or e == -1:
                    cap[k] = 1
                    cost[k] = 0.5
                else:
                    cost[k] = 1.0
            elif x <= lo or x >= hi:
                if x == lo or x == hi:
                    cap[k] = 1
                    cost[k] = 0.5
                else:
                    cost[k] = 1.0
            else:
                n_type4 += 1
            k += 1
    return ac, cap, cost, n_type4 / n_pix


@njit(cache=True)
def embed(img, mask, t_ac, bits):
    """Embed `bits` in raster order into pixels with AC <= t_ac. Returns (marked image, bits embedded)."""
    h, w = img.shape
    st = img.copy()
    pred = np.empty(N_PRED, np.int64)
    b = 0
    nb = bits.shape[0]
    for i in range(3, h):
        for j in range(2, w):
            if b >= nb:
                return st, b
            if pixel_predictions(img, i, j, pred) > t_ac:
                continue
            lo, hi = _min_max(pred, mask)
            x = img[i, j]
            if lo == hi:
                e = x - lo
                if e == 0:
                    st[i, j] = lo + bits[b]
                    b += 1
                elif e == -1:
                    st[i, j] = lo - 1 - bits[b]
                    b += 1
                elif e > 0:
                    st[i, j] = x + 1
                else:
                    st[i, j] = x - 1
            elif x <= lo:
                if x == lo:
                    st[i, j] = lo - bits[b]
                    b += 1
                else:
                    st[i, j] = x - 1
            elif x >= hi:
                if x == hi:
                    st[i, j] = hi + bits[b]
                    b += 1
                else:
                    st[i, j] = x + 1
    return st, b


@njit(cache=True)
def decode(st, mask, t_ac, nb):
    """Forward decoding: each pixel is restored before its successors are predicted."""
    h, w = st.shape
    rec = st.copy()
    pred = np.empty(N_PRED, np.int64)
    bits = np.empty(nb, np.int32)
    b = 0
    for i in range(3, h):
        for j in range(2, w):
            if b >= nb:
                return rec, bits
            if pixel_predictions(rec, i, j, pred) > t_ac:
                continue
            lo, hi = _min_max(pred, mask)
            y = rec[i, j]
            if lo == hi:
                e2 = y - lo
                if e2 == 0 or e2 == 1:
                    bits[b] = e2
                    b += 1
                    rec[i, j] = lo
                elif e2 == -1 or e2 == -2:
                    bits[b] = -1 - e2
                    b += 1
                    rec[i, j] = lo - 1
                elif e2 >= 2:
                    rec[i, j] = y - 1
                else:
                    rec[i, j] = y + 1
            elif y <= lo:
                if y == lo or y == lo - 1:
                    bits[b] = lo - y
                    b += 1
                    rec[i, j] = lo
                else:
                    rec[i, j] = y + 1
            elif y >= hi:
                if y == hi or y == hi + 1:
                    bits[b] = y - hi
                    b += 1
                    rec[i, j] = hi
                else:
                    rec[i, j] = y - 1
    return rec, bits[:b]


def location_map_size(img):
    """Bits of the compressed map of the pixels changed from 0 to 1 or from 255 to 254."""
    return location_map_bits(img.size, int(np.count_nonzero((img == 0) | (img == 255))))


def header_size(img):
    """Header bits: 13 + 2 ceil(log2(H W)) as in Ma et al., plus 12 bits identifying the predictor set."""
    return 13 + 2 * int(math.ceil(math.log2(img.size))) + 12


def premodify(img):
    """Change 0 to 1 and 255 to 254 so that no pixel can overflow."""
    pre = img.astype(np.int64).copy()
    pre[pre == 0] = 1
    pre[pre == 255] = 254
    return pre


def restore_saturated(rec, loc):
    """Undo premodify on a recovered image, given the location map (1 -> 0, 254 -> 255)."""
    out = rec.copy()
    out[loc & (rec == 1)] = 0
    out[loc & (rec == 254)] = 255
    return out


def set_mask(ids):
    m = np.zeros(N_PRED, np.bool_)
    m[list(ids)] = True
    return m


# Fast evaluation of many predictor sets: predictions once, then capacity and cost per set.

@njit(cache=True)
def all_predictions(img):
    """Predictions of all N_PRED predictors, complexity AC and pixel value, in raster order."""
    h, w = img.shape
    n = (h - 3) * (w - 2)
    preds = np.empty((N_PRED, n), np.int64)
    ac = np.empty(n, np.int64)
    x = np.empty(n, np.int64)
    pr = np.empty(N_PRED, np.int64)
    k = 0
    for i in range(3, h):
        for j in range(2, w):
            ac[k] = pixel_predictions(img, i, j, pr)
            preds[:, k] = pr
            x[k] = img[i, j]
            k += 1
    return preds, ac, x


def mean_change(lo, hi, x):
    """Per-pixel expected signed change of the pixel value for equiprobable bits (same rules as `embed`)."""
    single = lo == hi
    e = x - lo
    m_single = np.where(e == 0, 0.5, np.where(e == -1, -0.5, np.where(e > 0, 1.0, -1.0)))
    m_multi = np.where(x == lo, -0.5, np.where(x < lo, -1.0, np.where(x == hi, 0.5, np.where(x > hi, 1.0, 0.0))))
    return np.where(single, m_single, m_multi)


def premod_shift(img):
    """Change `premodify` makes to each pixel the embedding can reach, in the order of `all_predictions`."""
    return (premodify(img) - img.astype(np.int64))[3:, 2:].ravel()


def set_capacity_cost(preds, x, pred_set, shift=None):
    """Per-pixel capacity and expected squared change for one predictor set.

    With shift (from premod_shift) the cost is measured against the original image: the cross term 2 p E[d] is added
    here and p^2 in psnr_from_distortion.
    """
    sub = preds[list(pred_set)]
    lo = sub.min(0)
    hi = sub.max(0)
    single = lo == hi
    e = x - lo
    cap = np.where(single, (e == 0) | (e == -1), (x == lo) | (x == hi)).astype(np.int8)
    inside = ~single & (x > lo) & (x < hi)
    cost = np.where(cap == 1, 0.5, np.where(inside, 0.0, 1.0))
    if shift is not None:
        cost = cost + 2.0 * shift * mean_change(lo, hi, x)
    return cap, cost


def expected_distortion(cap, cost, ac_order, ac, need):
    """Expected squared error to embed need bits, or None if the capacity is insufficient."""
    cum = np.cumsum(cap[ac_order])
    idx = int(np.searchsorted(cum, need))
    if idx >= len(cum):
        return None
    t_ac = ac[ac_order[idx]]
    active = ac <= t_ac
    used = np.cumsum(cap * active)
    last = int(np.searchsorted(used, need))
    if last >= len(used):
        return None
    return float(np.sum((cost * active)[:last + 1]))


def psnr_from_distortion(img, dist):
    """PSNR including premodification and LSB header (0.5 per bit on average).

    dist must come from costs built with shift=premod_shift(img).
    """
    pre = premodify(img)
    total = dist + float(np.sum((img.astype(np.int64) - pre) ** 2)) + 0.5 * header_size(img)
    return 10 * math.log10(255 ** 2 * img.size / total)


def estimate(img, n_payload, pred_set=MA_SET):
    """Exact expected PSNR for a payload of `n_payload` bits, without embedding. Returns None if it does not fit."""
    pre = premodify(img)
    _, _, _, type4 = analyze(pre, set_mask(pred_set))
    preds, ac, x = all_predictions(pre)
    cap, cost = set_capacity_cost(preds, x, pred_set, premod_shift(img))
    need = n_payload + location_map_size(img) + header_size(img)
    dist = expected_distortion(cap, cost, np.argsort(ac, kind="stable"), ac, need)
    if dist is None:
        return None
    order = np.argsort(ac, kind="stable")
    t_ac = int(ac[order[int(np.searchsorted(np.cumsum(cap[order]), need))]])
    return {"psnr": psnr_from_distortion(img, dist), "t_ac": t_ac, "need": need, "type4": type4,
            "capacity": int(cap.sum())}


def run(img, payload, pred_set=MA_SET, check=True):
    """Embed `payload` and, if `check`, decode and verify. Returns (PSNR, reversible, estimate)."""
    est = estimate(img, len(payload), pred_set)
    if est is None:
        return None, None, None
    pre = premodify(img).astype(np.int32)
    mask = set_mask(pred_set)
    extra = est["need"] - len(payload)  # location map and header, as pseudo-random bits
    bits = np.concatenate([payload, np.random.RandomState(1).randint(0, 2, extra)]).astype(np.int32)
    st, nb = embed(pre, mask, est["t_ac"], bits)
    if nb < len(bits):
        return None, None, None
    mse = (np.sum((img.astype(np.float64) - st) ** 2) + 0.5 * header_size(img)) / img.size
    value = 10 * math.log10(255 ** 2 / mse)
    ok = None
    if check:
        rec, ext = decode(st, mask, est["t_ac"], len(bits))
        loc = (img == 0) | (img == 255)  # location map content; supplied to the decoder as modelled side information
        orig = restore_saturated(rec, loc)
        ok = bool(np.array_equal(rec, pre) and np.array_equal(orig, img) and np.array_equal(ext[:len(payload)], payload))
    return value, ok, est
