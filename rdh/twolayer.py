"""Two-layer rhombus PEE with complexity sorting, following Sachnev et al. (2009).

Layer A, (i + j) even, is predicted from its four original neighbours; layer B from the marked layer A. Pixels are
sorted by neighbour variance and embedding stops after the last bit. One T per layer; pixels < T or > 255 - T go
into a location map.

Predictors: MEAN (N + S + W + E) / 4; DIR (mean along the smaller gradient); MEDN (median of four);
GRAD (gradient-weighted mean). Spec: ("single", id) or ("cond", tau, lo, hi).
"""
import numpy as np
from numba import njit

from .common import location_map_bits

MEAN, DIR, MEDN, GRAD = 0, 1, 2, 3
NAMES = {MEAN: "MEAN", DIR: "DIR", MEDN: "MEDIAN4", GRAD: "GRAD"}

# header per layer: tau (9 bits), T (5), processed pixels (20), skipped pixels (12), predictor ids (4)
HEADER_BITS = 2 * (9 + 5 + 20 + 12 + 4)


@njit(cache=True)
def _round(v):
    """Round half up; identical at the encoder and the decoder."""
    return int(np.floor(v + 0.5))


@njit(cache=True)
def layer_coords(h, w, parity):
    """Row and column indices of the interior pixels with (i + j) % 2 == parity."""
    n = 0
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            if (i + j) % 2 == parity:
                n += 1
    rows = np.empty(n, np.int32)
    cols = np.empty(n, np.int32)
    k = 0
    for i in range(1, h - 1):
        for j in range(1, w - 1):
            if (i + j) % 2 == parity:
                rows[k] = i
                cols[k] = j
                k += 1
    return rows, cols


@njit(cache=True)
def features(img, rows, cols):
    """Neighbour variance and the four predictions for every pixel of a layer."""
    n = rows.shape[0]
    var = np.empty(n, np.float64)
    preds = np.empty((4, n), np.int32)
    for k in range(n):
        i = rows[k]
        j = cols[k]
        a = img[i - 1, j]
        b = img[i + 1, j]
        c = img[i, j - 1]
        d = img[i, j + 1]
        mu = (a + b + c + d) / 4.0
        var[k] = ((a - mu) ** 2 + (b - mu) ** 2 + (c - mu) ** 2 + (d - mu) ** 2) / 4.0
        preds[MEAN, k] = _round(mu)
        dv = abs(a - b)
        dh = abs(c - d)
        preds[DIR, k] = _round((a + b) / 2.0) if dv <= dh else _round((c + d) / 2.0)
        # the two middle values of {a, b, c, d}
        lo = max(min(a, b), min(c, d))
        hi = min(max(a, b), max(c, d))
        preds[MEDN, k] = _round((lo + hi) / 2.0)
        if dv + dh == 0:
            preds[GRAD, k] = _round(mu)
        else:
            preds[GRAD, k] = _round((dh * (a + b) / 2.0 + dv * (c + d) / 2.0) / (dv + dh))
    return var, preds


def predict(var, preds, spec):
    """Predictions of a layer for a predictor specification (see the module docstring)."""
    if spec[0] == "single":
        return preds[spec[1]]
    _, tau, lo, hi = spec
    return np.where(var <= tau, preds[lo], preds[hi]).astype(np.int32)


@njit(cache=True)
def expected_cost(e_sorted, valid_sorted, need, T):
    """Expected distortion and processed pixels to embed need bits with threshold T.

    Expanded pixel: e^2 + e + 0.5; shifted pixel: T. Returns (inf, -1) if the layer is too small.
    """
    cap = 0
    dist = 0.0
    for k in range(e_sorted.shape[0]):
        if not valid_sorted[k]:
            continue
        e = e_sorted[k]
        if -T <= e < T:
            cap += 1
            dist += e * e + e + 0.5
        else:
            dist += T * T
        if cap >= need:
            return dist, k + 1
    return np.inf, -1


@njit(cache=True)
def embed_layer(img, rows, cols, order, pred, T, bits, valid_sorted):
    """Embed `bits` into one layer (in place). Returns (processed pixels, embedded bits, overflow positions)."""
    nb = bits.shape[0]
    n = order.shape[0]
    overflow = np.empty(n, np.int64)
    n_over = 0
    idx = 0
    k = 0
    while idx < nb and k < n:
        if not valid_sorted[k]:
            k += 1
            continue
        q = order[k]
        i = rows[q]
        j = cols[q]
        x = img[i, j]
        p = pred[q]
        e = x - p
        if -T <= e < T:
            nv = p + 2 * e + bits[idx]
            if 0 <= nv <= 255:
                img[i, j] = nv
                idx += 1
            else:
                overflow[n_over] = k
                n_over += 1
        else:
            nv = p + (e + T if e >= T else e - T)
            if 0 <= nv <= 255:
                img[i, j] = nv
            else:
                overflow[n_over] = k
                n_over += 1
        k += 1
    return k, idx, overflow[:n_over]


@njit(cache=True)
def extract_layer(img, rows, cols, order, pred, T, n_processed, skip):
    """Extract the bits of one layer and restore its pixels (in place)."""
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
        if -2 * T <= e2 < 2 * T:
            bits[nb] = e2 & 1
            nb += 1
            img[i, j] = p + (e2 >> 1)
        elif e2 >= 2 * T:
            img[i, j] = p + e2 - T
        else:
            img[i, j] = p + e2 + T
    return bits[:nb]


def choose_layer_parameters(img, parity, need, candidates, t_max=20):
    """Predictor and T with minimum expected distortion for one layer, location map included.

    Returns the layer geometry and best = (D, spec, T, processed, lm_bits, valid), or None.
    """
    h, w = img.shape
    rows, cols = layer_coords(h, w, parity)
    var, preds = features(img, rows, cols)
    order = np.argsort(var, kind="stable")
    x = img[rows, cols]
    x_sorted = x[order]
    errors = [(spec, (x - predict(var, preds, spec))[order].astype(np.int64)) for spec in candidates]
    best = None
    for T in range(1, t_max + 1):
        valid = (x_sorted >= T) & (x_sorted <= 255 - T)
        lm = location_map_bits(len(x_sorted), int(np.count_nonzero(~valid)))
        for spec, e in errors:
            dist, k = expected_cost(e, valid, need + lm, T)
            if k > 0 and (best is None or dist < best[0]):
                best = (dist, spec, T, k, lm, valid)
    return rows, cols, var, preds, order, best


def embed(img, payload, candidates):
    """Embed payload (net bits), split between the two layers. Returns (marked image, side info) or (None, None).

    Header and location map are embedded as pseudo-random bits of the same length, so the PSNR includes their cost.
    """
    st = img.astype(np.int32).copy()
    total = len(payload)
    halves = [total // 2, total - total // 2]
    info = {"layers": []}
    pos = 0
    for layer, parity in enumerate((0, 1)):
        need = halves[layer] + HEADER_BITS // 2
        rows, cols, var, preds, order, best = choose_layer_parameters(st, parity, need, candidates)
        if best is None:
            return None, None
        dist, spec, T, _, lm, valid = best
        pred = predict(var, preds, spec)
        n_pad = HEADER_BITS // 2 + lm
        pad = np.random.RandomState(layer).randint(0, 2, n_pad).astype(np.int32)
        bits = np.concatenate([payload[pos:pos + halves[layer]], pad]).astype(np.int32)
        n_proc, n_emb, overflow = embed_layer(st, rows, cols, order, pred, T, bits, valid)
        if n_emb < len(bits) or len(overflow) > 0:
            return None, None
        info["layers"].append({"parity": parity, "pred": spec, "T": T, "nproc": int(n_proc), "valid": valid,
                               "npad": int(n_pad), "lm_bits": int(lm), "expected_distortion": dist})
        pos += halves[layer]
    info["overhead_bits"] = HEADER_BITS + sum(lay["lm_bits"] for lay in info["layers"])
    return st, info


def extract(stego, info):
    """Recover the cover image and the payload."""
    rec = stego.astype(np.int32).copy()
    h, w = rec.shape
    parts = []
    for lay in reversed(info["layers"]):
        rows, cols = layer_coords(h, w, lay["parity"])
        var, preds = features(rec, rows, cols)
        order = np.argsort(var, kind="stable")
        pred = predict(var, preds, lay["pred"])
        skip = ~lay["valid"][:lay["nproc"]]
        bits = extract_layer(rec, rows, cols, order, pred, lay["T"], lay["nproc"], skip)
        parts.append(bits[:-lay["npad"]] if lay["npad"] else bits)
    return rec, np.concatenate(list(reversed(parts)))
