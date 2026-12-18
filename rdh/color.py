"""Color images: the two-layer scheme of twolayer.py applied to each RGB channel, with an optional inter-channel term.

Each channel is embedded as a gray image with its own payload. G is embedded with intra-channel prediction only. For
R and B the prediction can add k times the prediction error of G at the same pixel, eG = G - MEAN(G), computed on the
cover G, which the decoder has once G is restored. k is chosen per layer from K_VALUES together with the predictor and
T, by minimum expected distortion, and costs K_BITS of header per layer. With k = 0 the channel is embedded exactly as
by twolayer.embed.
"""
import numpy as np

from . import twolayer as tl

K_VALUES = (0.0, 0.25, 0.5, 0.75, 1.0)
K_BITS = 3  # per layer, to signal k
REF = 1  # G is the reference channel
ORDER = (1, 0, 2)  # G is embedded first


def reference_errors(ref, rows, cols):
    """Prediction error of the reference channel with the MEAN predictor (rounded half up) at the given pixels."""
    r = ref.astype(np.int64)
    p = np.floor((r[rows - 1, cols] + r[rows + 1, cols] + r[rows, cols - 1] + r[rows, cols + 1]) / 4.0 + 0.5)
    return r[rows, cols] - p.astype(np.int64)


def layer_prediction(var, preds, spec, k, eg):
    """Prediction of a layer: the intra-channel prediction plus round(k * eG), clipped to [0, 255]."""
    p = tl.predict(var, preds, spec).astype(np.int64)
    if k != 0:
        p = np.clip(p + np.floor(k * eg + 0.5).astype(np.int64), 0, 255)
    return p.astype(np.int32)


def choose_layer_parameters(img, parity, need, candidates, eg_full, ks, t_max=20):
    """Predictor, k and T with minimum expected distortion for one layer, location map included.

    eg_full is the reference error for the pixels of this layer (None for an intra-only channel).
    Returns the layer geometry and best = (D, spec, k, T, lm_bits, valid), or None.
    """
    h, w = img.shape
    rows, cols = tl.layer_coords(h, w, parity)
    var, preds = tl.features(img, rows, cols)
    order = np.argsort(var, kind="stable")
    x = img[rows, cols].astype(np.int64)
    x_sorted = x[order]
    valid_t = []
    for T in range(1, t_max + 1):
        valid = (x_sorted >= T) & (x_sorted <= 255 - T)
        valid_t.append((T, valid, tl.location_map_bits(len(x_sorted), int(np.count_nonzero(~valid)))))
    best, best_key = None, None
    for si, spec in enumerate(candidates):
        for ki, k in enumerate(ks if eg_full is not None else (0.0,)):
            e = (x - layer_prediction(var, preds, spec, k, eg_full))[order]
            for T, valid, lm in valid_t:
                dist, n = tl.expected_cost(e, valid, need + lm, T)
                # ties are broken as in twolayer (smallest T, then first candidate), so k = 0 gives the same choice
                key = (dist, T, si, ki)
                if n > 0 and (best_key is None or key < best_key):
                    best, best_key = (dist, spec, k, T, lm, valid), key
    return rows, cols, var, preds, order, best


def embed_channel(img, payload, candidates, ref=None, ks=K_VALUES):
    """Embed payload into one channel. ref: cover of the reference channel (None: intra-channel prediction only).

    Returns (marked channel, side info) or (None, None). Header and location map are embedded as pseudo-random bits
    of the same length, as in twolayer.embed, so the PSNR includes their cost.
    """
    st = img.astype(np.int32).copy()
    h, w = st.shape
    total = len(payload)
    halves = [total // 2, total - total // 2]
    header = tl.HEADER_BITS // 2 + (K_BITS if ref is not None else 0)
    info = {"layers": []}
    pos = 0
    for layer, parity in enumerate((0, 1)):
        rows, cols = tl.layer_coords(h, w, parity)
        eg = reference_errors(ref, rows, cols) if ref is not None else None
        need = halves[layer] + header
        rows, cols, var, preds, order, best = choose_layer_parameters(st, parity, need, candidates, eg, ks)
        if best is None:
            return None, None
        dist, spec, k, T, lm, valid = best
        pred = layer_prediction(var, preds, spec, k, eg)
        n_pad = header + lm
        pad = np.random.RandomState(layer).randint(0, 2, n_pad).astype(np.int32)
        bits = np.concatenate([payload[pos:pos + halves[layer]], pad]).astype(np.int32)
        n_proc, n_emb, overflow = tl.embed_layer(st, rows, cols, order, pred, T, bits, valid)
        if n_emb < len(bits) or len(overflow) > 0:
            return None, None
        info["layers"].append({"parity": parity, "pred": spec, "k": k, "T": T, "nproc": int(n_proc), "valid": valid,
                               "npad": int(n_pad), "lm_bits": int(lm)})
        pos += halves[layer]
    return st, info


def extract_channel(stego, info, ref=None):
    """Recover the cover channel and its payload. ref: the restored cover of the reference channel, if used."""
    rec = stego.astype(np.int32).copy()
    h, w = rec.shape
    parts = []
    for lay in reversed(info["layers"]):
        rows, cols = tl.layer_coords(h, w, lay["parity"])
        var, preds = tl.features(rec, rows, cols)
        order = np.argsort(var, kind="stable")
        eg = reference_errors(ref, rows, cols) if ref is not None else None
        pred = layer_prediction(var, preds, lay["pred"], lay["k"], eg)
        skip = ~lay["valid"][:lay["nproc"]]
        bits = tl.extract_layer(rec, rows, cols, order, pred, lay["T"], lay["nproc"], skip)
        parts.append(bits[:-lay["npad"]] if lay["npad"] else bits)
    return rec, np.concatenate(list(reversed(parts)))


def psnr_variants(cover, marked):
    """Three ways of reporting the PSNR of a color image (dB): mean squared error over the three channels, mean of
    the per-channel PSNRs, and PSNR of the BT.601 luma."""
    d = cover.astype(np.float64) - marked.astype(np.float64)
    mse_c = (d ** 2).reshape(-1, 3).mean(axis=0)
    w = np.array([0.299, 0.587, 0.114])
    mse_y = float(np.mean((d @ w) ** 2))

    def to_db(m):
        return float("inf") if m == 0 else 10 * np.log10(255.0 ** 2 / m)

    return to_db(mse_c.mean()), float(np.mean([to_db(m) for m in mse_c])), to_db(mse_y)
