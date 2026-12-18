"""Two-layer rhombus PEE (twolayer.py) with a full bitstream, decoded from the marked image alone.

Pixels that could overflow are pre-shifted and stored in an LZMA location map inside the stream.
Layer A stream: [map length | map A | payload A].
Layer B stream: [LSBs of reserved pixels | header A | map length | map B | payload B]; header B is written into the
LSBs of the first RES pixels of layer B. Header: method 3, candidate 7, T 5, processed pixels 21, unused 4 bits.
"""
import lzma

import numpy as np

from . import twolayer as P2
from .real_raster import _varint, _unvarint, _FILTERS, _bits_of, _int_of

RES = 40
HDR = 40


def _lm_encode(x_sub, T, idx_map):
    """x_sub: original values of the layer pixels (layer index order); idx_map: boolean of pixels that are pre-shifted."""
    low = idx_map & (x_sub < T); high = idx_map & (x_sub > 255 - T)
    idx = np.nonzero(low | high)[0]
    if len(idx) == 0:
        return b""
    gaps = np.diff(idx, prepend=-1) - 1
    val = np.where(low[idx], T - x_sub[idx], 128 + (x_sub[idx] - (255 - T)))
    raw = _varint([len(idx)]) + _varint(gaps) + bytes(val.astype(np.uint8).tobytes())
    return lzma.compress(raw, format=lzma.FORMAT_RAW, filters=_FILTERS)


def _lm_decode(buf, T):
    if not buf:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    raw = lzma.decompress(buf, format=lzma.FORMAT_RAW, filters=_FILTERS)
    (n,), p = _unvarint(raw, 1)
    gaps, p2 = _unvarint(raw[p:], n)
    val = np.frombuffer(raw[p + p2:p + p2 + n], np.uint8).astype(np.int64)
    idx = np.cumsum(np.array(gaps, np.int64) + 1) - 1
    return idx, np.where(val >= 128, 255 - T + (val - 128), T - val)


def _bits(buf):
    return np.unpackbits(np.frombuffer(buf, np.uint8)).astype(np.int32) if buf else np.zeros(0, np.int32)


def _embed_layer(st, parity, cands, payload_part, prefix, reserved, Tmax=20):
    """Choose (candidate, T) and embed. Returns (new state, header bits) or None."""
    h, w = st.shape
    I, J = P2.layer_coords(h, w, parity)
    var, P = P2.features(st, I, J)
    order = np.argsort(var, kind="stable")
    rank = np.empty_like(order); rank[order] = np.arange(len(order))
    x = st[I, J].astype(np.int64)
    res = reserved[I, J]
    E = [(ci, (P2.predict(var, P, pr)).astype(np.int64)) for ci, pr in enumerate(cands)]
    best = None
    for T in range(1, Tmax + 1):
        flag = ~res & ((x < T) | (x > 255 - T))
        lm = _lm_encode(x, T, ~res)
        need = len(prefix) + 24 + 8 * len(lm) + len(payload_part)
        xc = np.where(res, x, np.clip(x, T, 255 - T))
        clampD = float(np.sum((xc - x) ** 2))
        valid_sorted = ~res[order]
        for ci, p in E:
            e = (xc - p)[order]
            D, k = P2.expected_cost(e, valid_sorted, need, T)
            if k > 0 and (best is None or D + clampD < best[0]):
                best = (D + clampD, ci, T)
    if best is None:
        return None
    _, ci, T = best
    pred = P2.predict(var, P, cands[ci]).astype(np.int32)
    bound = len(order) - 1
    result = None
    for it in range(6):
        shiftable = ~res & (rank <= bound)
        lm = _lm_encode(x, T, shiftable)
        stream = np.concatenate([prefix, np.array(_bits_of(len(lm), 24), np.int32), _bits(lm), payload_part]).astype(np.int32)
        trial = st.copy()
        xc = np.where(shiftable, np.clip(x, T, 255 - T), x)
        trial[I, J] = xc
        valid_sorted = ~res[order]
        nproc, nemb, skips = P2.embed_layer(trial, I, J, order, pred, T, stream, valid_sorted)
        if nemb < len(stream) or len(skips) > 0 or nproc - 1 > bound:
            break
        result = (trial, ci, T, nproc)
        nb = min(len(order) - 1, nproc - 1 + 256)
        if nb >= bound:
            break
        bound = nb
    if result is None:
        return None
    trial, ci, T, nproc = result
    return trial, ci, T, nproc


def embed(img, payload, method_index, cands):
    st = img.astype(np.int32).copy()
    h, w = st.shape
    reserved = np.zeros((h, w), bool)
    IB, JB = P2.layer_coords(h, w, 1)
    reserved[IB[:RES], JB[:RES]] = True
    n = len(payload)
    half = [n // 2, n - n // 2]
    rA = _embed_layer(st, 0, cands, payload[:half[0]].astype(np.int32), np.zeros(0, np.int32), np.zeros((h, w), bool))
    if rA is None:
        return None, None
    st, ciA, TA, nA = rA
    hdrA = np.array(_bits_of(method_index, 3) + _bits_of(ciA, 7) + _bits_of(TA, 5) + _bits_of(nA, 21) + [0] * 4, np.int32)
    lsb_res = (st[IB[:RES], JB[:RES]] & 1).astype(np.int32)
    rB = _embed_layer(st, 1, cands, payload[half[0]:].astype(np.int32), np.concatenate([lsb_res, hdrA]), reserved)
    if rB is None:
        return None, None
    st, ciB, TB, nB = rB
    hdrB = np.array(_bits_of(method_index, 3) + _bits_of(ciB, 7) + _bits_of(TB, 5) + _bits_of(nB, 21) + [0] * 4, np.int32)
    st[IB[:RES], JB[:RES]] = (st[IB[:RES], JB[:RES]] & ~1) | hdrB
    return st, dict(T1=TA, T2=TB, cand1=ciA, cand2=ciB, nproc1=nA, nproc2=nB)


def _decode_layer(rec, parity, cands, ci, T, nproc, reserved):
    h, w = rec.shape
    I, J = P2.layer_coords(h, w, parity)
    var, P = P2.features(rec, I, J)
    order = np.argsort(var, kind="stable")
    pred = P2.predict(var, P, cands[ci]).astype(np.int32)
    res = reserved[I, J]
    mask = res[order][:nproc]
    bits = P2.extract_layer(rec, I, J, order, pred, T, nproc, mask)
    return I, J, bits


def decode(stego, methods):
    """methods: list of candidate lists, indexed by the method index written in the header."""
    rec = stego.astype(np.int32).copy()
    h, w = rec.shape
    reserved = np.zeros((h, w), bool)
    IB, JB = P2.layer_coords(h, w, 1)
    reserved[IB[:RES], JB[:RES]] = True
    hb = (rec[IB[:RES], JB[:RES]] & 1).tolist()
    mi = _int_of(hb[0:3]); ciB = _int_of(hb[3:10]); TB = _int_of(hb[10:15]); nB = _int_of(hb[15:36])
    cands = methods[mi]
    I, J, bits = _decode_layer(rec, 1, cands, ciB, TB, nB, reserved)
    rec[IB[:RES], JB[:RES]] = (rec[IB[:RES], JB[:RES]] & ~1) | bits[:RES]
    ha = bits[RES:RES + HDR].tolist()
    ciA = _int_of(ha[3:10]); TA = _int_of(ha[10:15]); nA = _int_of(ha[15:36])
    p = RES + HDR
    L = _int_of(bits[p:p + 24].tolist()); p += 24
    buf = np.packbits(bits[p:p + 8 * L].astype(np.uint8)).tobytes() if L else b""; p += 8 * L
    payB = bits[p:]
    idx, orig = _lm_decode(buf, TB)
    if len(idx):
        rec[I[idx], J[idx]] = orig
    I, J, bits = _decode_layer(rec, 0, cands, ciA, TA, nA, np.zeros((h, w), bool))
    L = _int_of(bits[:24].tolist())
    buf = np.packbits(bits[24:24 + 8 * L].astype(np.uint8)).tobytes() if L else b""
    payA = bits[24 + 8 * L:]
    idx, orig = _lm_decode(buf, TA)
    if len(idx):
        rec[I[idx], J[idx]] = orig
    return rec, np.concatenate([payA, payB])
