"""Ma et al. (2015) with a full bitstream, decoded from the marked image alone.

Layout as in Ma et al. (Sec. 3.2): a 40-bit header (T_AC 14, stream length 20, predictor set 6) in the LSBs of
row 0; stream = [original LSBs | 24-bit map length | location map (LZMA) | payload].
"""
import lzma

import numpy as np

from . import ma2015 as M
from .real_raster import _varint, _unvarint, _FILTERS, _bits_of, _int_of

HDR = 40


def lm_encode(img):
    idx = np.nonzero(((img == 0) | (img == 255)).ravel())[0]
    if len(idx) == 0:
        return b""
    gaps = np.diff(idx, prepend=-1) - 1
    return lzma.compress(_varint([len(idx)]) + _varint(gaps), format=lzma.FORMAT_RAW, filters=_FILTERS)


def lm_decode(buf):
    if not buf:
        return np.zeros(0, np.int64)
    raw = lzma.decompress(buf, format=lzma.FORMAT_RAW, filters=_FILTERS)
    (n,), p = _unvarint(raw, 1)
    gaps, _ = _unvarint(raw[p:], n)
    return np.cumsum(np.array(gaps, np.int64) + 1) - 1


def encode(img, payload, set_ids):
    """set_ids: tuple of predictor ids (an element of ma2015.ALL_SETS). Returns (stego, info) or (None, None)."""
    SETS = M.ALL_SETS
    img = img.astype(np.int32)
    sidx = SETS.index(tuple(set_ids))
    pre = img.copy(); pre[pre == 0] = 1; pre[pre == 255] = 254
    lm = lm_encode(img)
    lsb0 = (pre[0, :HDR] & 1).astype(np.int32)   # LSBs of the pre-modified row (restored before the pre-modification is undone)
    lmbits = np.unpackbits(np.frombuffer(lm, np.uint8)).astype(np.int32) if lm else np.zeros(0, np.int32)
    stream = np.concatenate([lsb0, np.array(_bits_of(len(lm), 24), np.int32), lmbits, payload.astype(np.int32)])
    m = M.set_mask(set_ids)
    AC, cap, cost, t4 = M.analyze(pre, m)
    order = np.argsort(AC, kind="stable")
    cum = np.cumsum(cap[order])
    k = int(np.searchsorted(cum, len(stream)))
    if k >= len(order):
        return None, None
    T_AC = int(AC[order[k]])
    st, nb = M.embed(pre, m, T_AC, stream)
    if nb < len(stream):
        return None, None
    hdr = np.array(_bits_of(T_AC, 14) + _bits_of(len(stream), 20) + _bits_of(sidx, 6), np.int32)
    st[0, :HDR] = (st[0, :HDR] & ~1) | hdr
    return st, dict(T_AC=T_AC, lm_bits=8 * len(lm) + 24, hdr_bits=HDR, n_stream=len(stream))


def decode(stego):
    SETS = M.ALL_SETS
    st = stego.astype(np.int32)
    hb = (st[0, :HDR] & 1).tolist()
    T_AC = _int_of(hb[:14]); nb = _int_of(hb[14:34]); sidx = _int_of(hb[34:40])
    m = M.set_mask(SETS[sidx])
    rec, bits = M.decode(st, m, T_AC, nb)
    rec = rec.astype(np.int32)
    rec[0, :HDR] = (rec[0, :HDR] & ~1) | bits[:HDR]
    L = _int_of(bits[HDR:HDR + 24].tolist())
    buf = np.packbits(bits[HDR + 24:HDR + 24 + 8 * L].astype(np.uint8)).tobytes() if L else b""
    payload = bits[HDR + 24 + 8 * L:]
    idx = lm_decode(buf)
    if len(idx):
        R = rec.ravel()
        assert np.all((R[idx] == 1) | (R[idx] == 254)), 'location map inconsistent'
        R[idx] = np.where(R[idx] == 1, 0, 255)
        rec = R.reshape(rec.shape)
    return rec, payload
