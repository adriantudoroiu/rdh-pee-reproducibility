"""Raster PEE with a full bitstream, decoded from the marked image alone.

Unlike raster.py, pixels < T or > 255 - T are pre-shifted to T or 255 - T and their original values go into an
LZMA location map inside the stream. The 60-bit header (predictor, tau, T, stop position, map length) is written
into the LSBs of the last 60 pixels of the processed region.
Stream = [original LSBs of header pixels | location map | payload].
"""
import lzma

import numpy as np
from numba import njit

from .raster import predict, MED, GAP, CMEAN, COND
from .common import psnr

HDR_BITS = 60


@njit(cache=True)
def embed_stop(img, pid, tau, T, bits, s):
    """Returns (stego, bits embedded, stop index k (raster index in the processed region), ok)."""
    h, w = img.shape
    st = img.copy()
    idx = 0; nb = bits.shape[0]; last = -1
    k = -1
    for i in range(1, h):
        for j in range(1, w - 1):
            k += 1
            if idx >= nb:
                return st, idx, last, True
            x = st[i, j]
            if k > s and (x < T or x > 255 - T):
                return st, idx, last, False
            p = predict(st, i, j, pid, tau)
            e = x - p
            if -T <= e < T:
                st[i, j] = p + 2 * e + bits[idx]; idx += 1; last = k
            else:
                st[i, j] = p + (e + T if e >= T else e - T)
    return st, idx, last, idx >= nb


@njit(cache=True)
def decode_stop_nb(st, pid, tau, T, stop_k):
    h, w = st.shape
    rec = st.copy()
    out = np.empty(h * w, np.int32); nb = 0
    k = (h - 1) * (w - 2)
    for i in range(h - 1, 0, -1):
        for j in range(w - 2, 0, -1):
            k -= 1
            if k > stop_k:
                continue
            p = predict(rec, i, j, pid, tau)
            e2 = rec[i, j] - p
            if -2 * T <= e2 < 2 * T:
                out[nb] = e2 & 1; nb += 1
                rec[i, j] = p + (e2 >> 1)
            elif e2 >= 2 * T:
                rec[i, j] = p + e2 - T
            else:
                rec[i, j] = p + e2 + T
    return rec, out[:nb][::-1].copy()


def _varint(vals):
    b = bytearray()
    for v in vals:
        v = int(v)
        while v >= 128:
            b.append((v & 127) | 128); v >>= 7
        b.append(v)
    return bytes(b)


def _unvarint(buf, n):
    out = []; pos = 0
    for _ in range(n):
        v = 0; sh = 0
        while True:
            c = buf[pos]; pos += 1
            v |= (c & 127) << sh; sh += 7
            if c < 128:
                break
        out.append(v)
    return out, pos


_FILTERS = [{"id": lzma.FILTER_LZMA2, "preset": 9 | lzma.PRESET_EXTREME, "dict_size": 1 << 20}]


def lm_encode(flat_sub, T):
    """flat_sub: original values of the processed pixels up to bound s. Returns compressed location map bytes (b'' if empty)."""
    low = flat_sub < T; high = flat_sub > 255 - T
    idx = np.nonzero(low | high)[0]
    if len(idx) == 0:
        return b"", idx
    gaps = np.diff(idx, prepend=-1) - 1
    val = np.where(low[idx], T - flat_sub[idx], 128 + (flat_sub[idx] - (255 - T)))
    payload = _varint([len(idx)]) + _varint(gaps) + bytes(val.astype(np.uint8).tobytes())
    return lzma.compress(payload, format=lzma.FORMAT_RAW, filters=_FILTERS), idx


def lm_decode(buf, T):
    if len(buf) == 0:
        return np.zeros(0, np.int64), np.zeros(0, np.int64)
    raw = lzma.decompress(buf, format=lzma.FORMAT_RAW, filters=_FILTERS)
    (n,), p = _unvarint(raw, 1)
    gaps, p2 = _unvarint(raw[p:], n)
    val = np.frombuffer(raw[p + p2:p + p2 + n], np.uint8).astype(np.int64)
    idx = np.cumsum(np.array(gaps, np.int64) + 1) - 1
    orig = np.where(val >= 128, 255 - T + (val - 128), T - val)
    return idx, orig


def _bits_of(x, n):
    return [(x >> (n - 1 - k)) & 1 for k in range(n)]


def _int_of(bits):
    v = 0
    for b in bits:
        v = (v << 1) | int(b)
    return v


def _header(pid, tau, T, stop_k, lm_bytes):
    return np.array(_bits_of(pid, 2) + _bits_of(int(tau), 8) + _bits_of(T, 6) + _bits_of(stop_k, 20) + _bits_of(lm_bytes, 24), np.int32)


def encode(img, payload, pid, tau=25.0, Tmax=50):
    """Returns (stego, info) or (None, None) if the payload does not fit.

    info: T, lm_bytes, n_flagged, stop_k, s.
    """
    img = img.astype(np.int32)
    h, w = img.shape
    N = (h - 1) * (w - 2)
    lsb_tail = (img[1:, 1:-1].ravel()[N - HDR_BITS:] & 1).astype(np.int32)
    reg0 = img[1:, 1:-1].ravel()
    for T in range(1, Tmax + 1):
        s = N - HDR_BITS - 1
        best = None
        for it in range(8):
            lm, idx = lm_encode(reg0[:s + 1], T)
            pre = img.copy()
            R = pre[1:, 1:-1].ravel().copy()
            R[:s + 1] = np.clip(R[:s + 1], T, 255 - T)
            pre[1:, 1:-1] = R.reshape(h - 1, w - 2)
            lmbits = np.unpackbits(np.frombuffer(lm, np.uint8)).astype(np.int32) if len(lm) else np.zeros(0, np.int32)
            stream = np.concatenate([lsb_tail, lmbits, payload.astype(np.int32)])
            st, nemb, stop_k, ok = embed_stop(pre, pid, tau, T, stream, s)
            if not ok or nemb < len(stream) or stop_k > N - HDR_BITS - 1:
                break
            best = (st, stop_k, s, lm, len(idx))
            ns = min(N - HDR_BITS - 1, stop_k + 256)
            if ns >= s:
                break
            s = ns
        if best is None:
            continue
        st, stop_k, s, lm, nflag = best
        hdr = _header(pid, tau, T, stop_k, len(lm))
        R = st[1:, 1:-1].ravel().copy()
        R[N - HDR_BITS:] = (R[N - HDR_BITS:] & ~1) | hdr
        st[1:, 1:-1] = R.reshape(h - 1, w - 2)
        return st, dict(T=T, lm_bytes=len(lm), lm_bits=8 * len(lm), n_flagged=nflag, stop_k=stop_k, s=s, hdr_bits=HDR_BITS)
    return None, None


def decode(stego):
    st = stego.astype(np.int32)
    h, w = st.shape
    N = (h - 1) * (w - 2)
    hb = (st[1:, 1:-1].ravel()[N - HDR_BITS:] & 1).tolist()
    pid = _int_of(hb[0:2]); tau = float(_int_of(hb[2:10])); T = _int_of(hb[10:16]); stop_k = _int_of(hb[16:36]); lmb = _int_of(hb[36:60])
    rec, stream = decode_stop_nb(st, pid, tau, T, stop_k)
    lsb_tail = stream[:HDR_BITS]
    R = rec[1:, 1:-1].ravel().copy()
    R[N - HDR_BITS:] = (R[N - HDR_BITS:] & ~1) | lsb_tail
    lmbuf = np.packbits(stream[HDR_BITS:HDR_BITS + 8 * lmb].astype(np.uint8)).tobytes() if lmb else b""
    payload = stream[HDR_BITS + 8 * lmb:]
    idx, orig = lm_decode(lmbuf, T)
    if len(idx):
        R[idx] = orig
    rec[1:, 1:-1] = R.reshape(h - 1, w - 2)
    return rec, payload
