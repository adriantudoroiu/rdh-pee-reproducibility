"""Round trip of the three real-bitstream engines on synthetic images with saturated regions."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "experiments"))
from rdh import real_raster, real_twolayer, real_ma, ma2015            # noqa: E402
from rdh.raster import MED, CMEAN, COND                                 # noqa: E402


def _images():
    rs = np.random.RandomState(2026)
    y, x = np.mgrid[0:128, 0:128]
    smooth = 128 + 60 * np.sin(x / 17.0) * np.cos(y / 23.0) + rs.normal(0, 3, (128, 128))
    textured = 128 + 40 * np.sin(x / 3.0) + 40 * np.cos(y / 5.0) + rs.normal(0, 12, (128, 128))
    saturated = smooth.copy()
    saturated[:30, :40] = 255
    saturated[90:, 70:] = 0
    saturated[50:60, :] += rs.normal(0, 40, (10, 128))
    return {k: np.clip(np.round(v), 0, 255).astype(np.int32)
            for k, v in dict(smooth=smooth, textured=textured, saturated=saturated).items()}


def _payload(n, seed=7):
    return np.random.RandomState(seed).randint(0, 2, n).astype(np.int32)


def test_real_raster():
    done = 0
    for name, img in _images().items():
        for pid in (MED, CMEAN, COND):
            for bpp in (0.05, 0.15):
                pl = _payload(int(bpp * img.size))
                st, info = real_raster.encode(img, pl, pid)
                if st is None:
                    continue
                rec, out = real_raster.decode(st)
                assert np.array_equal(rec, img), (name, pid, bpp)
                assert np.array_equal(out, pl), (name, pid, bpp)
                done += 1
    assert done >= 12


def test_real_twolayer():
    from e2_two_layer import METHODS
    names = list(METHODS)
    cand_lists = [METHODS[k] for k in names]
    done = 0
    for name, img in _images().items():
        for m in ("MEAN", "BEST-SINGLE", "COND-25"):
            for bpp in (0.1, 0.3):
                pl = _payload(int(bpp * img.size))
                st, info = real_twolayer.embed(img, pl, names.index(m), METHODS[m])
                if st is None:
                    continue
                rec, out = real_twolayer.decode(st, cand_lists)
                assert np.array_equal(rec, img), (name, m, bpp)
                assert np.array_equal(out, pl), (name, m, bpp)
                done += 1
    assert done >= 12


def test_real_ma():
    sets = [ma2015.ALL_SETS[-1], ma2015.ALL_SETS[0]]
    done = 0
    for name, img in _images().items():
        for s in sets:
            for nbits in (300, 1000, 3000):
                pl = _payload(nbits)
                st, info = real_ma.encode(img, pl, s)
                if st is None:
                    continue
                rec, out = real_ma.decode(st)
                assert np.array_equal(rec, img), (name, s, nbits)
                assert np.array_equal(out, pl), (name, s, nbits)
                done += 1
    assert done >= 8


if __name__ == "__main__":
    for f in (test_real_raster, test_real_twolayer, test_real_ma):
        f()
        print(f.__name__, "ok")
