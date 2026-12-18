"""Round trip of PVO/IPVO and Hiary et al. on synthetic images with saturated regions."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rdh import pvo, hiary                                               # noqa: E402
from test_real_roundtrip import _images                                  # noqa: E402


def test_pvo_ipvo():
    done = 0
    for name, img in _images().items():
        for mode in (pvo.PVO, pvo.IPVO):
            for nb in (500, 1500):
                r = pvo.run(img.astype(np.int64), nb, mode)
                if r is None:
                    continue
                assert r["exact"], (name, mode, nb)
                done += 1
    assert done >= 6


def test_hiary():
    for name, img in _images().items():
        for fixed in (-1, 0, 3):
            st = img.astype(np.int32).copy()
            bits = np.random.RandomState(3).randint(0, 2, 2000).astype(np.int32)
            nemb, li, lj, pm = hiary.hiary_embed(st, bits, fixed)
            rec = st.copy()
            ext = hiary.hiary_extract(rec, pm, li, lj, fixed)
            assert np.array_equal(rec, img) and np.array_equal(ext, bits[:nemb]), (name, fixed)


if __name__ == "__main__":
    test_pvo_ipvo(); print("test_pvo_ipvo ok")
    test_hiary(); print("test_hiary ok")
