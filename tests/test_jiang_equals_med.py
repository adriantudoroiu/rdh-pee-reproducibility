"""Documents a known issue: the implemented Jiang et al. predictor is identical to MED."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rdh import ma2015 as ma


def test_jiang_equals_med_on_exhaustive_grid():
    rng = np.random.RandomState(0)
    img = rng.randint(0, 256, (6, 6)).astype(np.int64)
    out = np.empty(ma.N_PRED, np.int64)
    # vary the three pixels MED/Jiang depend on over a grid that includes the branch conditions
    vals = [0, 3, 5, 10, 11, 15, 20, 30, 50, 60, 100, 255]
    for n in vals:
        for w in vals:
            for nw in vals:
                img[2, 3], img[3, 2], img[2, 2] = n, w, nw
                ma.pixel_predictions(img, 3, 3, out)
                assert out[ma.MED] == out[ma.JIANG], (n, w, nw)


if __name__ == "__main__":
    test_jiang_equals_med_on_exhaustive_grid()
    print("ok")
