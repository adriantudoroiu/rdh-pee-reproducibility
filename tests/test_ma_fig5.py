"""Ma et al. (2015) against the 6x6 example of their Fig. 5 (MED + GAP, data 101, T_AC = 71).

Predictions and stego pixels match the figure; the printed complexities of Fig. 5(g) do not follow from Eqs.
(8)-(11) and (18) (e.g. 54 vs 61), so the selection step is not checked.
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rdh import ma2015 as ma

COVER = np.array([[143, 137, 140, 141, 136, 131], [141, 138, 139, 135, 138, 132], [137, 137, 137, 135, 134, 135],
                  [143, 138, 138, 140, 137, 132], [139, 139, 135, 137, 136, 135], [135, 138, 136, 134, 132, 132]], dtype=np.int64)
MED_EXP = np.array([[138, 136, 139, 137], [139, 137, 137, 132], [135, 137, 134, 132]])
GAP_EXP = np.array([[137, 136, 137, 136], [139, 137, 135, 133], [136, 137, 135, 133]])
AC_EXP = np.array([[54, 52, 77, 73], [53, 85, 73, 67], [69, 55, 61, 71]])
STEGO_EXP = np.array([[139, 141, 137, 132], [134, 137, 136, 136], [136, 133, 131, 131]])


def test_fig5():
    preds, ac, x = ma.all_predictions(COVER)
    assert np.array_equal(preds[ma.MED].reshape(3, 4), MED_EXP)
    assert np.array_equal(preds[ma.GAP].reshape(3, 4), GAP_EXP)
    mask = ma.set_mask((ma.MED, ma.GAP))
    ac_f, cap, cost, t4 = ma.analyze(COVER, mask)
    assert not np.array_equal(ac_f.reshape(3, 4), AC_EXP)          # the printed complexities are not reproducible
    selected = (AC_EXP <= 71).ravel()
    secret, bits, si = [1, 0, 1], [], 0
    for k in range(12):
        if cap[k]:
            bits.append(secret[si] if selected[k] else 0)
            si += selected[k]
    st, nb = ma.embed(COVER.astype(np.int32), mask, 10 ** 9, np.array(bits, np.int32))
    sel2 = selected.reshape(3, 4)
    assert np.array_equal(st[3:, 2:][sel2], STEGO_EXP[sel2]) and si == 3
    rec, ext = ma.decode(st, mask, 10 ** 9, len(bits))
    assert np.array_equal(rec, COVER)


if __name__ == "__main__":
    test_fig5()
    print("ok")
