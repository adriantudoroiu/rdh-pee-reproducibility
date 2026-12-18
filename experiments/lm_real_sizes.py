"""LZMA size of the location maps of the modelled engines versus their entropy estimate (Section 5.7).

Usage:  python experiments/lm_real_sizes.py      (after E2)
Output: results/lm_real_sizes.csv
"""
import lzma

import numpy as np
import pandas as pd

import common
from rdh import ma2015 as ma
from rdh.real_raster import _varint, _FILTERS


def lzma_bits(flags):
    idx = np.nonzero(flags.ravel())[0]
    if len(idx) == 0:
        return 0
    gaps = np.diff(idx, prepend=-1) - 1
    return 8 * len(lzma.compress(_varint([len(idx)]) + _varint(gaps), format=lzma.FORMAT_RAW, filters=_FILTERS)) + 24


def layer_flags(img, parity, t):
    h, w = img.shape
    ii, jj = np.indices((h, w))
    inner = (ii > 0) & (ii < h - 1) & (jj > 0) & (jj < w - 1) & ((ii + jj) % 2 == parity)
    return inner & ((img < t) | (img > 255 - t))


rows = []
for name, sets in (("boss", ["boss"]), ("bossR", ["bossR"]), ("kodak_sipi", ["kodak", "sipi"])):
    e2 = pd.read_csv(common.result_path(f"e2_twolayer_{name}.csv"), dtype={"image": str})
    e2 = e2[e2.method.isin(["MEAN", "COND-OPT"]) & e2.T1.notna()]
    paths = {common.image_name(f): f for s in sets for f in common.dataset_files(s)}
    cache = {}
    for r in e2.itertuples():
        f = paths.get(str(r.image))
        if f is None:
            continue
        img = cache.setdefault(f, common.load_gray(f, np.int64))
        real = lzma_bits(layer_flags(img, 0, int(r.T1))) + lzma_bits(layer_flags(img, 1, int(r.T2)))
        rows.append(dict(set=name, image=r.image, scheme="two-layer", method=r.method, payload=r.payload,
                         model_bits=r.lm_bits, real_bits=real))
    for f, img in cache.items():
        rows.append(dict(set=name, image=common.image_name(f), scheme="Ma et al.", method="Ma2015", payload="any",
                         model_bits=ma.location_map_size(img), real_bits=lzma_bits((img == 0) | (img == 255))))
df = pd.DataFrame(rows)
df.to_csv(common.result_path("lm_real_sizes.csv"), index=False)
for (s, sch), d in df.groupby(["set", "scheme"]):
    nz = d[d.model_bits > 0]
    print(f"{s:10s} {sch:9s} with a map {len(nz):5d}/{len(d):5d}: median model {nz.model_bits.median():7.0f} real {nz.real_bits.median():7.0f}; "
          f"mean model {nz.model_bits.mean():7.0f} real {nz.real_bits.mean():7.0f}")
