"""Full decoding check of raster PEE with stop rule and location map (Section 4.4).

Usage:  python experiments/verify_raster.py
"""
import numpy as np

import common
from rdh import raster

TAU = 25.0


def stop_position(img, pid, T, bits):
    """Replay the encoder and return the last processed pixel and the marked image."""
    h, w = img.shape
    valid = (img >= T) & (img <= 255 - T)
    tmp = img.copy()
    count, last = 0, None
    for i in range(1, h):
        for j in range(1, w - 1):
            if count >= len(bits):
                return last, tmp, valid
            if not valid[i, j]:
                continue
            p = raster.predict(tmp, i, j, pid, TAU)
            e = tmp[i, j] - p
            if -T <= e < T:
                tmp[i, j] = p + 2 * e + bits[count]
                count += 1
            else:
                tmp[i, j] = p + (e + T if e >= T else e - T)
            last = (i, j)
    return last, tmp, valid


if __name__ == "__main__":
    files = common.dataset_files("boss")[:12] + common.dataset_files("kodak")[:6]
    ok = total = 0
    for path in files:
        img = common.load_gray(path)
        for bpp in (0.1, 0.25):
            nbits = int(bpp * img.size)
            for pid in raster.PREDICTORS.values():
                T, lm = raster.initial_threshold(img, pid, TAU, nbits)
                if T is None:
                    continue
                bits = np.random.RandomState(3).randint(0, 2, size=nbits + lm).astype(np.int32)
                st, n = raster.embed(img, pid, TAU, T, bits, True)
                if n < len(bits):
                    continue
                last, replay, valid = stop_position(img, pid, T, bits)
                assert np.array_equal(replay, st), "encoder replay differs from the compiled encoder"
                rec, extracted = raster.decode(st, valid, pid, TAU, T, last[0], last[1])
                total += 1
                ok += int(np.array_equal(rec, img) and np.array_equal(extracted, bits))
    print(f"Raster PEE (stop rule + location map): {ok}/{total} embeddings recovered exactly")
