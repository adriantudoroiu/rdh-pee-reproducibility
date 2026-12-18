"""The color engine: identical to twolayer without the inter-channel term, and exactly reversible with it."""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rdh import color
from rdh import twolayer as tl


def smooth_rgb(seed, h=64, w=80):
    rng = np.random.RandomState(seed)
    base = rng.randint(0, 256, (h // 8 + 2, w // 8 + 2, 3)).astype(np.float64)
    big = np.kron(base, np.ones((8, 8, 1)))[:h, :w]
    for _ in range(3):  # blur, so that the channels are smooth and correlated like in a photograph
        big = (big + np.roll(big, 1, 0) + np.roll(big, 1, 1) + np.roll(big, -1, 0) + np.roll(big, -1, 1)) / 5
    lum = big.mean(axis=2, keepdims=True)
    img = 0.7 * lum + 0.3 * big + rng.normal(0, 2, big.shape)
    return np.clip(np.round(img), 0, 255).astype(np.int32)


CANDIDATES = [("single", p) for p in (tl.MEAN, tl.DIR, tl.MEDN, tl.GRAD)]


def test_same_as_twolayer_without_reference():
    img = smooth_rgb(0)
    for c in range(3):
        payload = np.random.RandomState(c).randint(0, 2, 600).astype(np.int32)
        a, _ = tl.embed(img[..., c], payload, CANDIDATES)
        b, _ = color.embed_channel(img[..., c], payload, CANDIDATES, ref=None)
        assert np.array_equal(a, b)


def test_roundtrip_with_reference():
    for seed in range(3):
        img = smooth_rgb(seed)
        ref = img[..., color.REF]
        for c in (0, 2):
            payload = np.random.RandomState(seed + c).randint(0, 2, 800).astype(np.int32)
            st, info = color.embed_channel(img[..., c], payload, CANDIDATES, ref=ref)
            assert st is not None
            rec, bits = color.extract_channel(st, info, ref=ref)
            assert np.array_equal(rec, img[..., c])
            assert np.array_equal(bits[:len(payload)], payload)


if __name__ == "__main__":
    test_same_as_twolayer_without_reference()
    test_roundtrip_with_reference()
    print("ok")
