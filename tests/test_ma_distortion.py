"""The PSNR model of ma2015 must match the actual error against the original image."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rdh import ma2015 as ma


def realised_sse(img, n_payload):
    """Mean SSE against the original over an all-zero and an all-one stream; equals the expectation for fair bits."""
    est = ma.estimate(img, n_payload)
    pre = ma.premodify(img).astype(np.int32)
    mask = ma.set_mask(ma.MA_SET)
    sse = []
    for v in (0, 1):
        st, nb = ma.embed(pre, mask, est["t_ac"], np.full(est["need"], v, dtype=np.int32))
        assert nb == est["need"]
        sse.append(float(np.sum((img.astype(np.int64) - st) ** 2)))
    return est, float(np.mean(sse))


def check(img, n_payload):
    est, sse = realised_sse(img, n_payload)
    model = 10 * np.log10(255 ** 2 * img.size / (sse + 0.5 * ma.header_size(img)))
    assert abs(model - est["psnr"]) < 1e-9, (model, est["psnr"])


def test_counterexample_zero_background():
    img = np.zeros((64, 64), dtype=np.int64)
    img[30, 30] = 128
    check(img, 100)


def test_smooth_with_saturated_pixels():
    rng = np.random.RandomState(1)
    img = 128 + rng.randint(-2, 3, (64, 64))
    for k in range(40):
        i, j = rng.randint(3, 64), rng.randint(2, 64)
        img[i, j] = 0 if k % 2 else 255
    check(img.astype(np.int64), 150)


if __name__ == "__main__":
    test_counterexample_zero_background()
    test_smooth_with_saturated_pixels()
    print("ok")
