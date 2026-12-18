"""The ma2015 engine must recover the original image, 0 and 255 included."""
import os, sys
import numpy as np

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rdh import ma2015 as ma


def test_original_recovered_with_saturated_pixels():
    rng = np.random.RandomState(0)
    img = np.full((64, 64), 128, dtype=np.int64)
    img += rng.randint(-3, 4, img.shape)
    img[10, 10], img[40, 20] = 0, 255
    payload = rng.randint(0, 2, 100).astype(np.int32)
    value, ok, est = ma.run(img, payload)
    assert value is not None, "payload did not fit"
    assert ok, "original image or payload not recovered"


if __name__ == "__main__":
    test_original_recovered_with_saturated_pixels()
    print("ok")
