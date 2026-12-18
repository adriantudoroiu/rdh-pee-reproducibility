"""Helpers shared by the embedding engines."""
import math

import numpy as np


def psnr(a, b):
    """Peak signal-to-noise ratio (dB) between two 8-bit images."""
    mse = np.mean((a.astype(np.float64) - b.astype(np.float64)) ** 2)
    return float("inf") if mse == 0 else 10 * np.log10(255.0 ** 2 / mse)


def location_map_bits(n_total, n_marked):
    """Entropy estimate (bits) of a binary location map with n_marked of n_total positions, plus two length fields."""
    if n_total <= 0 or not 0 <= n_marked <= n_total:
        raise ValueError(f"need 0 <= n_marked <= n_total and n_total > 0, got {n_marked}, {n_total}")
    if n_marked == 0:
        return 0
    p = n_marked / n_total
    if p == 1.0:
        return 2 * int(math.log2(n_total) + 1)
    entropy = -p * math.log2(p) - (1 - p) * math.log2(1 - p)
    return int(math.ceil(n_total * entropy)) + 2 * int(math.log2(n_total) + 1)
