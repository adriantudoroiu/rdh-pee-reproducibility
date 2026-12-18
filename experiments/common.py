"""Paths and image sets shared by the experiment scripts.

Images are read from data/ or from the directory in RDH_DATA (layout in data/README.md).
"""
import glob
import os
import sys

import numpy as np
from PIL import Image

REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA = os.environ.get("RDH_DATA", os.path.join(REPO, "data"))
RESULTS = os.environ.get("RDH_RESULTS", os.path.join(REPO, "results"))
LIMIT = int(os.environ.get("RDH_LIMIT", "0"))  # if > 0, use only the first LIMIT images of each data set (quick check)
FIGURES = os.path.join(REPO, "figures")
BOSS_RANDOM_LIST = os.path.join(REPO, "data", "boss_random_sample.txt")

sys.path.insert(0, REPO)
os.makedirs(RESULTS, exist_ok=True)


def workers():
    """Number of worker processes (environment variable RDH_WORKERS, default: all cores but one)."""
    return int(os.environ.get("RDH_WORKERS", max(1, (os.cpu_count() or 2) - 1)))


def boss_files(kind):
    """BOSSbase samples: 'boss' = first 1000 images in lexicographic order, 'bossR' = random sample (seed 2026)."""
    all_files = sorted(glob.glob(os.path.join(DATA, "boss", "**", "*.pgm"), recursive=True))
    if kind == "boss":
        return all_files[:1000]
    with open(BOSS_RANDOM_LIST) as f:
        names = set(f.read().split())
    return [f for f in all_files if os.path.basename(f) in names]


def dataset_files(name):
    """Image files of a data set: 'kodak', 'sipi', 'boss' or 'bossR'."""
    if name in ("boss", "bossR"):
        files = boss_files(name)
    else:
        files = sorted(glob.glob(os.path.join(DATA, name, "*.png")))
    if not files:
        raise FileNotFoundError(f"no images found for '{name}' in {DATA}; see data/README.md")
    return files[:LIMIT] if LIMIT > 0 else files


def load_gray(path, dtype=np.int32):
    return np.asarray(Image.open(path).convert("L"), dtype=dtype)


def image_name(path):
    return os.path.splitext(os.path.basename(path))[0]


def result_path(name):
    return os.path.join(RESULTS, name)
