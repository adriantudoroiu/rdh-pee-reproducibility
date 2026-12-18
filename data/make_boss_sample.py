"""Recreate the random BOSSbase sample (1000 images, seed 2026, drawn from the 9000 after the first 1000).

Usage:  python data/make_boss_sample.py      (checks against data/boss_random_sample.txt)
"""
import glob
import os
import random

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    images = os.environ.get("RDH_DATA", HERE)  # folder that contains boss/
    files = sorted(glob.glob(os.path.join(images, "boss", "**", "*.pgm"), recursive=True))
    if len(files) != 10000:
        raise SystemExit(f"expected 10,000 BOSSbase images in data/boss, found {len(files)}")
    first = set(files[:1000])
    sample = sorted(random.Random(2026).sample([f for f in files if f not in first], 1000))
    names = [os.path.basename(f) for f in sample]
    path = os.path.join(HERE, "boss_random_sample.txt")
    if os.path.exists(path):
        with open(path) as f:
            same = f.read().split() == names
        print("matches the list used in the paper" if same else "WARNING: differs from data/boss_random_sample.txt")
    else:
        with open(path, "w") as f:
            f.write("\n".join(names))
        print("written", path)
