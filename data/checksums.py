"""SHA-256 checksums of the test images, so that others can check that they use exactly the same files.

Usage:  python data/checksums.py create    (writes data/checksums_sha256.txt from the local images)
        python data/checksums.py verify    (compares the local images with data/checksums_sha256.txt)
"""
import glob
import hashlib
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
LIST = os.path.join(HERE, "checksums_sha256.txt")
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "experiments"))
import common  # noqa: E402


def used_files():
    files = []
    for name in ("kodak", "kodak_color", "sipi", "sipi_color"):
        files += sorted(glob.glob(os.path.join(common.DATA, name, "*.png")))
    for kind in ("boss", "bossR"):
        files += common.boss_files(kind)
    return files


def sha256(path):
    with open(path, "rb") as f:
        return hashlib.sha256(f.read()).hexdigest()


def rel(path):
    return os.path.relpath(path, common.DATA).replace(os.sep, "/")


if __name__ == "__main__":
    mode = sys.argv[1] if len(sys.argv) > 1 else "verify"
    if mode == "create":
        with open(LIST, "w") as f:
            for p in used_files():
                f.write(f"{sha256(p)}  {rel(p)}\n")
        print("written", LIST)
    else:
        expected = dict(line.split()[::-1] for line in open(LIST) if line.strip())
        bad = missing = 0
        for name, digest in expected.items():
            path = os.path.join(common.DATA, name)
            if not os.path.exists(path):
                missing += 1
            elif sha256(path) != digest:
                bad += 1
                print("DIFFERENT:", name)
        print(f"{len(expected) - bad - missing} identical, {bad} different, {missing} missing")
