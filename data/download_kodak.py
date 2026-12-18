"""Download the 24 Kodak images and store the color originals and their gray (PIL 'L', BT.601) versions.

Usage:  python data/download_kodak.py
Output: data/kodak_color/kodimNN.png and data/kodak/kodimNN.png
"""
import io
import os
import urllib.request

from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
URL = "http://r0k.us/graphics/kodak/kodak/kodim{:02d}.png"

if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "kodak_color"), exist_ok=True)
    os.makedirs(os.path.join(HERE, "kodak"), exist_ok=True)
    for i in range(1, 25):
        name = f"kodim{i:02d}.png"
        color_path = os.path.join(HERE, "kodak_color", name)
        if not os.path.exists(color_path):
            with urllib.request.urlopen(URL.format(i), timeout=60) as r:
                Image.open(io.BytesIO(r.read())).convert("RGB").save(color_path)
        Image.open(color_path).convert("L").save(os.path.join(HERE, "kodak", name))
        print("ok", name)
