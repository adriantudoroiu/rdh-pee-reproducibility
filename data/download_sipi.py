"""Download the USC-SIPI test images used in the paper and convert them to gray (PIL 'L', BT.601).

Images that cannot be downloaded are skipped and reported; nearly uniform responses (error pages) are rejected.
The five color originals are also kept in color, for the experiment on color images (E9).

Usage:  python data/download_sipi.py
Output: data/sipi/<name>.png, data/sipi_color/<name>.png
"""
import io
import os
import urllib.parse
import urllib.request

import numpy as np
from PIL import Image

HERE = os.path.dirname(os.path.abspath(__file__))
# (file name, USC-SIPI identifier); the first five are gray originals, the others are converted from color
IMAGES = [("boat", "boat.512"), ("couple", "5.2.08"), ("bridge", "5.2.10"), ("man", "5.3.01"), ("airport", "5.3.02"),
          ("baboon", "4.2.03"), ("airplane", "4.2.05"), ("peppers", "4.2.07"), ("sailboat", "4.2.06"),
          ("splash", "4.2.01")]
BASE = "https://sipi.usc.edu/database/download.php?"

if __name__ == "__main__":
    out = os.path.join(HERE, "sipi")
    out_color = os.path.join(HERE, "sipi_color")
    os.makedirs(out, exist_ok=True)
    os.makedirs(out_color, exist_ok=True)
    saved = 0
    for name, sid in IMAGES:
        try:
            url = BASE + urllib.parse.urlencode({"vol": "misc", "img": sid})
            req = urllib.request.Request(url, headers={"User-Agent": "rdh-reproducibility-study"})
            with urllib.request.urlopen(req, timeout=60) as r:
                original = Image.open(io.BytesIO(r.read()))
            img = original.convert("L")
            if np.asarray(img, float).std() < 10:
                raise ValueError("nearly uniform image, probably not the requested file")
            img.save(os.path.join(out, f"{name}.png"))
            if original.mode == "RGB":
                original.save(os.path.join(out_color, f"{name}.png"))
            saved += 1
            print(f"ok      {name:<9} {sid}")
        except Exception as ex:
            print(f"FAILED  {name:<9} {sid}: {ex}")
    print(f"{saved}/{len(IMAGES)} images saved in {out}")
