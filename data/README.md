# Test images

The images are not distributed with this repository; they are downloaded from their original sources. After
downloading, check that you have exactly the files used in the paper:

```
python data/checksums.py verify
```

| Folder | Content | How to obtain |
|---|---|---|
| `kodak_color/` | the 24 Kodak PhotoCD images (768 × 512, color) | `python data/download_kodak.py` |
| `kodak/` | the same images converted to gray with PIL `convert("L")` (ITU-R BT.601) | created by the same script |
| `sipi_color/` | the five color USC-SIPI originals (Baboon, Airplane, Peppers, Sailboat, Splash; 512 × 512) | created by `python data/download_sipi.py` |
| `sipi/` | ten USC-SIPI images: Boat, Couple, Bridge, Man, Airport (gray originals); Baboon, Airplane, Peppers, Sailboat, Splash (converted from color with PIL `convert("L")`) | `python data/download_sipi.py` |
| `boss/` | BOSSbase 1.01, 10,000 gray images of 512 × 512 in PGM format | download `BOSSbase_1.01.zip` from the BOSS website (Bas, Filler and Pevný, IH 2011) and unpack it into `data/boss/` |

`boss_random_sample.txt` lists the 1000 images of the random BOSSbase sample used for the replication (seed 2026,
drawn from the images that are not among the first 1000 in lexicographic order); `python data/make_boss_sample.py`
recreates the list and checks it against this file.

Notes:

* Lena, Elaine and Tiffany were not available from USC-SIPI when the study was made and are not used.
* An image that cannot be downloaded is reported and skipped, never replaced by a placeholder.
* The checksums in `checksums_sha256.txt` use paths relative to `data/`; for BOSSbase they include the folder created
  when the archive is unpacked. If your folder name differs, the checksums of the individual files still apply.
* To keep the images elsewhere, set the environment variable `RDH_DATA` to that folder.
