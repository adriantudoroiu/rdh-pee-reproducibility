"""E9: color images (Section 5.10).

The 24 Kodak and the five color USC-SIPI images (Baboon, Airplane, Peppers, Sailboat, Splash). Each RGB channel is
embedded as a gray image.

Part A, two-layer scheme (rdh/color.py), payload per channel 0.05 to 1.00 bits per sample in steps of 0.05:
  MEAN, BEST-SINGLE and COND-OPT as in E2; MEAN+IC and COND-OPT+IC add the inter-channel term (R and B use the
  prediction error of G). Every embedding is decoded and checked. From these curves, for a total payload of 0.3, 0.9
  and 1.5 bpp (0.1, 0.3 and 0.5 bits per sample on average):
  equal   the same payload in each channel;
  optimal the split among the channels, on the 0.05 grid, with minimum total distortion.
  The PSNR is reported in three ways: from the MSE over the three channels, as the mean of the channel PSNRs, and on
  the BT.601 luma.
Part B, raster PEE with and without stop rule (E1) on each channel, MED and COND, 0.1 and 0.25 bits per sample; and,
  per image, the correlation between the MEAN prediction errors of R and G and of B and G, and the share of
  saturated pixels (0 or 255) in each channel.

Usage:  python experiments/e9_color.py [twolayer|raster|summary]   (default: all three)
Output: results/e9_color_curves.csv, results/e9_color_twolayer.csv, results/e9_color_stoprule.csv,
        results/e9_color_correlation.csv, results/e9_color_summary.csv
"""
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from PIL import Image

import common
import e1_stop_rule as e1
import e2_two_layer as e2
from rdh import color
from rdh import raster

DATASETS = ("kodak_color", "sipi_color")
GRID = np.round(np.arange(1, 21) * 0.05, 2)  # bits per sample in one channel
STEP = 0.05
TOTALS = (0.1, 0.3, 0.5)  # average bits per sample; the total payload is 3 times this, in bpp
SEED = 7
# (candidates, inter-channel term); the +IC methods reuse the G channel of the method without it
METHODS = {
    "MEAN": (e2.METHODS["MEAN"], False),
    "MEAN+IC": (e2.METHODS["MEAN"], True),
    "COND-OPT": (e2.METHODS["COND-OPT"], False),
    "COND-OPT+IC": (e2.METHODS["COND-OPT"], True),
    "BEST-SINGLE": (e2.METHODS["BEST-SINGLE"], False),
}
NAMES = "RGB"


def load_rgb(path):
    return np.asarray(Image.open(path).convert("RGB"), dtype=np.int32)


def channel_payload(c, nbits):
    return np.random.RandomState(SEED + 100 * c).randint(0, 2, size=nbits).astype(np.int32)


def channel_curve(chan, c, candidates, ref):
    """Embed one channel at every rate of GRID (stops at the first rate that does not fit).

    Returns {rate: (row, difference image)}.
    """
    out = {}
    for rate in GRID:
        nbits = int(rate * chan.size)
        payload = channel_payload(c, nbits)
        st, info = color.embed_channel(chan, payload, candidates, ref=ref)
        if st is None:
            break
        rec, bits = color.extract_channel(st, info, ref=ref)
        ok = bool(np.array_equal(rec, chan) and np.array_equal(bits[:nbits], payload))
        d = (st - chan).astype(np.int8)
        lay = info["layers"]
        row = dict(channel=NAMES[c], rate=float(rate), nbits=nbits, D=float(np.sum(d.astype(np.int64) ** 2)), ok=ok,
                   T1=lay[0]["T"], T2=lay[1]["T"], k1=lay[0]["k"], k2=lay[1]["k"],
                   pred1=str(lay[0]["pred"]), pred2=str(lay[1]["pred"]))
        out[float(rate)] = (row, d)
    return out


def allocations(curves, total):
    """Equal and minimum-distortion splits of 3 * total among the channels, on the grid."""
    units = int(round(3 * total / STEP))
    res = {}
    eq = round(total, 2)
    if all(eq in curves[c] for c in range(3)):
        res["equal"] = (eq, eq, eq)
    best = None
    for ur in range(1, units - 1):
        for ug in range(1, units - ur):
            ub = units - ur - ug
            rates = (round(ur * STEP, 2), round(ug * STEP, 2), round(ub * STEP, 2))
            if all(rates[c] in curves[c] for c in range(3)):
                dist = sum(curves[c][rates[c]][0]["D"] for c in range(3))
                if best is None or dist < best[0]:
                    best = (dist, rates)
    if best is not None:
        res["optimal"] = best[1]
    return res


def process_twolayer(job):
    dataset, path = job
    img = load_rgb(path)
    name = common.image_name(path)
    curve_rows, alloc_rows = [], []
    base_g = {}
    for method, (candidates, ic) in METHODS.items():
        curves = {}
        for c in color.ORDER:
            if ic and c == color.REF:
                curves[c] = base_g[method.replace("+IC", "")]
                continue
            ref = img[..., color.REF] if ic else None
            curves[c] = channel_curve(img[..., c], c, candidates, ref)
            for rate, (row, _) in curves[c].items():
                curve_rows.append(dict(dataset=dataset, image=name, method=method, **row))
        if not ic:
            base_g[method] = curves[color.REF]
        for total in TOTALS:
            for alloc, rates in allocations(curves, total).items():
                marked = img + np.stack([curves[c][rates[c]][1] for c in range(3)], axis=-1).astype(np.int32)
                p_rgb, p_mean, p_y = color.psnr_variants(img, marked)
                alloc_rows.append(dict(dataset=dataset, image=name, method=method, total=total, bpp=round(3 * total, 2),
                                       alloc=alloc, rR=rates[0], rG=rates[1], rB=rates[2], psnr_rgb=p_rgb,
                                       psnr_mean=p_mean, psnr_y=p_y,
                                       ok=all(curves[c][rates[c]][0]["ok"] for c in range(3))))
        if ic:
            base_g.pop(method.replace("+IC", ""), None)
    return curve_rows, alloc_rows


def process_raster(job):
    dataset, path = job
    img = load_rgb(path)
    name = common.image_name(path)
    rows = []
    for rate in (0.1, 0.25):
        for pname in ("MED", "COND"):
            pid = raster.PREDICTORS[pname]
            marked = {False: img.copy(), True: img.copy()}
            ts = []
            for c in range(3):
                chan = img[..., c].copy()
                nbits = int(rate * chan.size)
                T, lm = e1.find_threshold(chan, pid, nbits)
                ts.append(T)
                if T is None:
                    break
                bits = np.random.RandomState(e1.SEED).randint(0, 2, size=nbits + lm).astype(np.int32)
                for stop in (False, True):
                    st, n = raster.embed(chan, pid, e1.TAU, T, bits, stop)
                    marked[stop][..., c] = st if n >= len(bits) else -1
            for stop in (False, True):
                ok = None not in ts and marked[stop].min() >= 0
                p = color.psnr_variants(img, marked[stop])[0] if ok else np.nan
                rows.append(dict(dataset=dataset, image=name, rate=rate, bpp=round(3 * rate, 2), predictor=pname,
                                 stop=stop, psnr_rgb=p, T_R=ts[0] if ts else None,
                                 T_G=ts[1] if len(ts) > 1 else None, T_B=ts[2] if len(ts) > 2 else None))
    return rows


def run(fn, jobs):
    out, t0 = [], time.time()
    with Pool(common.workers()) as pool:
        for k, r in enumerate(pool.imap_unordered(fn, jobs, chunksize=1), 1):
            out.append(r)
            if k % 5 == 0 or k == len(jobs):
                print(f"  {k}/{len(jobs)} images, {time.time() - t0:.0f} s", flush=True)
    return out


def bootstrap(d, rng, draws=10000):
    d = np.asarray(d, float)
    m = d[rng.integers(0, len(d), (draws, len(d)))].mean(axis=1)
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)


def mean_error(chan):
    """MEAN prediction error (rounded mean of the four neighbors) of the inner pixels."""
    c = chan.astype(np.float64)
    p = np.floor((c[:-2, 1:-1] + c[2:, 1:-1] + c[1:-1, :-2] + c[1:-1, 2:]) / 4 + 0.5)
    return (c[1:-1, 1:-1] - p).ravel()


def process_correlation(job):
    dataset, path = job
    img = load_rgb(path)
    e = [mean_error(img[..., c]) for c in range(3)]
    sat = [float(np.mean((img[..., c] == 0) | (img[..., c] == 255))) for c in range(3)]
    return dict(dataset=dataset, image=common.image_name(path), r_RG=float(np.corrcoef(e[0], e[1])[0, 1]),
                r_BG=float(np.corrcoef(e[2], e[1])[0, 1]), sat_R=sat[0], sat_G=sat[1], sat_B=sat[2])


def summary():
    """Print the statistics of Section 5.10 and write them to results/e9_color_summary.csv."""
    rng = np.random.default_rng(2026)
    tw = pd.read_csv(common.result_path("e9_color_twolayer.csv"))
    cu = pd.read_csv(common.result_path("e9_color_curves.csv"))
    rows = []

    def add(group, comp, bpp, d, boot=True):
        d = pd.Series(d).dropna()
        if len(d) == 0:
            return
        m, lo, hi = bootstrap(d, rng) if boot and len(d) > 1 else (d.mean(), np.nan, np.nan)
        rows.append(dict(group=group, comparison=comp, bpp=bpp, n=len(d), mean=m, lo=lo, hi=hi,
                         min=d.min(), max=d.max()))

    print(f"Two-layer: {len(cu)} channel embeddings, all decoded exactly: {bool(cu.ok.all())}; "
          f"images with results: {tw.image.nunique()} of {cu.image.nunique()}")
    eq = tw[tw.alloc == "equal"]
    for bpp, s in eq.groupby("bpp"):
        w = s.pivot_table(index=["dataset", "image"], columns="method", values="psnr_rgb").dropna()
        add("absolute", "MEAN, PSNR over RGB", bpp, w.MEAN, boot=False)
        for a, b in (("COND-OPT", "MEAN"), ("BEST-SINGLE", "MEAN"), ("COND-OPT", "BEST-SINGLE"),
                     ("MEAN+IC", "MEAN"), ("COND-OPT+IC", "COND-OPT")):
            add("equal split", f"{a} - {b}", bpp, w[a] - w[b])
        for ds in DATASETS:
            if ds in w.index.get_level_values(0):
                x = w.xs(ds, level="dataset")
                add("image set", f"COND-OPT - MEAN, {ds}", bpp, x["COND-OPT"] - x.MEAN)
                add("image set", f"MEAN+IC - MEAN, {ds}", bpp, x["MEAN+IC"] - x.MEAN)
        for col in ("psnr_mean", "psnr_y"):
            v = s.pivot_table(index="image", columns="method", values=col).dropna()
            add("PSNR definition", f"COND-OPT - MEAN, {col}", bpp, v["COND-OPT"] - v.MEAN)
        g = s.pivot_table(index="image", columns="method", values=["psnr_rgb", "psnr_mean", "psnr_y"]).dropna()
        gd = pd.DataFrame({c: g[(c, "COND-OPT")] - g[(c, "MEAN")] for c in ("psnr_rgb", "psnr_mean", "psnr_y")})
        add("PSNR definition", "spread of the COND-OPT - MEAN gain over the three definitions", bpp,
            gd.max(axis=1) - gd.min(axis=1), boot=False)
        add("PSNR definition", "images whose COND-OPT - MEAN gain changes sign", bpp,
            [float(((gd > 0.005).any(axis=1) & (gd < -0.005).any(axis=1)).sum())], boot=False)
        add("PSNR definition", "luma PSNR - PSNR over RGB, MEAN", bpp,
            s[s.method == "MEAN"].psnr_y - s[s.method == "MEAN"].psnr_rgb, boot=False)
        # small test sets: 2.5 and 97.5 percentiles of the mean over 5 random images (10,000 draws, seed 0)
        a = (w["COND-OPT"] - w.MEAN).to_numpy()
        rs = np.random.default_rng(0)
        k = min(5, len(a))
        means = a[np.array([rs.choice(len(a), k, replace=False) for _ in range(10000)])].mean(axis=1)
        rows.append(dict(group="test-set size", comparison="COND-OPT - MEAN, mean over 5 random images", bpp=bpp,
                         n=k, mean=a.mean(), lo=np.percentile(means, 2.5), hi=np.percentile(means, 97.5),
                         min=means.min(), max=means.max()))
    for col in ("psnr_rgb", "psnr_y"):
        al = tw.pivot_table(index=["image", "bpp", "method"], columns="alloc", values=col).dropna()
        for (bpp, m), g in al.groupby(level=["bpp", "method"]):
            add("allocation", f"optimal - equal split, {m}, {col}", bpp, g.optimal - g.equal)
    # the same images in gray (E2, BT.601 conversion), at the same average payload per sample
    try:
        g2 = pd.read_csv(common.result_path("e2_twolayer_kodak_sipi.csv"))
        g2 = g2[g2.image.isin(set(tw.image))].pivot_table(index=["image", "payload"], columns="method",
                                                          values="psnr").dropna()
        for total in TOTALS:
            key = f"{total}bpp"
            if key in g2.index.get_level_values(1):
                g = g2.xs(key, level="payload")
                add("gray", f"COND-OPT - MEAN, gray versions at {total} bpp", round(3 * total, 2), g["COND-OPT"] - g.MEAN)
    except FileNotFoundError:
        pass
    o = tw.pivot_table(index=["image", "bpp"], columns=["method", "alloc"], values="psnr_rgb")
    for bpp, g in o.groupby(level="bpp"):
        add("allocation", "MEAN+IC optimal split - MEAN equal split", bpp,
            g[("MEAN+IC", "optimal")] - g[("MEAN", "equal")])
    try:
        sr = pd.read_csv(common.result_path("e9_color_stoprule.csv"))
        w = sr.pivot_table(index=["image", "bpp", "stop"], columns="predictor", values="psnr_rgb")
        for bpp in sorted(sr.bpp.unique()):
            for p in ("MED", "COND"):
                a = w.xs((bpp, False), level=["bpp", "stop"])[p]
                b = w.xs((bpp, True), level=["bpp", "stop"])[p]
                add("stop rule", f"loss without stop rule, {p}", bpp, b - a)
            for stop in (True, False):
                x = w.xs((bpp, stop), level=["bpp", "stop"]).dropna()
                add("stop rule", f"COND - MED, {'with' if stop else 'without'} stop rule", bpp, x.COND - x.MED)
    except FileNotFoundError:
        pass
    try:
        cr = pd.read_csv(common.result_path("e9_color_correlation.csv"))
        for ds, g in cr.groupby("dataset"):
            for col in ("r_RG", "r_BG"):
                d = g[col]
                rows.append(dict(group="image set", comparison=f"correlation of MEAN errors {col}, {ds}", bpp=np.nan,
                                 n=len(d), mean=d.median(), lo=np.nan, hi=np.nan, min=d.min(), max=d.max()))
    except FileNotFoundError:
        pass
    out = pd.DataFrame(rows)
    out.to_csv(common.result_path("e9_color_summary.csv"), index=False)
    with pd.option_context("display.width", 200, "display.max_rows", 500, "display.max_colwidth", 70):
        print(out.round(3).to_string(index=False))


if __name__ == "__main__":
    parts = sys.argv[1:] or ["twolayer", "raster", "summary"]
    jobs = [(ds, f) for ds in DATASETS for f in common.dataset_files(ds)]
    if "twolayer" in parts:
        res = run(process_twolayer, jobs)
        pd.DataFrame([r for cr, _ in res for r in cr]).to_csv(common.result_path("e9_color_curves.csv"), index=False)
        pd.DataFrame([r for _, ar in res for r in ar]).to_csv(common.result_path("e9_color_twolayer.csv"), index=False)
    if "raster" in parts:
        res = run(process_raster, jobs)
        pd.DataFrame([r for rows in res for r in rows]).to_csv(common.result_path("e9_color_stoprule.csv"), index=False)
        pd.DataFrame(run(process_correlation, jobs)).to_csv(common.result_path("e9_color_correlation.csv"), index=False)
    if "summary" in parts:
        summary()
