"""Figures 1-6 of the paper, generated from the files in results/.

Usage:  python experiments/make_figures.py
Output: figures/fig1_neighbourhood ... fig6_provenance (.png and .pdf)
"""
import os

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

import common  # noqa: E402

os.makedirs(common.FIGURES, exist_ok=True)
plt.rcParams.update({"font.size": 9, "font.family": "STIXGeneral", "mathtext.fontset": "stix", "axes.grid": True,
                     "grid.color": "#e3e3e3", "grid.linewidth": 0.6, "axes.axisbelow": True, "axes.linewidth": 0.7,
                     "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
                     "legend.fontsize": 8, "axes.titlesize": 9, "axes.titlelocation": "left", "figure.dpi": 150,
                     "savefig.bbox": "tight", "savefig.pad_inches": 0.03})
BLUE, ORANGE, GREEN, VIOLET, INK = "#2a78d6", "#eb6834", "#1baa7a", "#4a3aa7", "#333333"  # distinguishable with color blindness
PREDICTORS = ["MED", "GAP", "CMEAN", "COND"]
E2_PAYLOADS = ["10000b", "20000b", "0.1bpp", "0.2bpp", "0.3bpp", "0.5bpp", "0.7bpp"]
read = lambda f, **kw: pd.read_csv(common.result_path(f), **kw)


def save(fig, name):
    fig.savefig(os.path.join(common.FIGURES, name + ".pdf"))
    fig.savefig(os.path.join(common.FIGURES, name + ".png"), dpi=600)
    plt.close(fig)


def payload_axis(ax):
    labels = [o.replace("bpp", "") if o.endswith("bpp") else f"{int(o[:-1]) // 1000}k" for o in E2_PAYLOADS]
    ax.set_xticks(range(len(E2_PAYLOADS)), labels)
    ax.set_xlabel("payload (10k, 20k: bits; others: bpp)")

def fig1_neighbourhood():
    """Pixel x and its neighbors; gray = causal, hatched = non-causal."""
    plt.rcParams["hatch.color"] = "#b5b5b5"
    cells = {(-2, 0): "NN", (-2, 1): "NNE", (-1, -1): "NW", (-1, 0): "N", (-1, 1): "NE",
             (0, -2): "WW", (0, -1): "W", (0, 0): "x", (0, 1): "E", (1, 0): "S"}
    noncausal = {(0, 1), (1, 0)}
    fig, ax = plt.subplots(figsize=(3.0, 2.7))
    for di in range(-2, 2):
        for dj in range(-2, 3):
            label = cells.get((di, dj), "")
            face, hatch = "white", None
            if label == "x":
                face = BLUE
            elif (di, dj) in noncausal:
                hatch = "////"
            elif label:
                face = "#D9D9D9"
            ax.add_patch(plt.Rectangle((dj, -di), 1, 1, facecolor=face, edgecolor=INK, lw=0.8, hatch=hatch))
            if label:
                ax.text(dj + 0.5, -di + 0.5, label, ha="center", va="center", fontsize=11,
                        color="white" if label == "x" else "k", fontweight="bold" if label == "x" else None,
                        bbox=dict(facecolor="white", edgecolor="none", pad=1.5) if hatch else None)
    keys = [plt.Rectangle((0, 0), 1, 1, facecolor=BLUE, edgecolor=INK, lw=0.6),
            plt.Rectangle((0, 0), 1, 1, facecolor="#D9D9D9", edgecolor=INK, lw=0.6),
            plt.Rectangle((0, 0), 1, 1, facecolor="white", edgecolor=INK, lw=0.6, hatch="////")]
    ax.legend(keys, ["current pixel", "causal", "non-causal"], ncol=3, loc="upper center", bbox_to_anchor=(0.5, 0.02),
              handlelength=1.2, columnspacing=1.2, handletextpad=0.5)
    ax.set_xlim(-2.03, 3.03)
    ax.set_ylim(-1.03, 3.03)
    ax.set_aspect("equal")
    ax.axis("off")
    save(fig, "fig1_neighbourhood")

def fig2_audit():
    au = read("e0_audit.csv")
    au["period"] = pd.cut(au.year, [2004, 2014, 2019, 2022, 2026], labels=["2005-14", "2015-19", "2020-22", "2023-26"])
    g = au.groupby("period", observed=True)
    cols = [("lena", "mentions Lena"), ("large_set", "mentions BOSSbase/BOWS-2/UCID"),
            ("stat_test", "reports a statistical test"), ("code", "links code")]
    fig, ax = plt.subplots(figsize=(7.0, 2.7))
    x = np.arange(len(g))
    for k, ((c, label), color) in enumerate(zip(cols, (BLUE, ORANGE, GREEN, VIOLET))):
        v = g[c].mean() * 100
        ax.bar(x + (k - 1.5) * 0.21, v, 0.19, label=label, color=color)
        for xi, vi in zip(x, v):
            ax.text(xi + (k - 1.5) * 0.21, vi + 1.2, f"{vi:.0f}", ha="center", fontsize=8, color=INK)
    ax.set_xticks(x, [f"{p.replace('-', '\u2013')}\n(n = {n})" for p, n in g.size().items()])
    ax.set_ylabel("share of papers (%)")
    ax.set_ylim(0, 82)
    ax.grid(axis="x", visible=False)
    ax.legend(ncol=4, loc="lower center", bbox_to_anchor=(0.5, 1.0), columnspacing=1.4, handlelength=1.2)
    save(fig, "fig2_audit")


def fig3_stop_rule():
    r = read("e1_raster_boss.csv")
    r = r[r.bpp < 0.5]  # at 0.5 bpp MED reaches the payload on one image only
    w = r.pivot_table(index=["image", "bpp", "stop"], columns="predictor", values="psnr").dropna()
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), layout="constrained", width_ratios=(1.15, 1))
    ticks, names = [], []
    for gi, bpp in enumerate((0.10, 0.25)):
        for k, p in enumerate(PREDICTORS):
            y = gi * 5 + k
            a = w.xs((bpp, False), level=["bpp", "stop"])[p].mean()
            b = w.xs((bpp, True), level=["bpp", "stop"])[p].mean()
            first = gi == 0 and k == 0
            ax[0].plot([a, b], [y, y], color="#b5b5b5", lw=1.6, zorder=1)
            ax[0].plot(b, y, "o", ms=6, color=BLUE, label="with stop rule" if first else None)
            ax[0].plot(a, y, "o", ms=6, mfc="white", mec=BLUE, mew=1.3, label="without stop rule" if first else None)
            ticks.append(y)
            names.append(p)
        ax[0].text(1.0, gi * 5 - 0.62, f"{bpp:.2f} bpp", transform=ax[0].get_yaxis_transform(), ha="right",
                   va="center", fontsize=8.5, fontweight="bold", color=INK)
    ax[0].set_yticks(ticks, names)
    ax[0].set_ylim(8.6, -1.1)
    ax[0].grid(axis="y", visible=False)
    ax[0].set_xlabel("mean PSNR (dB)")
    ax[0].set_title("(a)")
    ax[0].legend(ncol=2, loc="lower right", bbox_to_anchor=(1.0, 1.0), borderaxespad=0.1, handletextpad=0.2,
                 columnspacing=1.0)
    groups = []
    for bpp in (0.10, 0.25):
        for stop in (False, True):
            q = w.xs((bpp, stop), level=["bpp", "stop"])
            groups.append((f"{'with' if stop else 'without'}\n{bpp:.2f} bpp", (q.COND - q.MED).values))
    bx = ax[1].boxplot([v for _, v in groups], showfliers=False, widths=0.5, patch_artist=True)
    for k, box in enumerate(bx["boxes"]):
        box.set(facecolor=BLUE if k % 2 else "white", edgecolor=BLUE, lw=1.0, alpha=0.9)
        bx["medians"][k].set(color="white" if k % 2 else ORANGE, lw=1.6)
    for part in bx["whiskers"] + bx["caps"]:
        part.set(color=BLUE, lw=1.0)
    ax[1].set_xticks(range(1, len(groups) + 1), [label for label, _ in groups])
    ax[1].axhline(0, color=INK, lw=0.7, zorder=0)
    ax[1].grid(axis="x", visible=False)
    ax[1].set_xlabel("stop rule and payload")
    ax[1].set_ylabel("PSNR gain of COND over MED (dB)")
    ax[1].set_title("(b)")
    save(fig, "fig3_stop_rule")


def fig4_two_layer():
    t = read("e2_twolayer_boss.csv")
    w = t.pivot_table(index=["image", "payload"], columns="method", values="psnr").dropna()
    fig, ax = plt.subplots(1, 2, figsize=(7.0, 3.0), layout="constrained")
    for k, (method, color, marker, label) in enumerate((
            ("COND-OPT", BLUE, "o", r"conditional, $\tau$ optimized"), ("BEST-SINGLE", ORANGE, "s", "best single predictor"),
            ("COND-25", GREEN, "^", r"conditional, $\tau$ = 25"))):
        mu, lo, hi = [], [], []
        for pl in E2_PAYLOADS:
            d = (w[method] - w["MEAN"]).xs(pl, level="payload")
            boot = [np.random.default_rng(i).choice(d.values, len(d)).mean() for i in range(500)]
            mu.append(d.mean())
            lo.append(np.percentile(boot, 2.5))
            hi.append(np.percentile(boot, 97.5))
        ax[0].errorbar(np.arange(len(E2_PAYLOADS)) + (k - 1) * 0.09, mu, yerr=[np.subtract(mu, lo), np.subtract(hi, mu)],
                       marker=marker, ms=4.5, lw=1.4, elinewidth=1.0, capsize=2, color=color, label=label)
    ax[0].axhline(0, color=INK, lw=0.7, zorder=0)
    payload_axis(ax[0])
    ax[0].set_ylabel("PSNR gain over MEAN (dB)")
    ax[0].set_title("(a)")
    ax[0].legend(loc="upper left")
    c = t[t.method == "COND-OPT"].copy()
    c[["tau1", "tau2"]] = c[["tau1", "tau2"]].clip(upper=400)
    med = c.groupby("payload")[["tau1", "tau2"]].median().loc[E2_PAYLOADS]
    ax[1].plot(range(len(E2_PAYLOADS)), med.tau1, marker="o", ms=4.5, lw=1.4, color=BLUE, label="layer 1")
    ax[1].plot(range(len(E2_PAYLOADS)), med.tau2, marker="s", ms=4.5, lw=1.4, color=ORANGE, label="layer 2")
    payload_axis(ax[1])
    ax[1].set_ylabel(r"optimal threshold $\tau$ (median)")
    ax[1].set_title("(b)")
    ax[1].legend(loc="upper left")
    save(fig, "fig4_two_layer")
    return w


def fig5_test_set_size(w):
    d = (w["COND-OPT"] - w["MEAN"]).xs("0.5bpp", level="payload").values
    rng = np.random.default_rng(0)
    fig, ax = plt.subplots(figsize=(4.6, 2.8))
    for k, color, ls in ((6, ORANGE, "-"), (24, GREEN, "-."), (100, BLUE, "-")):
        means = np.array([rng.choice(d, k, replace=False).mean() for _ in range(10000)])
        ax.hist(means, bins=60, density=True, histtype="step", lw=1.4, ls=ls, color=color, label=f"{k} test images")
    ax.axvline(d.mean(), color=INK, ls="--", lw=0.9, label=f"mean over all {len(d)} images ({d.mean():+.2f} dB)")
    ax.set_xlabel("reported mean gain (dB)")
    ax.set_ylabel("density")
    ax.legend()
    save(fig, "fig5_test_set_size")


def fig6_provenance():
    pv = read("e5_provenance.csv")
    cols = ["BT.601", "BT.709", "mean RGB"]
    t = pv.pivot_table(index="image", columns="conversion", values="psnr_10k")[cols].dropna()
    fig, ax = plt.subplots(figsize=(7.0, 2.8))
    x = np.arange(len(t))
    ax.vlines(x, t.min(axis=1), t.max(axis=1), color="#9a9a9a", lw=1.2, zorder=1)
    for col, label, marker, color, size in zip(cols, ("BT.601 luma", "BT.709 luma", "(R + G + B)/3"), "os^",
                                               (BLUE, ORANGE, GREEN), (30, 20, 24)):
        ax.scatter(x, t[col], marker=marker, s=size, color=color, edgecolor="white", lw=0.5, label=label, zorder=2)
    ax.set_xticks(x, [i.replace("kodim", "") for i in t.index])
    ax.set_xlabel("Kodak image")
    ax.set_ylabel("PSNR at 10,000 bits (dB)")
    ax.legend(ncol=3, loc="lower center", bbox_to_anchor=(0.5, 1.0), handletextpad=0.2, columnspacing=1.4)
    save(fig, "fig6_provenance")


if __name__ == "__main__":
    fig1_neighbourhood()
    fig2_audit()
    fig3_stop_rule()
    fig5_test_set_size(fig4_two_layer())
    fig6_provenance()
    print("figures written to", common.FIGURES)
