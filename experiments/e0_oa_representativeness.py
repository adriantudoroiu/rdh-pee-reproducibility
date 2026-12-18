"""E0b: are the open-access records of the audit representative of the screened records? (Section 3)

The audit (E0) reads full texts, so it covers only the screened records with an open-access full text. This script
compares them with the screened records without one, on what is known for every record: year, type and venue,
citations, and markers found in the title and abstract (test images, statistical tests, code, number of images,
topic). Abstracts are only a proxy for the full text.

Groups of the 1,407 screened records (records added up to the audit date, same screening rules as E0):
    FT    open-access full text retrieved and assessed (179; 153 of them are the audited papers)
    NOFT  no open-access full text (1,228)
    SUB   NOFT records that are not flagged as open access by the bibliographic source (subscription, 981)

The audited papers are also reweighted to the distribution of the screened records over period and type
(journal or not), to see how the audit's figures would change if the open-access papers had the same mix.

Usage:  python experiments/e0_oa_representativeness.py extract LIBRARY.jsonl [TEXT_DIR]
            per-record labels from the bibliographic records (not distributed); TEXT_DIR holds the plain texts
            (default: the folder "text" next to LIBRARY.jsonl)
        python experiments/e0_oa_representativeness.py summary
            statistics from the per-record labels
Output: results/e0_oa_records.csv (extract), results/e0_oa_representativeness.csv (summary)
"""
import datetime
import json
import math
import os
import re
import sys

import numpy as np
import pandas as pd
from scipy import stats

import common
from e0_literature_audit import CHECKS, declared_images, selected

AUDIT_DATE = "2026-10-06T23:59"  # last record added before the audit was run
PERIODS = [(2005, 2014), (2015, 2019), (2020, 2026)]
# the keyword rules of the audit (E0), applied to title and abstract
MARKERS = {k: CHECKS[k] for k in ("lena", "kodak", "large_set", "classical", "stat_test", "code")}
MARKERS["sipi"] = re.compile(r"USC.?SIPI|\bSIPI\b", re.I)
TOPICS = {
    "pee": re.compile(r"prediction.error expansion|\bPEE\b|prediction.error", re.I),
    "pvo": re.compile(r"pixel.value.ordering|\bPVO\b", re.I),
    "hs": re.compile(r"histogram shift", re.I),
    "de": re.compile(r"difference expansion", re.I),
    "pairwise_mhm": re.compile(r"pairwise|2D.?(PEH|histogram)|two.dimensional histogram|multiple histogram", re.I),
    "learning": re.compile(r"\bCNN\b|neural network|deep learning|convolutional|transformer", re.I),
    "medical": re.compile(r"medical", re.I),
}
TYPES = {"article": "journal", "conference-paper": "conference"}


def norm_venue(v):
    v = re.sub(r"\s+", " ", (v or "").strip().lower())
    v = re.sub(r"^proceedings (of (the )?)?|\(.*?\)|[.,:]+$", "", v).strip()
    v = v.strip(" -")
    return v or None


def extract(library, text_dir):
    with open(library, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    audited = set(pd.read_csv(common.result_path("e0_audit.csv")).id)
    rows = []
    for rec in records:
        if rec["added"] > AUDIT_DATE or not rec.get("year") or not 2005 <= rec["year"] <= 2026:
            continue
        rec = dict(rec, title=rec.get("title") or "")
        if not selected(rec):
            continue
        text = os.path.join(text_dir, rec["text"].replace("\\", "/").split("/")[-1]) if rec.get("text") else None
        has_text = bool(text and os.path.exists(text) and datetime.datetime.fromtimestamp(
            os.path.getmtime(text)).strftime("%Y-%m-%dT%H:%M") <= AUDIT_DATE)
        abstract = rec.get("abstract") or ""
        ta = rec["title"] + " " + abstract
        row = dict(id=rec["id"], year=rec["year"], type=TYPES.get(rec.get("type"), "other"),
                   venue=norm_venue(rec.get("venue")), cited_by=rec.get("cited_by"), is_oa=bool(rec.get("is_oa")),
                   full_text=has_text, audited=rec["id"] in audited, has_abstract=len(abstract) >= 200)
        row.update({f"abs_{k}": bool(rx.search(ta)) for k, rx in MARKERS.items()})
        row["abs_n_images"] = declared_images(ta)
        row.update({f"topic_{k}": bool(rx.search(ta)) for k, rx in TOPICS.items()})
        rows.append(row)
    df = pd.DataFrame(rows)
    df.to_csv(common.result_path("e0_oa_records.csv"), index=False)
    print(f"screened records: {len(df)}; with open-access full text: {df.full_text.sum()}; "
          f"audited: {df.audited.sum()}; without full text: {(~df.full_text).sum()} "
          f"(not flagged open access: {(~df.full_text & ~df.is_oa).sum()})")


def wilson(k, n, z=1.96):
    if n == 0:
        return np.nan, np.nan
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def compare_share(name, a, b):
    """a, b: boolean Series. Share in each group, Wilson 95% CI, Fisher exact test."""
    ka, na, kb, nb = int(a.sum()), len(a), int(b.sum()), len(b)
    _, p = stats.fisher_exact([[ka, na - ka], [kb, nb - kb]])
    la, ua = wilson(ka, na)
    lb, ub = wilson(kb, nb)
    return dict(indicator=name, stat="share", a=ka / na if na else np.nan, a_lo=la, a_hi=ua, n_a=na,
                b=kb / nb if nb else np.nan, b_lo=lb, b_hi=ub, n_b=nb, test="Fisher exact", p=p)


def compare_median(name, a, b):
    a, b = a.dropna(), b.dropna()
    p = stats.mannwhitneyu(a, b).pvalue if len(a) and len(b) else np.nan
    return dict(indicator=name, stat="median [IQR]", a=a.median(), a_lo=a.quantile(0.25), a_hi=a.quantile(0.75),
                n_a=len(a), b=b.median(), b_lo=b.quantile(0.25), b_hi=b.quantile(0.75), n_b=len(b),
                test="Mann-Whitney U", p=p)


def comparisons(A, B, label, top_venues):
    rows = []
    rows.append(compare_median("year", A.year, B.year))
    for lo, hi in PERIODS:
        rows.append(compare_share(f"year {lo}-{hi}", A.year.between(lo, hi), B.year.between(lo, hi)))
    for t in ("journal", "conference", "other"):
        rows.append(compare_share(f"type {t}", A.type == t, B.type == t))
    rows.append(compare_share("venue in the 10 most frequent venues", A.venue.isin(top_venues),
                              B.venue.isin(top_venues)))
    age = lambda d: d.cited_by / (2026 - d.year + 1)
    rows.append(compare_median("citations", A.cited_by, B.cited_by))
    rows.append(compare_median("citations per year since publication", age(A), age(B)))
    Aa, Ba = A[A.has_abstract], B[B.has_abstract]
    for k in MARKERS:
        rows.append(compare_share(f"abstract mentions {k}", Aa[f"abs_{k}"], Ba[f"abs_{k}"]))
    rows.append(compare_share("abstract states a number of images", Aa.abs_n_images.notna(),
                              Ba.abs_n_images.notna()))
    rows.append(compare_median("number of images stated in the abstract", Aa.abs_n_images, Ba.abs_n_images))
    for k in TOPICS:
        rows.append(compare_share(f"topic {k}", A[f"topic_{k}"], B[f"topic_{k}"]))
    out = pd.DataFrame(rows)
    out.insert(0, "comparison", label)
    return out


def cell(d):
    period = pd.cut(d.year, [2004, 2014, 2019, 2026], labels=["2005-2014", "2015-2019", "2020-2026"])
    return period.astype(str) + "/" + np.where(d.type == "journal", "journal", "other")


def weighted(lab, target, rng=None):
    """Audit figures of the papers in lab, reweighted to the period x type distribution of target."""
    if rng is not None:
        lab = lab.iloc[rng.integers(0, len(lab), len(lab))]
    share = cell(target).value_counts(normalize=True)
    c = cell(lab)
    w = c.map(share / c.value_counts(normalize=True)).fillna(0.0).to_numpy()
    out = {k: float(np.average(lab[k].astype(float), weights=w)) for k in ("lena", "large_any", "stat_test", "code")}
    ni = lab.n_images.to_numpy(float)
    ok = ~np.isnan(ni)
    order = np.argsort(ni[ok])
    cw = np.cumsum(w[ok][order])
    out["n_images_median"] = float(ni[ok][order][np.searchsorted(cw, cw[-1] / 2)])
    return out


def reweighting(df):
    lab = pd.read_csv(common.result_path("e0_audit.csv")).merge(df[["id", "type"]], on="id")
    rows = []
    rng = np.random.default_rng(2026)
    for label, target in (("audited (as audited)", lab), ("reweighted to all screened records", df),
                          ("reweighted to records without full text", df[~df.full_text]),
                          ("reweighted to subscription records", df[~df.full_text & ~df.is_oa])):
        est = weighted(lab, target)
        boot = pd.DataFrame([weighted(lab, target, rng) for _ in range(2000)])
        for k, v in est.items():
            rows.append(dict(comparison="audit figures " + label, indicator=k, stat="weighted", a=v,
                             a_lo=boot[k].quantile(0.025), a_hi=boot[k].quantile(0.975), n_a=len(lab),
                             test="bootstrap 2000, seed 2026"))
    return pd.DataFrame(rows)


def summary():
    df = pd.read_csv(common.result_path("e0_oa_records.csv"))
    ft, noft = df[df.full_text], df[~df.full_text]
    sub = noft[~noft.is_oa]
    aud = df[df.audited]
    top = df.venue.value_counts().head(10).index
    rw = reweighting(df)
    res = pd.concat([comparisons(ft, noft, "FT vs NOFT", top), comparisons(aud, sub, "audited vs SUB", top), rw])
    res.to_csv(common.result_path("e0_oa_representativeness.csv"), index=False)

    print(f"FT {len(ft)} (abstracts {ft.has_abstract.sum()}), NOFT {len(noft)} (abstracts {noft.has_abstract.sum()}), "
          f"audited {len(aud)} (abstracts {aud.has_abstract.sum()}), SUB {len(sub)} (abstracts {sub.has_abstract.sum()})")
    tops = lambda d: list(d.venue.value_counts().head(10).index)
    print(f"top-10 venues shared by FT and NOFT: {len(set(tops(ft)) & set(tops(noft)))}; "
          f"by audited and SUB: {len(set(tops(aud)) & set(tops(sub)))}")
    print("  FT:  " + "; ".join(tops(ft)))
    print("  SUB: " + "; ".join(tops(sub)))
    for label, g in res[res.stat != "weighted"].groupby("comparison", sort=False):
        print(f"\n{label}")
        for r in g.itertuples():
            if r.stat == "share":
                print(f"  {r.indicator:<44} {r.a * 100:5.1f}% [{r.a_lo * 100:4.1f}, {r.a_hi * 100:4.1f}]  vs "
                      f"{r.b * 100:5.1f}% [{r.b_lo * 100:4.1f}, {r.b_hi * 100:4.1f}]   p = {r.p:.3g}")
            else:
                print(f"  {r.indicator:<44} {r.a:7.2f} [{r.a_lo:.2f}, {r.a_hi:.2f}]  vs "
                      f"{r.b:7.2f} [{r.b_lo:.2f}, {r.b_hi:.2f}]   p = {r.p:.3g}  (n {int(r.n_a)}, {int(r.n_b)})")
    print("\nAudit figures, audited papers reweighted by period x type (95% bootstrap interval):")
    for label, g in rw.groupby("comparison", sort=False):
        print("  " + label.replace("audit figures ", "") + ": " + "; ".join(
            f"{r.indicator} {r.a:.3f} [{r.a_lo:.3f}, {r.a_hi:.3f}]" for r in g.itertuples()))
    # how well the abstract reflects the full text, on the audited papers (labels of E0)
    lab = pd.read_csv(common.result_path("e0_audit.csv")).set_index("id")
    j = aud.set_index("id").join(lab[["lena", "stat_test", "code"]], how="inner")
    print("\nAudited papers, abstract vs full text:")
    for k in ("lena", "stat_test", "code"):
        print(f"  {k:<10} abstract {j[f'abs_{k}'].mean() * 100:5.1f}%   full text {j[k].mean() * 100:5.1f}%")


if __name__ == "__main__":
    if len(sys.argv) > 1 and sys.argv[1] == "extract":
        lib = sys.argv[2]
        extract(lib, sys.argv[3] if len(sys.argv) > 3 else os.path.join(os.path.dirname(os.path.abspath(lib)), "text"))
    else:
        summary()
