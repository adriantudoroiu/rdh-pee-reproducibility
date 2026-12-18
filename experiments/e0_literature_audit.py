"""E0: keyword audit of evaluation practices in prediction-based RDH papers (Section 3).

Input: a JSON-lines corpus, one record per paper {"id", "title", "abstract", "year", "text"}, where "text" is the
path of the plain text of the open-access PDF. The corpus is not distributed (copyright); the labels are in
results/e0_audit*.csv. The last 15% of each text (roughly the reference list) is ignored.

Usage:  python experiments/e0_literature_audit.py path/to/corpus.jsonl
Output: results/e0_audit.csv
"""
import json
import os
import re
import sys

import pandas as pd

import common

TOPIC = re.compile(r"prediction|predictor|histogram shift|pixel.value.ordering|\bPVO\b|difference expansion|"
                   r"expansion embedding", re.I)
EXCLUDE_TITLE = re.compile(r"encrypt|JPEG|video|audio|3D|mesh|point cloud|database|text|\bsurvey\b|\breview\b|"
                           r"\boverview\b", re.I)
# applied to title + abstract; only wording that names the domain (a passing mention of encryption does not count)
EXCLUDE_ABSTRACT = re.compile(r"encrypted (image|images|domain|cover)|encrypted.domain|image encryption|\bRDH-?EI\b|"
                              r"\bH\.26[45]\b|video (stream|sequence|frame|bitstream)|blockchain|"
                              r"sensor (data|network|node)|wireless sensor|\bWSNs?\b", re.I)
CHECKS = {
    "large_set": re.compile(r"BOSS ?base|BOWS.?2|\bUCID\b|\bBOSS\b", re.I),
    "kodak": re.compile(r"\bKodak\b", re.I),
    "lena": re.compile(r"\bLena\b|\bLenna\b", re.I),
    "classical": re.compile(r"\bBaboon\b|\bMandrill\b|\bAirplane\b|\bF-?16\b|\bPeppers\b", re.I),
    "stat_test": re.compile(r"Wilcoxon|t-test|confidence interval|statistically significant|significance level|"
                            r"p-value", re.I),
    "aux_info": re.compile(r"location map|auxiliary information|side information|overflow|underflow", re.I),
    "code": re.compile(r"github\.com/|gitlab\.com/|zenodo\.org/|code (is|are|will be) (made )?(publicly |freely )?"
                       r"available", re.I),
    "payload_10k": re.compile(r"10[, ]?000 bits|10,000-bit|20[, ]?000 bits", re.I),
}
# "six standard test images", "9074 512 x 512 grayscale images"; numbers preceded by "x" are image sizes
N_IMAGES = re.compile(r"(?<![×x]\s)(?<![×x\d,])\b(four|five|six|seven|eight|nine|ten|eleven|twelve|\d{1,2},\d{3}|"
                      r"\d{1,5})\s+(?:\d{3,4}\s*[×x]?\s*\d{3,4}\s+)?"
                      r"(standard\s+|test\s+|gray.?scale\s+|natural\s+|classical\s+|cover\s+)*(test\s+)?images\b", re.I)
WORDS = {"four": 4, "five": 5, "six": 6, "seven": 7, "eight": 8, "nine": 9, "ten": 10, "eleven": 11, "twelve": 12}


def declared_images(body):
    counts = []
    for m in N_IMAGES.finditer(body):
        v = m.group(1).lower().replace(",", "")
        n = WORDS.get(v, int(v) if v.isdigit() else None)
        if n and 2 <= n <= 20000:
            counts.append(n)
    return max(counts) if counts else None


def selected(rec):
    ta = rec["title"] + " " + (rec.get("abstract") or "")
    return (re.search(r"revers|lossless", ta, re.I) and TOPIC.search(ta)
            and not EXCLUDE_TITLE.search(rec["title"]) and not EXCLUDE_ABSTRACT.search(ta))


if __name__ == "__main__":
    corpus = sys.argv[1]
    rows = []
    with open(corpus, encoding="utf-8") as f:
        records = [json.loads(line) for line in f if line.strip()]
    for rec in records:
        if not rec.get("text") or not os.path.exists(rec["text"]) or not selected(rec):
            continue
        with open(rec["text"], encoding="utf-8", errors="ignore") as f:
            text = f.read()
        if len(text) < 8000 or text.count(" the ") < 30:  # scanned or unreadable PDF
            continue
        body = text[: int(len(text) * 0.85)]
        row = {"id": rec["id"], "year": rec.get("year"), "title": rec["title"]}
        row.update({k: bool(rx.search(body)) for k, rx in CHECKS.items()})
        row["n_images"] = declared_images(body)
        row["large_any"] = row["large_set"] or (row["n_images"] or 0) >= 100
        rows.append(row)

    df = pd.DataFrame(rows)
    df = df[df.year.between(2005, 2026)]
    df.to_csv(common.result_path("e0_audit.csv"), index=False)
    print(f"Papers: {len(df)}")
    for k in ("lena", "large_set", "large_any", "kodak", "stat_test", "code", "aux_info", "payload_10k"):
        print(f"  {k:<12} {df[k].mean() * 100:5.1f}%")
    only_classical = df.classical & ~df.large_set & ~df.kodak
    print(f"  classical images only {only_classical.mean() * 100:5.1f}%")
    ni = df.n_images.dropna()
    print(f"  declared number of images (n = {len(ni)}): median {ni.median():.0f}, at most ten: "
          f"{(ni <= 10).mean() * 100:.0f}%")
