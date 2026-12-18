# PEE predictor selection: reproducibility code

Code and per-image results for

I. A. Tudoroiu, A. C. Gheorghe, T.-D. Ivanovici, E. M. Diaconu, *Evaluation Choices Behind Reported Gains: A
Reproducibility Study of Predictor Selection in Prediction-Error Expansion Reversible Data Hiding*, Journal of
Imaging (MDPI), 2026 (under review).

## Install

Python 3.11, then `pip install -r requirements.txt`. The first call of each engine is slower (numba compiles it).

## Data

```
python data/download_kodak.py
python data/download_sipi.py      # gray and color versions
python data/checksums.py verify
```

BOSSbase 1.01 has to be downloaded by hand and unpacked into `data/boss/`. Details in `data/README.md`.

## Running

`python run_all.py` runs everything (several hours, mostly E2 on BOSSbase). `python run_all.py --quick` uses 40
images per set and writes to `results_check/`; it is enough to check the per-image values in `results/`.
Each script in `experiments/` can also be run alone; its docstring gives the paper section, arguments and output.
Added in the revision: `sachnev_closer.py` (two-layer engine with the sorting and thresholds of Sachnev et al.)
and `runtime_and_seeds.py` (`time`: running time; `seeds`: five payload seeds), `e9_color.py` (color images,
Section 5.10) and `e0_oa_representativeness.py` (audited papers against the screened records without an open-access
full text; only `summary` can be run from the repository, `extract` needs the bibliographic records).
Tests: `python -m pytest tests`.

Seeds: payloads 42 (E1) and 7 (E2, E3), random BOSSbase sample 2026, bootstrap 2026, E4 resampling 0.

## Layout

```
rdh/           engines: raster, twolayer (Sachnev et al.), color (two-layer on RGB, with an optional
               inter-channel term), ma2015, pvo, hiary,
               real_raster, real_twolayer, real_ma (full bitstream, decoded from the marked image alone)
experiments/   one script per experiment (E0-E9) and the figures
results/       per-image results used in the paper (CSV)
data/          download scripts, checksums, list of the random BOSSbase sample
```

The engines without the `real_` prefix count the header and location map as a modeled cost and give them to the
decoder as input. In ma2015 the Jiang et al. predictor, as printed by Ma et al., reduces to MED
(`tests/test_jiang_equals_med.py`). The full texts of the audited papers are not included (copyright); their labels
are in `results/e0_audit*.csv`, with the search sources, queries and selection flow.

## License

MIT. Please cite the paper if you use the code or results (see `CITATION.cff`).
