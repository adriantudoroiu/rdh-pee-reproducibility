"""Run all experiments, then statistics and figures.

Usage:  python run_all.py            full run (several hours)
        python run_all.py --quick    40 images per set, into results_check/
"""
import os
import subprocess
import sys

REPO = os.path.dirname(os.path.abspath(__file__))
STEPS = [
    ("E1 raster, stop rule", "e1_stop_rule.py", ["kodak"]),
    ("E1 raster, stop rule", "e1_stop_rule.py", ["boss"]),
    ("E1 raster, stop rule", "e1_stop_rule.py", ["bossR"]),
    ("E1 raster, stop rule", "e1_stop_rule.py", ["sipi"]),
    ("E2 two-layer", "e2_two_layer.py", ["kodak,sipi"]),
    ("E2 two-layer", "e2_two_layer.py", ["boss"]),
    ("E2 two-layer", "e2_two_layer.py", ["bossR"]),
    ("E3 reproduction of Ma et al.", "e3_ma_reproduction.py", []),
    ("E3 predictor sets", "e3_ma_predictor_sets.py", ["kodak,sipi"]),
    ("E3 predictor sets", "e3_ma_predictor_sets.py", ["boss"]),
    ("E3 predictor sets", "e3_ma_predictor_sets.py", ["bossR"]),
    ("E5 image provenance", "e5_provenance.py", []),
    ("E5b gray conversion, difference between methods", "e5_gray_difference.py", []),
    ("E6 real bitstream", "e6_real_bitstream.py", ["kodak"]),
    ("E6 real bitstream", "e6_real_bitstream.py", ["sipi"]),
    ("E6 real bitstream", "e6_real_bitstream.py", ["boss"]),
    ("E6 real bitstream", "e6_real_bitstream.py", ["bossR"]),
    ("E6b real bitstream, twolayer", "e6b_real_twolayer_ma.py", ["twolayer", "kodak"]),
    ("E6b real bitstream, twolayer", "e6b_real_twolayer_ma.py", ["twolayer", "sipi"]),
    ("E6b real bitstream, twolayer", "e6b_real_twolayer_ma.py", ["twolayer", "boss"]),
    ("E6b real bitstream, twolayer", "e6b_real_twolayer_ma.py", ["twolayer", "bossR"]),
    ("E6b real bitstream, ma", "e6b_real_twolayer_ma.py", ["ma", "kodak"]),
    ("E6b real bitstream, ma", "e6b_real_twolayer_ma.py", ["ma", "sipi"]),
    ("E6b real bitstream, ma", "e6b_real_twolayer_ma.py", ["ma", "boss"]),
    ("E6b real bitstream, ma", "e6b_real_twolayer_ma.py", ["ma", "bossR"]),
    ("Reversibility check, raster", "verify_raster.py", []),
    ("Two-layer closer to Sachnev et al.", "sachnev_closer.py", ["kodak,sipi"]),
    ("Two-layer closer to Sachnev et al.", "sachnev_closer.py", ["boss200"]),
    ("Payload seeds", "runtime_and_seeds.py", ["seeds"]),
    ("E9 color images, two-layer", "e9_color.py", ["twolayer"]),
    ("E9 color images, raster", "e9_color.py", ["raster"]),
]
STATS = [
    ("E0b open-access representativeness", "e0_oa_representativeness.py", ["summary"]),
    ("E9 color images", "e9_color.py", ["summary"]),
    ("E4 test-set size", "e4_test_set_size.py", []),
    ("E3c equal payload rate", "e3_equal_rate_table.py", []),
    ("E6 real vs modelled table", "e6_real_bitstream.py", ["table"]),
    ("Real size of the modelled location maps", "lm_real_sizes.py", []),
    ("E6b real vs modelled table", "e6b_table.py", []),
    ("E7 PVO / IPVO", "e7_pvo.py", ["kodak"]),
    ("E7 PVO / IPVO", "e7_pvo.py", ["sipi"]),
    ("E7 PVO / IPVO", "e7_pvo.py", ["boss"]),
    ("E7 PVO / IPVO", "e7_pvo.py", ["bossR"]),
    ("E7 PVO table", "e7_pvo.py", ["table"]),
    ("E8 Hiary et al. case study", "e8_hiary_case.py", ["sipi"]),
    ("E8 Hiary et al. case study", "e8_hiary_case.py", ["kodak"]),
    ("E8 Hiary table", "e8_hiary_case.py", ["table"]),
    ("Confidence intervals", "confidence_intervals.py", ["boss"]),
    ("Confidence intervals", "confidence_intervals.py", ["bossR"]),
    ("Saturation and threshold choices", "saturation_and_tau.py", ["boss"]),
    ("Running time", "runtime_and_seeds.py", ["time"]),
    ("Figures", "make_figures.py", []),
]

if __name__ == "__main__":
    env = dict(os.environ)
    steps = STEPS + STATS
    if "--quick" in sys.argv:
        env["RDH_LIMIT"] = "40"
        env["RDH_RESULTS"] = os.path.join(REPO, "results_check")
        os.makedirs(env["RDH_RESULTS"], exist_ok=True)
        steps = STEPS  # statistics and figures need the full result files
    for title, script, args in steps:
        print(f"\n=== {title}: {script} {' '.join(args)}", flush=True)
        subprocess.run([sys.executable, os.path.join(REPO, "experiments", script), *args], cwd=REPO, env=env,
                       check=True)
