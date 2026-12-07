"""IJIS v27: rerun check of the D4 attack analyses with the tie tolerance now built into spoof_trait.py and spoof_sens.py
(TIE_TOL for the SPRT of D4 splits 4 and 7).  Runs spoof_sens.run("lfw_x_fing") and Part A of spoof_trait.run("lfw_x_fing")
and compares every value with the stored files (merged PC values).  The logistic regression is refitted in the current
software environment and is reported separately.
Output: results/tables/T_spoof_d4_tol_check.csv"""
import numpy as np, pandas as pd
import spoof_sens, spoof_trait
T = "../results/tables"; out = []
s_new = pd.DataFrame(spoof_sens.run("lfw_x_fing")); s_old = pd.read_csv(f"{T}/spoof_sens_raw_lfw_x_fing.csv", float_precision="round_trip")
a_new, _ = spoof_trait.run("lfw_x_fing"); a_new = pd.DataFrame(a_new); a_old = pd.read_csv(f"{T}/spoof_trait_raw_lfw_x_fing.csv", float_precision="round_trip")
for name, new, old in [("spoof_sens", s_new, s_old), ("spoof_trait", a_new, a_old)]:
    m = new.merge(old, on=["dataset", "seed", "method"], suffixes=("_new", "_stored"))
    cols = [c for c in old.columns if c not in ("dataset", "seed", "alpha", "method", "n_orders", "n_traits") and c + "_new" in m]
    for c in cols:
        d = (m[c + "_new"] - m[c + "_stored"]).abs(); nl = m.method != "P2-LogReg"
        out.append({"script": name, "column": c, "n_rows": len(m), "max_abs_diff_without_logreg": float(d[nl].max()),
                    "max_abs_diff_logreg": float(d[~nl].max()), "max_abs_diff_sprt_4_7": float(d[(m.method == "S3-SPRT") & m.seed.isin([4, 7])].max())})
R = pd.DataFrame(out); R["source"] = "spoof_d4_tol_check.py (D4 rerun with the tie tolerance vs the stored merged files)"
R.to_csv(f"{T}/T_spoof_d4_tol_check.csv", index=False); pd.set_option("display.width", 200); print(R.drop(columns="source").to_string())
