"""IJIS v26: check of the corrected aggregation in spoof_sens.py.  Runs spoof_sens.run() for D1 (fing_x_face) with the
v26 code and compares every worst / mean column with results/tables/spoof_sens_raw_fing_x_face.csv as rewritten by
spoof_tieorder.py.  The logistic regression is refitted in the current software environment and is reported
separately.  Output: results/tables/T_spoof_sens_fix_check.csv (largest absolute difference per column, without and
with the logistic regression)."""
import numpy as np, pandas as pd
import spoof_sens
rows = pd.DataFrame(spoof_sens.run("fing_x_face"))
st = pd.read_csv("../results/tables/spoof_sens_raw_fing_x_face.csv")
m = rows.merge(st, on=["dataset", "seed", "method"], suffixes=("_new", "_stored"))
cols = [c for c in st.columns if c.endswith("_worst") or c.endswith("_mean")]
out = []
for c in cols:
    d = (m[c + "_new"] - m[c + "_stored"]).abs(); nl = m.method != "P2-LogReg"
    out.append({"column": c, "max_abs_diff_without_logreg": float(d[nl].max()), "max_abs_diff_logreg": float(d[~nl].max()), "n_rows": len(m)})
T = pd.DataFrame(out); T["source"] = "spoof_sens_fix_check.py (spoof_sens.run('fing_x_face') with the v26 aggregation vs spoof_sens_raw_fing_x_face.csv)"
T.to_csv("../results/tables/T_spoof_sens_fix_check.csv", index=False); print(T.drop(columns="source").to_string())
