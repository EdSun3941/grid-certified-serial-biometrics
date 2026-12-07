"""IJIS v25 (pre-submission review, major comment 3): does dependence between matchers explain where the GP design
loses to the direct empirical search, and can a deployment detect on its training data that the FRR prediction of
Proposition 2 is unreliable?

For the selected designs (subject-bootstrap calibration; tie-averaged over the tied best orders) of the proposed GP
design (LR-P1-N2), the direct empirical search (S4-Direct) and the Marcialis rule (S1-Marcialis), at their stored
thresholds, the script computes on the TRAINING half
  frr_train  joint empirical FRR of the chain (the quantity the direct search minimizes),
  frr_prod   FRR of the same thresholds under the product of the per-matcher training distributions, i.e. the stage
             rates composed as if the stage scores were conditionally independent (the model behind the GP objective),
  ratio      frr_train / frr_prod  (dependence factor; 1 under conditional independence),
and the test FRR.  Original splits: designs E3b, selection T_rev_selected; new splits and D4: designs E3fresh
(calib = boot), selection T_fresh_selected (calib = boot).  Subsets whose score file is absent are skipped.
Output: results/tables/T_misspec_rows.csv (one row per subset, set of splits, split, alpha, method) and
        results/tables/T_misspec.csv (summary per subset, set, alpha, method) and T_misspec_pairs.csv (proposed minus
        direct search, paired over splits)."""
import json, os, numpy as np, pandas as pd
from experiment_core import make_blocks
from serial_design import simulate, empirical_stage_rates, composition
from data import MATCHERS, data_file

METHODS = ["LR-P1-N2", "S4-Direct", "S1-Marcialis"]
OUT = "../results/tables"


def _thr(s):
    t = json.loads(s)
    return [tuple(x) if isinstance(x, list) else x for x in t]


def rates(tr, te, order, thr):
    G = tr["_G"]; sc = [tr[m][0] for m in order]
    far_tr, frr_tr, _, _ = simulate(sc, G, thr)
    _, frr_te, _, _ = simulate([te[m][0] for m in order], te["_G"], thr)
    gen = [np.sort(s[G]) for s in sc]; imp = [np.sort(s[~G]) for s in sc]
    emp = empirical_stage_rates(thr, gen, imp)
    return dict(far_train=far_tr, frr_train=frr_tr, frr_prod=composition(emp, "r_acc", "r_rej", exact=True),
                far_prod=composition(emp, "a_acc", "a_rej", exact=True), frr_test=frr_te)


def run(ds):
    try:
        D = dict(np.load(data_file(ds)))
    except FileNotFoundError:
        print("skip", ds, "(score file not available)"); return []
    M = MATCHERS[ds]; rows = []
    sets = [] if ds == "lfw_x_fing" else [("original", range(10))]
    sets += [("new", range(10, 30))] if ds != "lfw_x_fing" else [("D4", range(10))]
    rs = pd.read_csv(f"{OUT}/T_rev_selected.csv"); fs = pd.read_csv(f"{OUT}/T_fresh_selected.csv"); fs = fs[fs.calib == "boot"]
    for setname, seeds in sets:
        for seed in seeds:
            if setname == "original":
                des = pd.read_csv(f"../results/E3b/main_{ds}_s{seed}.csv"); sel = rs[(rs.dataset == ds) & (rs.seed == seed)]
            else:
                des = pd.read_csv(f"../results/E3fresh/fresh_{ds}_s{seed}.csv"); des = des[des.calib == "boot"]
                sel = fs[(fs.dataset == ds) & (fs.seed == seed)]
            tr, te = make_blocks(D, M, seed)
            for _, s in sel[sel.method.isin(METHODS)].iterrows():
                if not isinstance(s.orders, str): continue
                acc = []
                for order in s.orders.split("|"):
                    r = des[(des.method == s.method) & (des.order == order) & np.isclose(des.alpha, s.alpha) & (des.feasible == True)]
                    if len(r) != 1: raise RuntimeError((ds, seed, s.method, order, s.alpha, len(r)))
                    r = r.iloc[0]; x = rates(tr, te, order.split(">"), _thr(r.thr))
                    if not (np.isclose(x["frr_test"], r.frr_test, atol=1e-12) and np.isclose(x["frr_train"], r.frr_train, atol=1e-12)):
                        raise RuntimeError(("stored rates not reproduced", ds, seed, s.method, order, x, r.frr_train, r.frr_test))
                    x["frr_pred_cal"] = float(r.frr_pred_cal) if "frr_pred_cal" in r and pd.notna(r.get("frr_pred_cal")) else np.nan
                    x["n_stages"] = len(order.split(">")); acc.append(x)
                row = {k: float(np.mean([a[k] for a in acc])) for k in acc[0]}
                row.update(dataset=ds, set=setname, seed=seed, alpha=float(s.alpha), method=s.method, n_tied=len(acc))
                # tie-averaged share of tied orders whose training FRR exceeds the calibrated prediction (original splits)
                row["train_above_pred"] = float(np.mean([a["frr_train"] > a["frr_pred_cal"] for a in acc])) if setname == "original" else np.nan
                rows.append(row)
            print(ds, setname, seed, flush=True)
    del D
    return rows


def summarize(R):
    R["ratio"] = R.frr_train / R.frr_prod.where(R.frr_prod > 0)
    g = R.groupby(["dataset", "set", "alpha", "method"])
    S = g.agg(n=("seed", "size"), frr_train=("frr_train", "mean"), frr_prod=("frr_prod", "mean"), frr_test=("frr_test", "mean"),
              ratio_median=("ratio", "median"), ratio_min=("ratio", "min"), ratio_max=("ratio", "max"),
              train_above_pred=("train_above_pred", "mean")).reset_index()
    S["source"] = "misspec_check.py: stored thresholds of the selected designs (E3b / E3fresh boot) evaluated on the training and test halves"
    S.to_csv(f"{OUT}/T_misspec.csv", index=False)
    P = []
    for (ds, st, a), g in R[R.method.isin(["LR-P1-N2", "S4-Direct"])].groupby(["dataset", "set", "alpha"]):
        w = g.pivot(index="seed", columns="method", values=["frr_train", "frr_prod", "frr_test", "far_train"]).dropna()
        if len(w) == 0: continue
        d = {c: w[(c, "LR-P1-N2")] - w[(c, "S4-Direct")] for c in ["frr_train", "frr_prod", "frr_test", "far_train"]}
        P.append(dict(dataset=ds, set=st, alpha=a, n=len(w), d_train=d["frr_train"].mean(), d_prod=d["frr_prod"].mean(),
                      d_test=d["frr_test"].mean(), d_far_train=d["far_train"].mean(),
                      n_prod_gp_lower=int((d["frr_prod"] < 0).sum()), n_prod_gp_not_higher=int((d["frr_prod"] <= 0).sum()),
                      n_train_gp_higher=int((d["frr_train"] > 0).sum()), n_test_gp_higher=int((d["frr_test"] > 0).sum())))
    P = pd.DataFrame(P); P["source"] = "misspec_check.py (proposed minus direct search, paired over splits)"
    P.to_csv(f"{OUT}/T_misspec_pairs.csv", index=False)
    return S, P


def prediction_check():
    """Deployment check of the FRR prediction on the original splits (no score files needed): for every tied selected order
    of the proposed design, flag = joint training FRR above the calibrated prediction (training data only), fail = test FRR
    above the prediction.  Tie-averaged counts per subset and alpha.  Output: results/tables/T_misspec_check.csv"""
    S = pd.read_csv(f"{OUT}/T_rev_selected.csv"); S = S[S.method == "LR-P1-N2"]; rows = []
    for _, s in S.iterrows():
        e = pd.read_csv(f"../results/E3b/main_{s.dataset}_s{s.seed}.csv"); e = e[(e.method == "LR-P1-N2") & np.isclose(e.alpha, s.alpha)]
        O = s.orders.split("|")
        for o in O:
            r = e[e.order == o].iloc[0]
            rows.append(dict(dataset=s.dataset, alpha=s.alpha, seed=s.seed, w=1.0 / len(O),
                             flag=bool(r.frr_train > r.frr_pred_cal), fail=bool(r.frr_test > r.frr_pred_cal)))
    d = pd.DataFrame(rows); d["both"] = d.flag & d.fail; d["flag_only"] = d.flag & ~d.fail
    T = d.groupby(["dataset", "alpha"]).apply(lambda g: pd.Series(dict(n_splits=g.seed.nunique(), flagged=(g.w * g.flag).sum(),
        failed=(g.w * g.fail).sum(), flagged_and_failed=(g.w * g.both).sum(), flagged_not_failed=(g.w * g.flag_only).sum())),
        include_groups=False).reset_index()
    T["source"] = "misspec_check.py: E3b LR-P1-N2 rows of the selected orders (T_rev_selected), tie-averaged"
    T.to_csv(f"{OUT}/T_misspec_check.csv", index=False)
    return T


if __name__ == "__main__":
    import sys
    if sys.argv[1:] == ["--check-only"]:
        print(prediction_check().drop(columns=["source"]).to_string()); sys.exit(0)
    dss = sys.argv[1:] or ["fing_x_face", "fing_x_fing", "face_x_face", "lfw_x_fing"]
    old = pd.read_csv(f"{OUT}/T_misspec_rows.csv") if os.path.exists(f"{OUT}/T_misspec_rows.csv") else pd.DataFrame()
    new = []
    for ds in dss: new += run(ds)
    new = pd.DataFrame(new)
    if len(old) and len(new): old = old[~old.dataset.isin(new.dataset.unique())]
    R = pd.concat([old, new], ignore_index=True).sort_values(["dataset", "set", "seed", "alpha", "method"])
    R.to_csv(f"{OUT}/T_misspec_rows.csv", index=False)
    S, P = summarize(R); prediction_check()
    pd.set_option("display.width", 250)
    print(S.drop(columns=["source"]).round(4).to_string()); print(P.drop(columns=["source"]).round(4).to_string())
