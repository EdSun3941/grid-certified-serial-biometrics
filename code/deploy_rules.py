"""Held-out calibration of the proposed design under three deployment rules (new splits of D1-D3 and D4; results/E3fresh,
calib = xfit).  The rule of the paper fixes the order on fold A before fold B is used and tries no other order; this
script shows, from the same runs, how the deployment and compliance figures depend on that rule.

  strict    (rule of the paper)  the order is a uniform random choice among the tied best fold-A orders; it is deployed
            if fold B can calibrate it; otherwise no design is deployed.
  tie       among the tied best fold-A orders, one that fold B can calibrate is used (uniform choice among those);
            if none can be calibrated, no design is deployed.  Fold B is used only to break exact ties.
  fallback  the orders are ranked by their fold-A FRR, and the best one that fold B can calibrate is deployed
            (uniform choice among tied ones).  Fold B then takes part in the choice of the order.

For every rule: expected number of deployed designs, expected number of them with test FAR <= alpha, compliance among
the deployed designs and among all splits, and the deployment-weighted means of test FAR/alpha and test FRR.
Output: results/tables/T_deploy_rules.csv"""
import glob
import numpy as np, pandas as pd

R = "../results"; PROP = "LR-P1-N2"
def main():
    fs = sorted(glob.glob(f"{R}/E3fresh/fresh_*.csv")); d = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
    x = d[(d.calib == "xfit") & (d.method == PROP)]
    rows = []
    for (ds, seed, al), g in x.groupby(["dataset", "seed", "alpha"]):
        f = g[g.frr_foldA.notna()]                                   # designs that exist on fold A
        out = {}
        if len(f):
            t = f[np.isclose(f.frr_foldA, f.frr_foldA.min(), rtol=0, atol=1e-12)]; dep = t[t.feasible == True]
            out["strict"] = (len(dep) / len(t), dep)
            out["tie"] = (1.0 if len(dep) else 0.0, dep)
            c = f[f.feasible == True]
            fb = c[np.isclose(c.frr_foldA, c.frr_foldA.min(), rtol=0, atol=1e-12)] if len(c) else c
            out["fallback"] = (1.0 if len(fb) else 0.0, fb)
        for rule in ["strict", "tie", "fallback"]:
            pi, s = out.get(rule, (0.0, f))
            rows.append(dict(dataset=ds, seed=seed, alpha=al, rule=rule, pi=pi,
                             frr=s.frr_test.mean() if pi > 0 else np.nan, far_ratio=(s.far_test / al).mean() if pi > 0 else np.nan,
                             met=(s.far_test <= al).mean() if pi > 0 else 0.0))
    o = pd.DataFrame(rows)
    def agg(g):
        w = g.pi; sw = w.sum()
        return pd.Series(dict(n_splits=len(g), n_deployed=sw, n_met=(w * g.met).sum(),
                              cond_compliance=(w * g.met).sum() / sw if sw else np.nan, per_split_compliance=(w * g.met).sum() / len(g),
                              far_over_alpha=(w * g.far_ratio.fillna(0)).sum() / sw if sw else np.nan,
                              frr_test=(w * g.frr.fillna(0)).sum() / sw if sw else np.nan))
    T = o.groupby(["dataset", "alpha", "rule"]).apply(agg, include_groups=False).reset_index()
    order = {k: i for i, k in enumerate(["fing_x_face", "fing_x_fing", "face_x_face", "lfw_x_fing"])}; ro = {"strict": 0, "tie": 1, "fallback": 2}
    T = T.assign(_d=T.dataset.map(order), _r=T.rule.map(ro)).sort_values(["_d", "alpha", "_r"], ascending=[True, False, True]).drop(columns=["_d", "_r"])
    T["source"] = f"results/E3fresh/fresh_*.csv ({len(fs)} files), calib = xfit, {PROP}; deploy_rules.py"
    T.to_csv(f"{R}/tables/T_deploy_rules.csv", index=False)
    pd.set_option("display.width", 220); print(T.drop(columns="source").round(4).to_string(index=False))
    tot = o.groupby("rule").apply(lambda g: pd.Series(dict(deployed=g.pi.sum(), met=(g.pi * g.met).sum(), n=len(g))), include_groups=False)
    tot["per_split"] = tot.met / tot.n; print(tot.round(4))

if __name__ == "__main__":
    main()
