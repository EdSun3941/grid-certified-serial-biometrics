"""IJIS v26 (deep-audit review, Major Comment 1): how much of the GP objective comes from the reject thresholds, how far
the P1 envelope lies above the training staircase there, and whether an envelope fitted with relative errors (tighter
at small FRR, i.e. at large FAR) moves the reject thresholds.

For the original splits (seeds 0-9) of D1-D3 the uncalibrated GP is re-solved for every multi-stage order with the
stored envelopes of results/E1 (LR-P1-N2, the proposed one, and LR-P1-N2-rel), exactly as in reject_far_check.py.
For every design: the stage FAR a_rej at each reject threshold, the envelope value g(a_rej) and the training staircase
R(a_rej) = min{FRR(t): FAR(t) <= a_rej} of that matcher, the share of the GP objective
    sum_s prod_{j<s} r_acc_j * r_rej_s  (s < S)   over   the whole objective,
and the part of the objective due to the envelope excess at the reject thresholds,
    sum_s prod_{j<s} r_acc_j * (g(a_rej_s) - R(a_rej_s)).
Corner level: the median ratio g / y over the corners with FAR >= 0.1 and with FAR <= 0.01 of every envelope.
Output: results/tables/T_tail_rows.csv (one row per design), T_tail_stages.csv (one row per reject threshold),
        T_tail.csv (per subset, alpha and family; reject-threshold location per design and per threshold),
        T_tail_corners.csv (per subset and family)."""
import json, numpy as np, pandas as pd
from experiment_core import all_orders, make_blocks
from serial_design import Envelope, gp_design
from data import MATCHERS, data_file, roc, staircase_points

FAMS = ["LR-P1-N2", "LR-P1-N2-rel"]
SETS = [("fing_x_face", [1e-2, 1e-3]), ("fing_x_fing", [1e-2, 1e-3, 1e-4]), ("face_x_face", [1e-2, 1e-3, 1e-4])]


def stair(gen, imp):
    """R(a) = min{FRR(t): FAR(t) <= a} as a function (right-continuous step function)."""
    _, far, frr = roc(gen, imp)
    o = np.argsort(far, kind="stable"); x, y = far[o], np.minimum.accumulate(frr[o])
    return lambda a: y[np.searchsorted(x, a, side="right") - 1]


rows, corn, srows = [], [], []
for ds, alphas in SETS:
    M = MATCHERS[ds]; D = dict(np.load(data_file(ds)))
    for seed in range(10):
        tr, _ = make_blocks(D, M, seed); G = tr["_G"]
        R = {m: stair(tr[m][0][G], tr[m][0][~G]) for m in M}
        e1 = pd.read_csv(f"../results/E1/main_{ds}_s{seed}.csv")
        for fam in FAMS:
            envs = {}
            for m in M:
                r = e1[(e1.matcher == m) & (e1.method == fam)].iloc[0]
                envs[m] = Envelope("posy", [tuple(t) for t in json.loads(r.terms)], r.xmin, r.xmax)
                _, far, frr = roc(tr[m][0][G], tr[m][0][~G]); xd, yd = staircase_points(far, frr, "corner")
                k = (xd >= envs[m].xmin) & (xd <= envs[m].xmax) & (yd > 0); q = envs[m](xd[k]) / yd[k]
                corn.append({"dataset": ds, "seed": seed, "family": fam, "matcher": m,
                             "ratio_far_ge_0p1": float(np.median(q[xd[k] >= 0.1])) if (xd[k] >= 0.1).any() else np.nan,
                             "ratio_far_le_0p01": float(np.median(q[xd[k] <= 0.01])) if (xd[k] <= 0.01).any() else np.nan,
                             "dominates": bool(np.all(q >= 1 - 1e-9))})
            for alpha in alphas:
                for order in all_orders(M):
                    if len(order) < 2: continue
                    d = gp_design([envs[m] for m in order], alpha)
                    if d is None: continue
                    st = d["stages"]; S = len(st); pre = 1.0; rej = 0.0; exc = 0.0; ratios = []
                    for s in range(S - 1):
                        a = st[s]["a_rej"]; g = float(envs[order[s]](np.array([a]))[0]); y = float(R[order[s]](a))
                        rej += pre * st[s]["r_rej"]; exc += pre * (g - y); ratios.append(g / y if y > 0 else np.inf)
                        pre *= st[s]["r_acc"]
                        srows.append({"dataset": ds, "seed": seed, "alpha": alpha, "family": fam, "order": ">".join(order), "stage": s + 1,
                                      "a_rej": a, "g_rej": g, "R_rej": y})
                    rows.append({"dataset": ds, "seed": seed, "alpha": alpha, "family": fam, "order": ">".join(order),
                                 "n_stages": S, "objective": d["frr_pred"], "share_reject_terms": rej / d["frr_pred"],
                                 "share_reject_excess": exc / d["frr_pred"], "a_rej_median": float(np.median([x["a_rej"] for x in st[:-1]])),
                                 "a_rej_min": float(min(x["a_rej"] for x in st[:-1])), "ratio_rej_median": float(np.median(ratios))})
        print(ds, seed, flush=True)
    del D
T = pd.DataFrame(rows); T.to_csv("../results/tables/T_tail_rows.csv", index=False)
SR = pd.DataFrame(srows); SR.to_csv("../results/tables/T_tail_stages.csv", index=False)
ST = SR.groupby(["dataset", "alpha", "family"]).agg(n_stages=("a_rej", "size"), a_rej_median=("a_rej", "median"),
        share_a_rej_gt_0p1=("a_rej", lambda v: float(np.mean(v > 0.1))), share_R_zero=("R_rej", lambda v: float(np.mean(v == 0)))).reset_index()
agg = T.groupby(["dataset", "alpha", "family"]).agg(n=("order", "size"), share_reject_terms=("share_reject_terms", "median"),
        share_reject_excess=("share_reject_excess", "median"), a_rej_median=("a_rej_median", "median"),
        frac_a_rej_gt_0p1=("a_rej_min", lambda v: float(np.mean(v > 0.1))), ratio_rej_median=("ratio_rej_median", "median")).reset_index()
agg = agg.merge(ST, on=["dataset", "alpha", "family"], suffixes=("_design", "_stage"))
agg["source"] = "tail_check.py: uncalibrated GP re-solved with the results/E1 envelopes (original splits, multi-stage orders); _design: per design, _stage: per reject threshold"
agg.to_csv("../results/tables/T_tail.csv", index=False)
C = pd.DataFrame(corn)
C.groupby(["dataset", "family"]).agg(ratio_far_ge_0p1=("ratio_far_ge_0p1", "median"), ratio_far_le_0p01=("ratio_far_le_0p01", "median"),
                                     dominates=("dominates", "mean"), n=("matcher", "size")).reset_index().to_csv("../results/tables/T_tail_corners.csv", index=False)
pd.set_option("display.width", 250)
print(agg.drop(columns="source").round(4).to_string())
print(pd.read_csv("../results/tables/T_tail_corners.csv").round(3).to_string())
