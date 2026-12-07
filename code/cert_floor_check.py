"""IJIS v26 (deep-audit review, Major Comment 2): re-fits the D4 face-matcher envelopes of envelope_certs.py (training
half and fold A, splits 0-9; these include the only fit with a negative root bound and the longest fits) with the v26
solver, in which the P1 bound has the floor 0 and the SLSQP status of the root relaxation is recorded.  Checks that
the search is unchanged (same nodes, final gap, completeness and number of open leaves as T_envelope_certs.csv) and
that the root gap equals min(stored root gap, 1).  Diagnostics of the root node: SLSQP status and largest relative
violation of the curve constraints of the convexified problem (7), its value, and the first root bound (exact dual at
the recovered multipliers, floored at 0).  Output: results/tables/T_cert_floor_check.csv"""
import numpy as np, pandas as pd
from experiment_core import fit_envelope
from data import MATCHERS, data_file, split_subjects
from run_fresh import blocks
ds = "lfw_x_fing"; M = MATCHERS[ds]; D = dict(np.load(data_file(ds)))
old = pd.read_csv("../results/tables/T_envelope_certs.csv"); rows = []
for seed in range(10):
    r_tr, c_tr, _, _ = split_subjects(D["row_subject"], D["col_subject"], seed)
    Btr, Gtr = blocks(D, M, r_tr, c_tr)
    subj = np.unique(D["col_subject"][c_tr]); perm = np.random.default_rng(5000 + seed).permutation(len(subj))
    A = set(subj[perm[: len(subj) // 2]].tolist())
    rA = r_tr[np.array([s in A for s in D["row_subject"][r_tr]])]; cA = c_tr[np.array([s in A for s in D["col_subject"][c_tr]])]
    BA, GA = blocks(D, M, rA, cA)
    for part, blk, G in [("training half", Btr, Gtr), ("fold A", BA, GA)]:
        S = blk["face_S"]; env, info = fit_envelope("XD-P1-N2", S[G], S[~G], seed=seed, time_limit=300)
        o = old[(old.dataset == ds) & (old.seed == seed) & (old.design_data == part) & (old.matcher == "face_S")].iloc[0]
        rows.append(dict(seed=seed, design_data=part, nodes=int(info["nodes"]), nodes_v25=int(o.nodes), gap=float(info["gap"]), gap_v25=o.gap,
                         complete=bool(info["complete"]), complete_v25=bool(o.complete), open_leaves=int(info["n_open_leaves"]),
                         open_leaves_v25=int(o.open_leaves), root_gap=float(info["root_gap"]), root_gap_v25=o.root_gap,
                         root_qp_success=info.get("root_qp_success"), root_qp_max_rel_violation=info.get("root_qp_max_rel_violation"),
                         root_ub=float(info["root_ub"]), root_qp_value=info.get("root_qp_value"), root_lb_first=float(info["root_lb_first"]),
                         fit_time=float(info["total_time"]), fit_time_v25=o.fit_time))
        print(rows[-1], flush=True)
T = pd.DataFrame(rows)
T["search_unchanged"] = (T.nodes == T.nodes_v25) & np.isclose(T.gap, T.gap_v25, rtol=0, atol=1e-12) & (T.complete == T.complete_v25) & (T.open_leaves == T.open_leaves_v25)
T["root_gap_as_floored"] = np.isclose(T.root_gap, np.minimum(T.root_gap_v25, 1.0), rtol=1e-9, atol=1e-12)
T["source"] = "cert_floor_check.py (v26 solver: P1 bound floored at 0; D4 face matcher, envelope_certs.py fits)"
T.to_csv("../results/tables/T_cert_floor_check.csv", index=False)
T["root_bound_share_of_relaxation"] = T.root_lb_first / T.root_qp_value
T["relaxation_gap"] = 1 - T.root_qp_value / T.root_ub
T.to_csv("../results/tables/T_cert_floor_check.csv", index=False)
print(T[["seed", "design_data", "search_unchanged", "root_gap_as_floored", "root_qp_success", "root_qp_max_rel_violation",
         "relaxation_gap", "root_bound_share_of_relaxation", "root_gap"]].round(4).to_string())
