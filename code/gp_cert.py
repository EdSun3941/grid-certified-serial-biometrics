"""IJIS v25 (pre-submission review, minor comment 2): optimality certificate for the geometric programs (3) solved by
SLSQP.  After the logarithmic change of variables, (3) is convex: log-sum-exp objective and constraints, linear order
constraints, finite bounds.  For the solution z of gp_design and multipliers lambda >= 0 estimated from the KKT
conditions (non-negative least squares on the active constraints and the free coordinates), weak duality gives the
lower bound g(lambda) = min_{z in box} L(z, lambda) <= optimum.  The inner minimum is computed by L-BFGS-B and then
bounded from below rigorously by convexity, L(z^) + sum_j min(dL_j (l_j - z^_j), dL_j (u_j - z^_j)).  The reported
gap is the relative difference between the GP's FRR value exp(f0(z)) and exp(lower bound).
Designs: every order and requirement of the proposed envelope (exact-dual LR-BB, P1, N = 2; envelope terms of
results/E1xd) on the original splits, the GPs behind results/E3b (LR-P1-N2 rows); the re-solved objective is checked
against the stored frr_pred_gp.  Subsets whose score file is absent are skipped.
Output: results/tables/T_gp_cert_rows.csv, results/tables/T_gp_cert.csv"""
import json, os, sys, numpy as np, pandas as pd
from scipy.optimize import minimize, nnls
from experiment_core import fitting_data, make_blocks
from serial_design import Envelope, gp_design, _lse, LOGMIN
from data import MATCHERS, data_file

OUT = "../results/tables"


def problem(envs, alpha):
    """The GP of gp_design as (objective block, list of convex constraint functions f_i(z) <= 0, bounds, index map)."""
    S = len(envs); idx = []; n = 0
    for s in range(S):
        if s < S - 1: idx.append({"aa": n, "ar": n + 1, "ra": n + 2, "rr": n + 3}); n += 4
        else: idx.append({"a": n, "r": n + 1}); n += 2
    def rows(kacc, kprev, klast):
        R = []
        for s in range(S):
            e = np.zeros(n)
            for j in range(s): e[idx[j][kprev]] = 1
            e[idx[s][kacc] if s < S - 1 else idx[s][klast]] = 1; R.append(e)
        return np.zeros(S), np.array(R)
    obj = rows("rr", "ra", "r"); far = rows("aa", "ar", "a")
    cons = [("lse", far[0] - np.log(alpha), far[1])]               # lse(far) - log(alpha) <= 0
    lo, hi = np.zeros(n), np.zeros(n)
    for s in range(S):
        env = envs[s]
        pairs = [(idx[s]["aa"], idx[s]["ra"]), (idx[s]["ar"], idx[s]["rr"])] if s < S - 1 else [(idx[s]["a"], idx[s]["r"])]
        for ia, ir in pairs:
            lo[ia], hi[ia] = np.log(env.xmin), np.log(env.xmax); lo[ir], hi[ir] = LOGMIN, 0.0
            for logc, E in env.gp_rows(ia, ir, n): cons.append(("lse", logc, E))
        if s < S - 1:
            i = idx[s]
            e1 = np.zeros(n); e1[i["ar"]] = -1; e1[i["aa"]] = 1; cons.append(("lin", 0.0, e1))   # a_acc - a_rej <= 0
            e2 = np.zeros(n); e2[i["ra"]] = -1; e2[i["rr"]] = 1; cons.append(("lin", 0.0, e2))   # r_rej - r_acc <= 0
    return obj, cons, lo, hi, idx


def fval(c, z):
    if c[0] == "lse":
        v, g = _lse(c[1], c[2], z); return v, g
    return float(c[2] @ z), c[2]


def certify(envs, alpha, design):
    obj, cons, lo, hi, idx = problem(envs, alpha)
    z = np.zeros(len(lo))
    for s, st in enumerate(design["stages"]):
        i = idx[s]
        if "a_rej" in st: z[i["aa"]], z[i["ar"]], z[i["ra"]], z[i["rr"]] = np.log([st["a_acc"], st["a_rej"], st["r_acc"], st["r_rej"]])
        else: z[i["a"]], z[i["r"]] = np.log([st["a_acc"], st["r_acc"]])
    f0, g0 = _lse(*obj, z)
    vals = [fval(c, z) for c in cons]
    viol = max(v for v, _ in vals)
    free = (z > lo + 1e-7) & (z < hi - 1e-7)
    act = [k for k, (v, _) in enumerate(vals) if v > -1e-5]
    lam = np.zeros(len(cons))
    if act and free.any():
        A = np.stack([vals[k][1][free] for k in act], 1); lam_a, _ = nnls(A, -g0[free]); lam[act] = lam_a
    def L(x):
        v, g = _lse(*obj, x)
        for k in np.nonzero(lam)[0]:
            vk, gk = fval(cons[k], x); v += lam[k] * vk; g = g + lam[k] * gk
        return v, g
    r = minimize(L, np.clip(z, lo, hi), jac=True, method="L-BFGS-B", bounds=list(zip(lo, hi)), options={"ftol": 1e-15, "gtol": 1e-12, "maxiter": 5000})
    xh = r.x; v, g = L(xh)
    lb = v + np.sum(np.minimum(g * (lo - xh), g * (hi - xh)))      # valid lower bound on min over the box (convexity)
    return dict(log_frr=float(f0), log_lb=float(lb), rel_gap=float(np.exp(f0 - lb) - 1.0), max_viol=float(viol), n_active=len(act))


def run(ds):
    try:
        D = dict(np.load(data_file(ds)))
    except FileNotFoundError:
        print("skip", ds); return []
    M = MATCHERS[ds]; rows = []
    for seed in range(10):
        tr, _ = make_blocks(D, M, seed); G = tr["_G"]
        xd = pd.read_csv(f"../results/E1xd/xd_{ds}_s{seed}.csv"); xd = xd[xd.method == "LR-P1-N2"]
        envs = {}
        for m in M:
            S = tr[m][0]; _, _, xs, _ = fitting_data(S[G], S[~G])
            terms = [tuple(t) for t in json.loads(xd[xd.matcher == m].terms_new.iloc[0])]
            envs[m] = Envelope("posy", terms, float(xs.min()), float(xs.max()))
        e3 = pd.read_csv(f"../results/E3b/main_{ds}_s{seed}.csv"); e3 = e3[e3.method == "LR-P1-N2"]
        for _, r in e3.iterrows():
            order = r.order.split(">"); d = gp_design([envs[m] for m in order], r.alpha)
            row = dict(dataset=ds, seed=seed, alpha=r.alpha, order=r.order, n_stages=len(order), feasible_stored=bool(r.feasible),
                       feasible=d is not None)
            if d is not None:
                row.update(frr_pred_gp=d["frr_pred"], frr_pred_gp_stored=r.frr_pred_gp, **certify([envs[m] for m in order], r.alpha, d))
            rows.append(row)
        print(ds, seed, flush=True)
    del D
    return rows


if __name__ == "__main__":
    dss = sys.argv[1:] or ["fing_x_face", "fing_x_fing", "face_x_face"]
    old = pd.read_csv(f"{OUT}/T_gp_cert_rows.csv") if os.path.exists(f"{OUT}/T_gp_cert_rows.csv") else pd.DataFrame()
    new = pd.DataFrame([x for ds in dss for x in run(ds)])
    if len(old) and len(new): old = old[~old.dataset.isin(new.dataset.unique())]
    R = pd.concat([old, new], ignore_index=True); R.to_csv(f"{OUT}/T_gp_cert_rows.csv", index=False)
    F = R[R.feasible]
    T = F.groupby("dataset").agg(n_gp=("rel_gap", "size"), max_rel_gap=("rel_gap", "max"), median_rel_gap=("rel_gap", "median"),
                                 n_gap_above_1e6=("rel_gap", lambda x: int((x > 1e-6).sum())), max_viol=("max_viol", "max"),
                                 max_rel_diff_stored=("frr_pred_gp", lambda x: float(np.max(np.abs(x / F.loc[x.index, "frr_pred_gp_stored"] - 1))))).reset_index()
    # E3b marks a design infeasible when its calibration fails as well, so only stored-feasible designs are compared
    T["n_stored_feasible"] = [int(R[R.dataset == d].feasible_stored.sum()) for d in T.dataset]
    T["n_stored_feasible_not_reproduced"] = [int((R[R.dataset == d].feasible_stored & ~R[R.dataset == d].feasible).sum()) for d in T.dataset]
    T["source"] = "gp_cert.py: GPs of the proposed designs (E3b LR-P1-N2, original splits), Lagrangian lower bound with KKT multipliers"
    T.to_csv(f"{OUT}/T_gp_cert.csv", index=False)
    pd.set_option("display.width", 250); print(T.drop(columns=["source"]).to_string())
    print(F.sort_values("rel_gap").tail(5)[["dataset", "seed", "alpha", "order", "rel_gap", "max_viol", "n_active"]].to_string())
