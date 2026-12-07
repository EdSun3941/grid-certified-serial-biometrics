"""IJIS v14 (simulated review of v13, method A3): certificate and dominance status of the proposed envelopes of the new
splits (D1-D3, seeds 10-29) and of D4 (seeds 0-9), on both design data sets of run_fresh.py: the whole training half
(bootstrap calibration) and fold A (held-out calibration).  run_fresh.py kept only the fitting time of these envelopes, so
every envelope is fitted again with the same call (fit_envelope("XD-P1-N2", ...), exact-dual LR-BB, P1, N = 2, which is
deterministic) and its status is recorded: complete search, final relative gap, root gap, nodes, open leaves, constraint
generation rounds, and dominance of every training corner point.
Reproduction check: with the re-fitted envelope, the single-stage proposed design of every matcher and requirement is
designed and calibrated again exactly as in run_fresh.design_all (same bootstrap seeds) and compared with the stored run:
on the training half its calibrated thresholds and training FAR/FRR, on fold A its fold-A FAR/FRR.
Usage: python envelope_certs.py [dataset ...]   (per subset, then python envelope_certs.py --merge)
Output: results/tables/T_envelope_certs.csv (one row per subset, split, design data and matcher; `source` column)"""
import glob, json, sys, time, numpy as np, pandas as pd
from experiment_core import fit_envelope
import serial_design as sd
from serial_design import gp_design, calibrated_design, simulate
from data import MATCHERS, data_file, split_subjects
from run_fresh import ALPHAS, blocks
R = "../results"; OUT = f"{R}/tables"
SEEDS = {"fing_x_face": range(10, 30), "fing_x_fing": range(10, 30), "face_x_face": range(10, 30), "lfw_x_fing": range(10)}


def single_stage(env, blk, G, m, alpha, rsub, csub, boot_seed, conf=0.95, B=300):
    sd.BOOT.update(row_subj=rsub, col_subj=csub, B=B, seed=boot_seed)
    d = gp_design([env], alpha)
    if d is None: return None
    c = calibrated_design(d, [env], [blk[m]], G, alpha, conf=conf, joint=True, imp_sorted=[np.sort(blk[m][~G])], final="boot")
    return None if c is None else c[0]


def main(dsets):
    rows = []
    for ds in dsets:
        M = MATCHERS[ds]; D = dict(np.load(data_file(ds)))
        for seed in SEEDS[ds]:
            stored = pd.read_csv(f"{R}/E3fresh/fresh_{ds}_s{seed}.csv")
            stored = stored[(stored.method == "LR-P1-N2") & (stored.n_stages == 1)]
            r_tr, c_tr, _, _ = split_subjects(D["row_subject"], D["col_subject"], seed)
            Btr, Gtr = blocks(D, M, r_tr, c_tr)
            subj = np.unique(D["col_subject"][c_tr]); perm = np.random.default_rng(5000 + seed).permutation(len(subj))
            A = set(subj[perm[: len(subj) // 2]].tolist())
            inA_r = np.array([s in A for s in D["row_subject"][r_tr]]); inA_c = np.array([s in A for s in D["col_subject"][c_tr]])
            rA, cA = r_tr[inA_r], c_tr[inA_c]
            BA, GA = blocks(D, M, rA, cA)
            for part, blk, G, rs, cs, bseed in [("training half", Btr, Gtr, D["row_subject"][r_tr], D["col_subject"][c_tr], 1000 + seed),
                                                ("fold A", BA, GA, D["row_subject"][rA], D["col_subject"][cA], 3000 + seed)]:
                for m in M:
                    S = blk[m]; env, info = fit_envelope("XD-P1-N2", S[G], S[~G], seed=seed, time_limit=300)
                    ok, cmp_ = True, 0
                    for alpha in ALPHAS[ds]:
                        thr = single_stage(env, blk, G, m, alpha, rs, cs, bseed)
                        st = stored[np.isclose(stored.alpha, alpha) & (stored.order == m)
                                    & (stored.calib == ("boot" if part == "training half" else "xfit"))]
                        if len(st) != 1: ok = False; continue
                        st = st.iloc[0]
                        if part == "training half":
                            if thr is None: ok &= not bool(st.feasible); continue
                            fa, fr, _, _ = simulate([blk[m]], G, thr); cmp_ += 1
                            ok &= bool(st.feasible) and np.allclose(json.loads(st.thr), thr, rtol=1e-12, atol=0) \
                                and np.isclose(fa, st.far_train, rtol=0, atol=1e-15) and np.isclose(fr, st.frr_train, rtol=0, atol=1e-15)
                        else:
                            if thr is None: ok &= bool(pd.isna(st.frr_foldA)); continue
                            fa, fr, _, _ = simulate([blk[m]], G, thr); cmp_ += 1
                            ok &= np.isclose(fa, st.far_foldA, rtol=0, atol=1e-15) and np.isclose(fr, st.frr_foldA, rtol=0, atol=1e-15)
                    rows.append(dict(dataset=ds, seed=seed, design_data=part, matcher=m, complete=bool(info.get("complete")),
                                     gap=float(info.get("gap", np.nan)), root_gap=float(info.get("root_gap", np.nan)),
                                     nodes=int(info.get("nodes", -1)), open_leaves=int(info.get("n_open_leaves", -1)),
                                     rounds=int(info["rounds"]), dominates_all=bool(info["dominates_all"]),
                                     n_corners=int(info["n_dom"]), fit_time=float(info["total_time"]),
                                     single_stage_compared=cmp_, single_stage_reproduced=bool(ok)))
                    print(ds, seed, part, m, rows[-1]["complete"], round(rows[-1]["gap"], 6), rows[-1]["dominates_all"], ok, flush=True)
    T = pd.DataFrame(rows); T["source"] = "envelope_certs.py (re-fit of the proposed envelopes of results/E3fresh; reproduction vs stored single-stage designs)"
    return T


if __name__ == "__main__":
    if sys.argv[1:] == ["--merge"]:        # combine per-subset runs (python envelope_certs.py <dataset> run in parallel)
        T = pd.concat([pd.read_csv(f"{OUT}/T_envelope_certs_{d}.csv") for d in SEEDS], ignore_index=True)
        T.to_csv(f"{OUT}/T_envelope_certs.csv", index=False); print(len(T), "rows merged"); sys.exit()
    ds_ = sys.argv[1:] or list(SEEDS)
    T = main(ds_)
    f = f"{OUT}/T_envelope_certs.csv" if not sys.argv[1:] else f"{OUT}/T_envelope_certs_{'_'.join(ds_)}.csv"
    T.to_csv(f, index=False)
    print(T.groupby(["dataset", "design_data"]).agg(n=("complete", "size"), complete=("complete", "sum"), dominates=("dominates_all", "sum"),
                                                     max_gap=("gap", "max"), max_root_gap=("root_gap", "max"), max_nodes=("nodes", "max"),
                                                     reproduced=("single_stage_reproduced", "sum")).to_string())
