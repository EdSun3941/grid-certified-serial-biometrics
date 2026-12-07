"""IJIS v25 (pre-submission review, major comment 1): scalability of the general-purpose mixed-integer reference for P1
(MIQP solved by outer approximation with HiGHS, miqp_oa.py) on the instances of the scalability study (run_e7v2.py):
number of terms N = 1-5, number of fitting points (FAR bins 30-960, N = 2) and exponent grid size (spacing 0.1-0.005,
N = 2), D2 left index and D1 face C, split 0, 600-s limit per run.  For each instance the exact-dual LR-BB for P1 is run
again in the same session, immediately before the MIQP, so that both solvers are timed on the same machine and the
rerun can be compared with the stored E7v2 timings.  Single process, one run at a time.
Usage: python run_e7_miqp.py <dataset> <matcher> <N|D|B> [time_limit]  ->  results/E7miqp/e7miqp_<dataset>_<matcher>_<which>.csv"""
import os, sys, time, numpy as np, pandas as pd
from experiment_core import fitting_data, make_blocks
from envelope_solvers import fit_exact_dual
from miqp_oa import miqp_p1_oa
from data import data_file


def run(x, y, B, N, tl):
    out = []
    t = time.time(); _, v, info = fit_exact_dual(x, y, B, N, "P1", time_limit=tl)
    out.append({"obj": "P1", "method": "LR-BB exact dual", "value": v, "lb": info["lb"], "time": time.time() - t,
                "complete": info["complete"], "cert_gap": info["gap"], "status": "complete" if info["complete"] else "incomplete"})
    t = time.time(); r = miqp_p1_oa(x, y, B, N, time_limit=tl)
    out.append({"obj": "P1", "method": "MIQP-OA (HiGHS)", "value": r["value"], "lb": r["lb"], "time": time.time() - t,
                "complete": r["status"] == "optimal", "cert_gap": r["gap"], "status": r["status"], "iters": r["iters"],
                "n_supports": r["n_supports"]})
    return out


def main():
    ds, m, which = sys.argv[1], sys.argv[2], sys.argv[3]
    tl = float(sys.argv[4]) if len(sys.argv) > 4 else 600
    D = dict(np.load(data_file(ds))); tr, te = make_blocks(D, [m], 0); del D
    G = tr["_G"]; S = tr[m][0]; rows = []
    Bdef = np.round(np.arange(-3, 1e-9, 0.02), 4)                     # as in run_e7v2.py
    if which == "N":
        x, y, _, _ = fitting_data(S[G], S[~G])
        for N in [1, 2, 3, 4, 5]:
            for r in run(x, y, Bdef, N, tl): r.update(N=N, nD=len(x), nB=len(Bdef)); rows.append(r)
            print(which, "N", N, [(r["method"], round(r["time"], 2), r["status"]) for r in rows[-2:]], flush=True)
    elif which == "D":
        for nb in [30, 60, 120, 240, 480, 960]:
            x, y, _, _ = fitting_data(S[G], S[~G], nbins=nb)
            for r in run(x, y, Bdef, 2, tl): r.update(N=2, nD=len(x), nB=len(Bdef), nbins=nb); rows.append(r)
            print(which, "nbins", nb, [(r["method"], round(r["time"], 2), r["status"]) for r in rows[-2:]], flush=True)
    elif which == "B":
        x, y, _, _ = fitting_data(S[G], S[~G])
        for st in [0.1, 0.05, 0.02, 0.01, 0.005]:
            B = np.round(np.arange(-3, 1e-9, st), 4)
            for r in run(x, y, B, 2, tl): r.update(N=2, nD=len(x), nB=len(B), bstep=st); rows.append(r)
            print(which, "bstep", st, [(r["method"], round(r["time"], 2), r["status"]) for r in rows[-2:]], flush=True)
    os.makedirs("../results/E7miqp", exist_ok=True)
    df = pd.DataFrame(rows); df.insert(0, "which", which); df.insert(0, "matcher", m); df.insert(0, "dataset", ds)
    df.to_csv(f"../results/E7miqp/e7miqp_{ds}_{m}_{which}.csv", index=False)


if __name__ == "__main__":
    main()
