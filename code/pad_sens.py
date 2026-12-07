"""IJIS v25 (pre-submission review, major comment 5a): sensitivity of the FRR comparison with presentation-attack
detection (PAD; Sect. 4.7, Table S24) to (i) detectors with different bona fide error rates for the face and the
fingerprints and (ii) dependence between the detector's bona fide rejections and the matcher scores.

Designs, splits and genuine test comparisons are those of spoof_sens.py (designs selected at alpha = 1e-3; E3b for
D1-D3, E3fresh 'boot' for D4; ties averaged).  A trait is acquired at the first stage that uses one of its matchers;
parallel fusion acquires every trait.  A genuine claim is accepted iff the matchers accept it and every detector it
meets passes it.  The detector of trait t rejects a bona fide presentation with probability
    p_t(z) = Phi((c_t - rho z) / sqrt(1 - rho^2)),
where z is the standardized normal score of the presentation's rank among the genuine test comparisons (mean of the
normal scores of the trait's matchers; the two face matchers of D1 compare one image) and c_t is set so that the mean
of p_t over the genuine test comparisons equals the trait's BPCER b_t.  rho = 0 is the independent detector of
spoof_sens.py; rho > 0 concentrates the rejections on low-scoring (for example low-quality) presentations.  The BPCER
of the face detector is k times that of the fingerprint detectors (k = 1: equal rates).
For every (rho, k) the expected test FRR is computed exactly (no sampling) as a function of the fingerprint BPCER b,
and the break-even b* is the smallest b in (0, 0.05] at which the mean FRR of the proposed design (over the ten
splits) falls below that of the compared method (0 if it is lower already without detection; NaN if never).
Check: rho = 0, k = 1, b = 0.01 reproduces frr_test_pad of spoof_sens.py for every split and method (v26: against
spoof_sens_raw_<dataset>.csv, whose D4 values come from the PC for splits 2-9).  v27: the SPRT of D4 splits 4 and 7
uses the tie tolerance of spoof_tieorder.py (a cumulative LLR within a relative 1e-9 of a bound counts as on the
bound), which reproduces the PC values of these splits, so the D4 SPRT is no longer left out of T_pad_sens.csv
(until v26 it was, because the exact comparison on this machine reproduced only the local copy).
Output: results/tables/T_pad_sens.csv, results/tables/pad_sens_raw_<dataset>.csv"""
import json, sys, glob, os, re, numpy as np, pandas as pd
from scipy.stats import norm, rankdata
from sklearn.linear_model import LogisticRegression
from experiment_core import make_blocks
from serial_design import llr_function
from data import MATCHERS, data_file
from spoof_trait import TRAITS, ALPHA
from spoof_sens import paths, first_use, BPCER, TIE_TOL, paths_tol

METHODS = ["LR-P1-N2", "S3-SPRT", "P0-Parallel", "P1-LLR", "P2-LogReg"]
RHOS = [0.0, 0.5, 0.8]; KS = [0.5, 1.0, 2.0]
BGRID = np.round(np.arange(0.0, 0.05 + 1e-12, 0.0001), 6)
OUT = "../results/tables"


def reject_prob(z, b, rho):
    """Detector rejection probability of every comparison (rows) for every BPCER in b (columns); mean over rows = b.
    The offsets c_t are found by bisection, vectorized over the BPCER grid (60 halvings of [-12, 12])."""
    n = len(z); b = np.asarray(b, float)
    if rho == 0:
        P = np.repeat(b[None, :], n, 0)
    else:
        sd = np.sqrt(1 - rho ** 2); lo = np.full(len(b), -12.0); hi = np.full(len(b), 12.0)
        for _ in range(60):
            c = 0.5 * (lo + hi); m = norm.cdf((c[None, :] - rho * z[:, None]) / sd).mean(0)
            lo = np.where(m < b, c, lo); hi = np.where(m < b, hi, c)
        P = norm.cdf(((0.5 * (lo + hi))[None, :] - rho * z[:, None]) / sd)
    P[:, b <= 0] = 0.0
    return P


def frr_curve(acc, acq, Pt):
    """Expected FRR for every BPCER of the grid; acc (n,), acq (n, T) bool, Pt list of (n, nb) rejection probabilities."""
    pas = np.repeat(acc.astype(float)[:, None], Pt[0].shape[1], 1)
    for t in range(acq.shape[1]):
        pas *= np.where(acq[:, t][:, None], 1.0 - Pt[t], 1.0)
    return 1.0 - pas.mean(0)


def run(ds):
    M = MATCHERS[ds]; D = dict(np.load(data_file(ds))); TR = TRAITS[ds]; tnames = list(TR); face = [("face" in t) for t in tnames]
    D4 = ds == "lfw_x_fing"
    sel = pd.read_csv(f"{OUT}/T_fresh_selected.csv" if D4 else f"{OUT}/T_rev_selected.csv")
    if D4: sel = sel[sel.calib == "boot"]
    # D4: the SPRT of splits 4 and 7 was evaluated on the PC for Table S24; v27 reproduces it with the tie tolerance
    # of spoof_tieorder.py (TIE_TOL), so the check is made against the merged file for every method
    ref = pd.read_csv(f"{OUT}/spoof_sens_raw_{ds}.csv", float_precision="round_trip")
    rows = []
    for seed in range(10):
        e3 = pd.read_csv(f"../results/E3fresh/fresh_{ds}_s{seed}.csv") if D4 else pd.read_csv(f"../results/E3b/main_{ds}_s{seed}.csv")
        if D4: e3 = e3[e3.calib == "boot"]
        e3 = e3[(e3.feasible == True) & np.isclose(e3.alpha, ALPHA)]
        tr, te = make_blocks(D, M, seed); G, Gt = tr["_G"], te["_G"]
        llr = {m: llr_function(tr[m][0][G], tr[m][0][~G]) for m in M}
        mu = {m: (tr[m][0][~G].mean(), tr[m][0][~G].std() + 1e-12) for m in M}
        X_tr = np.stack([tr[m][0].ravel() for m in M], 1); mu_x, sd_x = X_tr.mean(0), X_tr.std(0) + 1e-12
        y = G.ravel(); rg = np.random.default_rng(seed); imp_idx = np.nonzero(~y)[0]
        sub = np.concatenate([np.nonzero(y)[0], rg.choice(imp_idx, min(len(imp_idx), 200000), replace=False)])
        lr = LogisticRegression(class_weight="balanced", max_iter=2000).fit((X_tr[sub] - mu_x) / sd_x, y[sub]); del X_tr
        # quality proxy of every genuine test comparison and trait
        zt = []
        for t in tnames:
            q = np.mean([norm.ppf((rankdata(te[m][0][Gt]) - 0.5) / Gt.sum()) for m in TR[t]], axis=0)
            zt.append((q - q.mean()) / q.std())
        z = np.stack(zt, 1)
        sc = {m: te[m][0] for m in M}
        PT = {(rho, k): [reject_prob(z[:, t], np.minimum(BGRID * (k if face[t] else 1.0), 0.999), rho) for t in range(len(tnames))]
              for rho in RHOS for k in KS}
        for meth in METHODS:
            s = sel[(sel.dataset == ds) & (sel.seed == seed) & np.isclose(sel.alpha, ALPHA) & (sel.method == meth)]
            if len(s) == 0: continue
            orders = s.orders.iloc[0].split("|"); curves = {}
            for order in orders:
                r = e3[(e3.method == meth) & (e3.order == order)].iloc[0]; thr = json.loads(r.thr)
                par_ = meth.startswith("P"); chain = list(M) if par_ else order.split(">")
                thr = thr if par_ else [tuple(x) if isinstance(x, list) else x for x in thr]
                if par_:
                    if meth == "P0-Parallel": f = sum((sc[m] - mu[m][0]) / mu[m][1] for m in M)
                    elif meth == "P1-LLR": f = sum(llr[m](sc[m]) for m in M)
                    else:
                        X = np.stack([sc[m].ravel() for m in M], 1); f = lr.decision_function((X - mu_x) / sd_x).reshape(Gt.shape)
                    acc, used = f >= thr[0], np.full(Gt.shape, len(M), np.int8)
                else:
                    xs = [sc[m] for m in chain]
                    if meth == "S3-SPRT":
                        c = 0; cum = []
                        for m, x in zip(chain, xs): c = c + llr[m](x); cum.append(c)
                        xs = cum
                    tol = TIE_TOL.get((ds, meth, seed))
                    acc, used = paths(xs, thr) if tol is None else paths_tol(xs, thr, tol)
                fu = [1 if par_ else first_use(chain, TR[t]) for t in tnames]
                acq = np.stack([used[Gt] >= f_ for f_ in fu], 1)
                for rho in RHOS:
                    for k in KS:
                        curves.setdefault((rho, k), []).append(frr_curve(acc[Gt], acq, PT[(rho, k)]))
            for (rho, k), cs in curves.items():
                cv = np.mean(cs, axis=0)
                rows.append(dict(dataset=ds, seed=seed, method=meth, rho=rho, k=k, frr=json.dumps([round(float(v), 10) for v in cv])))
            chk = np.mean(curves[(0.0, 1.0)], axis=0)[int(round(BPCER / 0.0001))]
            want = ref[(ref.seed == seed) & (ref.method == meth)].frr_test_pad.iloc[0]
            # the logistic regression is refitted here; its solver may end at slightly different coefficients on another
            # machine, so only the other methods must reproduce spoof_sens.py exactly (the difference is recorded)
            if meth != "P2-LogReg": assert abs(chk - want) < 1e-9, (ds, seed, meth, chk, want)
            for row in rows[-len(curves):]: row["ref_diff_b001"] = float(chk - want)
        print(ds, seed, flush=True)
    del D
    return rows


def breakeven(Rds):
    out = []
    for (ds, rho, k), g in Rds.groupby(["dataset", "rho", "k"]):
        mean = {m: np.mean([json.loads(s) for s in g[g.method == m].frr], axis=0) for m in g.method.unique()}
        p = mean["LR-P1-N2"]
        for m, c in mean.items():
            if m == "LR-P1-N2": continue
            d = p - c; below = np.nonzero(d < 0)[0]
            be = 0.0 if d[0] < 0 else (np.nan if len(below) == 0 else float(BGRID[below[0] - 1] + (BGRID[below[0]] - BGRID[below[0] - 1]) * d[below[0] - 1] / (d[below[0] - 1] - d[below[0]])))
            i01 = int(round(0.01 / 0.0001))
            out.append(dict(dataset=ds, rho=rho, k=k, method=m, breakeven_bpcer=be, frr_prop_b0=p[0], frr_meth_b0=c[0],
                            frr_prop_b001=p[i01], frr_meth_b001=c[i01]))
    return pd.DataFrame(out)


if __name__ == "__main__":
    dss = [a for a in sys.argv[1:] if not a.startswith("--")] or ["fing_x_face", "fing_x_fing", "lfw_x_fing"]
    if "--aggregate-only" not in sys.argv:
        for ds in dss:
            pd.DataFrame(run(ds)).to_csv(f"{OUT}/pad_sens_raw_{ds}.csv", index=False)
    # v27: only the per-subset files (not the *_v26.csv copy kept for the record)
    R = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{OUT}/pad_sens_raw_*.csv"))
                   if re.fullmatch(r"pad_sens_raw_(fing_x_face|fing_x_fing|lfw_x_fing)\.csv", os.path.basename(f))], ignore_index=True)
    T = breakeven(R); T["source"] = "pad_sens.py: designs of spoof_sens.py, genuine test comparisons, exact expectation over the detector"
    T.to_csv(f"{OUT}/T_pad_sens.csv", index=False)
    pd.set_option("display.width", 250); print(T.drop(columns=["source"]).round(5).to_string())
