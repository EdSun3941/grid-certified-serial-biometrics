"""IJIS v19: descriptive summaries computed from stored results (no experiment is rerun).  All were added after all
other results were known.

(a) T_single_matcher.csv -- the selected proposed design (all orders, as in the paper) against the proposed design
    restricted to single-stage orders, i.e. the best single matcher designed, calibrated (subject bootstrap) and
    selected (smallest training FRR, ties averaged) in the same way.  Original splits of D1-D3 (results/E3b), new
    splits of D1-D3 and the ten D4 splits (results/E3fresh, calibration boot).  Paired difference per split, corrected
    resampled t-test (analyze_rev.corrected_t), unadjusted p and Holm-adjusted p across the settings of each set of
    splits (D1-D3 original: 8; D1-D3 new: 8; D4: 3).  For D4 this reproduces the rows "face only" and "all orders
    (paper)" of T_d4_subsets.csv.

(b) T_pad_frr.csv -- test FRR with a presentation-attack detector at every trait acquisition (BPCER 0.01 per
    acquisition, independent of the scores), selected designs at alpha = 1e-3, from the per-split rows written by
    spoof_sens.py (results/tables/spoof_sens_raw_<subset>.csv; D4: the merged file of merge_d4_spoof.py).  Paired
    difference between the proposed design and every other method, with the number of splits in which the proposed
    design is lower / higher and the corrected resampled t-test (unadjusted).  Column breakeven_bpcer: BPCER above
    which the proposed design has the lower mean FRR, by linear interpolation of the mean FRRs between BPCER 0 and 0.01.

(c) T_single_matched.csv -- comparison (a) at matched FAR, because the single-matcher designs realize a lower test FAR
    than the selected designs.  As in matched_far.py, the final threshold is re-set on the test half to the most
    permissive value whose test FAR does not exceed alpha (an oracle operating point, not a deployable design); for a
    single matcher this is its test-half operating staircase at alpha.  The selected designs' values are those of
    T_rev_matchedfar.csv / T_fresh_matchedfar.csv (matched_far.py).  The single-matcher rows need the processed score
    files and are written per subset, so that a subset can be evaluated where its score file is stored:
        python analyze_cost_benefit.py --matched-rows <subset> [--data <npz>] [--results <results folder>] [--out <csv>]
                                       [--seeds lo-hi]   (a seed range splits a long run; concatenate the csv files)
    (NumPy and pandas only; every stored single-stage design is first re-evaluated on the test half and must reproduce
    its stored test FRR and FAR), then
        python analyze_cost_benefit.py --merge-matched

Usage: python analyze_cost_benefit.py            (a) and (b), and (c) if the per-subset rows exist"""
import glob, json, os, sys, numpy as np, pandas as pd
R = "../results"; OUT = f"{R}/tables"
DSETS = ["fing_x_face", "fing_x_fing", "face_x_face", "lfw_x_fing"]
BPCER_STORED = 0.01                                                # BPCER of spoof_sens.py
SPLITS = lambda ds: ([("new", "E3fresh/fresh_{}_s{}.csv", range(10))] if ds == "lfw_x_fing" else
                     [("original", "E3b/main_{}_s{}.csv", range(10)), ("new", "E3fresh/fresh_{}_s{}.csv", range(10, 30))])


def best(c):
    """rows tied for the smallest training FRR (the tie-average of the paper is the mean over these rows)"""
    return c[np.isclose(c.frr_train, c.frr_train.min(), rtol=0, atol=1e-12)]


def holm(p):
    p = np.asarray(p, float); o = np.argsort(p); m = len(p); adj = np.empty(m); run = 0.0
    for k, i in enumerate(o):
        run = max(run, (m - k) * p[i]); adj[i] = min(1.0, run)
    return adj


def single_matcher():
    from analyze_rev import corrected_t
    out = []
    for tag, pat in [("original", "E3b/main_{}_s*.csv"), ("new", "E3fresh/fresh_{}_s*.csv")]:
        for ds in DSETS:
            fs = sorted(glob.glob(f"{R}/" + pat.format(ds)))
            if not fs: continue
            df = pd.concat([pd.read_csv(f) for f in fs], ignore_index=True)
            df = df[(df.calib == "boot") & (df.feasible == True) & (df.method == "LR-P1-N2")]
            rows = []
            for (a, seed), g in df.groupby(["alpha", "seed"]):
                s1 = best(g[g.n_stages == 1]); sa = best(g)
                assert len(s1) and len(sa), (ds, a, seed)
                rows.append(dict(alpha=a, seed=seed, frr_single=s1.frr_test.mean(), frr_sel=sa.frr_test.mean(),
                                 ok_single=float((s1.far_test <= a).mean()), ok_sel=float((sa.far_test <= a).mean()),
                                 far_single=s1.far_test.mean() / a, far_sel=sa.far_test.mean() / a,
                                 stages_gen=sa.stages_gen.mean(), matcher="|".join(sorted(s1.order.unique()))))
            S = pd.DataFrame(rows)
            for a, g in S.groupby("alpha"):
                d = (g.frr_sel - g.frr_single).values; m, ci, p = corrected_t(d)
                out.append(dict(splits=tag, dataset=ds, alpha=a, n=len(g), frr_single=g.frr_single.mean(), frr_sel=g.frr_sel.mean(),
                                reduction=1.0 - g.frr_sel.mean() / g.frr_single.mean(), ratio=g.frr_single.mean() / g.frr_sel.mean(),
                                diff=m, ci_lo=ci[0], ci_hi=ci[1], p=p, n_lower=int((d < 0).sum()), n_higher=int((d > 0).sum()),
                                n_met_single=g.ok_single.sum(), n_met_sel=g.ok_sel.sum(), stages_gen=g.stages_gen.mean(),
                                far_single_over_alpha=g.far_single.mean(), far_sel_over_alpha=g.far_sel.mean(),
                                matchers=",".join(sorted(set("|".join(g.matcher).split("|")))), files=len(fs)))
    T = pd.DataFrame(out); T["family"] = np.where(T.dataset == "lfw_x_fing", "D4", T.splits)
    T["p_holm"] = np.nan
    for f, g in T.groupby("family"): T.loc[g.index, "p_holm"] = holm(g.p.values)
    T["source"] = np.where(T.splits == "original", "results/E3b/main_<subset>_s*.csv", "results/E3fresh/fresh_<subset>_s*.csv") + ", LR-P1-N2, calibration boot"
    T.to_csv(f"{OUT}/T_single_matcher.csv", index=False)
    print(T.drop(columns=["source"]).round(4).to_string())


def pad_frr():
    from analyze_rev import corrected_t
    out = []
    for ds in DSETS:
        d = pd.read_csv(f"{OUT}/spoof_sens_raw_{ds}.csv", float_precision="round_trip")
        assert d.groupby(["seed", "method"]).size().max() == 1 and d.seed.nunique() == 10
        P = d.pivot(index="seed", columns="method", values="frr_test_pad"); P0 = d.pivot(index="seed", columns="method", values="frr_test")
        A = d.pivot(index="seed", columns="method", values="acq_gen")
        for mth in P.columns:
            row = dict(dataset=ds, alpha=float(d.alpha.iloc[0]), method=mth, n=len(P), frr_test=P0[mth].mean(), frr_test_pad=P[mth].mean(), acq_gen=A[mth].mean())
            if mth != "LR-P1-N2":
                x = (P["LR-P1-N2"] - P[mth]).values; m, ci, p = corrected_t(x)
                x0 = (P0["LR-P1-N2"] - P0[mth]).values
                row.update(diff_pad=m, ci_lo=ci[0], ci_hi=ci[1], p=p, n_lower=int((x < 0).sum()), n_higher=int((x > 0).sum()),
                           diff_nopad=x0.mean(), n_lower_nopad=int((x0 < 0).sum()), n_higher_nopad=int((x0 > 0).sum()))
            out.append(row)
    T = pd.DataFrame(out)
    # BPCER above which the proposed design has the lower mean FRR than a method: linear interpolation of both mean FRRs between
    # BPCER 0 and 0.01 (the FRR with the detector is a polynomial in the BPCER; the interpolation is exact at both ends).
    # 0: lower already without the detector; NaN: not lower at any BPCER in (0, 0.01].
    T["breakeven_bpcer"] = np.nan
    for ds, g in T.groupby("dataset"):
        p = g[g.method == "LR-P1-N2"].iloc[0]
        for i, r in g[g.method != "LR-P1-N2"].iterrows():
            d0 = p.frr_test - r.frr_test; d1 = p.frr_test_pad - r.frr_test_pad
            T.loc[i, "breakeven_bpcer"] = 0.0 if (d0 <= 0 and d1 <= 0) else (BPCER_STORED * d0 / (d0 - d1) if (d0 > 0 and d1 < 0) else np.nan)
    T["source"] = "results/tables/spoof_sens_raw_<subset>.csv (spoof_sens.py; BPCER 0.01 per acquisition)"
    T.to_csv(f"{OUT}/T_pad_frr.csv", index=False)
    print(T.drop(columns=["source"]).round(4).to_string())


def matched_rows(ds, data=None, results=R, out=None, only=None):
    """Per split and requirement: every single matcher at matched FAR on the test half, and the stored single-stage
    design of the proposed method re-evaluated on the test half (must reproduce the stored test rates)."""
    from data import split_subjects, MATCHERS, data_file
    Z = np.load(data or data_file(ds)); rows = []; bad = []
    D = {k: Z[k] for k in ["row_subject", "col_subject", "genuine"] + ["S_" + m for m in MATCHERS[ds]]}   # read each array once
    for tag, pat, seeds in SPLITS(ds):
        for seed in seeds:
            if only is not None and seed not in only: continue
            e3 = pd.read_csv(f"{results}/" + pat.format(ds, seed))
            e3 = e3[(e3.calib == "boot") & (e3.feasible == True) & (e3.method == "LR-P1-N2") & (e3.n_stages == 1)]
            r_tr, c_tr, r_te, c_te = split_subjects(D["row_subject"], D["col_subject"], seed)
            Gt = D["genuine"][np.ix_(r_te, c_te)]
            for m in MATCHERS[ds]:
                S = D["S_" + m][np.ix_(r_te, c_te)]; gen = S[Gt]; imp = np.sort(S[~Gt])[::-1]
                for a, g in e3[e3.order == m].groupby("alpha"):
                    thr = json.loads(g.iloc[0].thr); thr = thr[0] if isinstance(thr, list) else thr
                    frr_dep = float((gen < thr).mean()); far_dep = float((imp >= thr).mean())
                    if abs(frr_dep - g.iloc[0].frr_test) > 1e-12 or abs(far_dep - g.iloc[0].far_test) > 1e-12: bad.append((ds, seed, m, a))
                    k = int(np.floor(a * len(imp) + 1e-9))                       # as matched() in matched_far.py, no earlier stage
                    t = -np.inf if k >= len(imp) else float(np.nextafter(imp[k], np.inf))
                    rows.append(dict(dataset=ds, splits=tag, seed=seed, alpha=a, matcher=m, frr_matched=float((gen < t).mean()),
                                     far_matched=float((imp >= t).mean()), frr_deployed=frr_dep, far_deployed=far_dep,
                                     frr_train=float(g.iloc[0].frr_train), n_gen=int(len(gen)), n_imp=int(len(imp))))
            print(ds, seed, flush=True)
    print("single-stage designs that do not reproduce their stored test rates:", len(bad), bad[:5])
    assert not bad, "test scores do not reproduce the stored results"
    T = pd.DataFrame(rows); T.to_csv(out or f"{OUT}/T_single_matched_rows_{ds}.csv", index=False)
    print(f"{len(T)} rows written")


def merge_matched():
    from analyze_rev import corrected_t
    fs = [f"{OUT}/T_single_matched_rows_{ds}.csv" for ds in DSETS]
    if not all(os.path.exists(f) for f in fs):
        print("T_single_matched.csv not written: per-subset rows missing for", [os.path.basename(f) for f in fs if not os.path.exists(f)]); return
    rows = pd.concat([pd.read_csv(f, float_precision="round_trip") for f in fs], ignore_index=True)
    sel = pd.concat([pd.read_csv(f"{OUT}/T_rev_matchedfar.csv").assign(splits="original"), pd.read_csv(f"{OUT}/T_fresh_matchedfar.csv").assign(splits="new")], ignore_index=True)
    sel = sel[sel.method == "LR-P1-N2"].set_index(["dataset", "seed", "alpha"])
    out = []
    for (ds, tag), g0 in rows.groupby(["dataset", "splits"], sort=False):
        per = []
        for (a, seed), g in g0.groupby(["alpha", "seed"]):
            t = g[np.isclose(g.frr_train, g.frr_train.min(), rtol=0, atol=1e-12)]      # tied best single matchers, as in (a)
            key = (ds, seed, a) if (ds, seed, a) in sel.index else [k for k in sel.index if k[0] == ds and k[1] == seed and np.isclose(k[2], a)][0]
            s_ = sel.loc[key]
            per.append(dict(alpha=a, seed=seed, single=t.frr_matched.mean(), far_single=t.far_matched.mean(), selm=s_.frr_matched, far_sel=s_.far_matched))
        S = pd.DataFrame(per)
        for a, g in S.groupby("alpha"):
            g = g.dropna(subset=["selm"]); d = (g.selm - g.single).values; m, ci, p = corrected_t(d)
            out.append(dict(splits=tag, dataset=ds, alpha=a, n=len(g), frr_single_matched=g.single.mean(), frr_sel_matched=g.selm.mean(),
                            reduction=1.0 - g.selm.mean() / g.single.mean(), diff=m, ci_lo=ci[0], ci_hi=ci[1], p=p,
                            n_lower=int((d < 0).sum()), n_higher=int((d > 0).sum()), n_equal=int((d == 0).sum()),
                            far_single_over_alpha=(g.far_single / a).mean(), far_sel_over_alpha=(g.far_sel / a).mean()))
    T = pd.DataFrame(out); T["family"] = np.where(T.dataset == "lfw_x_fing", "D4", T.splits); T["p_holm"] = np.nan
    for f, g in T.groupby("family"): T.loc[g.index, "p_holm"] = holm(g.p.values)
    T["source"] = "T_single_matched_rows_<subset>.csv (single matcher) and T_rev_matchedfar.csv / T_fresh_matchedfar.csv (selected design, LR-P1-N2)"
    T.to_csv(f"{OUT}/T_single_matched.csv", index=False)
    print(T.drop(columns=["source"]).round(4).to_string())


if __name__ == "__main__":
    A = sys.argv[1:]; opt = lambda k: A[A.index(k) + 1] if k in A else None
    if "--matched-rows" in A:
        sd = opt("--seeds")                                        # optional seed range lo-hi (to split a long run)
        only = None if sd is None else set(range(int(sd.split("-")[0]), int(sd.split("-")[1]) + 1))
        matched_rows(opt("--matched-rows"), opt("--data"), opt("--results") or R, opt("--out"), only)
    elif "--merge-matched" in A:
        merge_matched()
    else:
        single_matcher(); pad_frr(); merge_matched()
