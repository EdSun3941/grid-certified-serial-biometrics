"""IJIS v26 (deep-audit review, Major Comment 4): aggregation of the single-trait presentation-attack exposure over
tied orders.  spoof_trait.py and spoof_sens.py (up to v25) averaged each trait's acceptance rate over the tied orders
that acquire the trait and then took the largest / mean over the traits.  The tie-averaged quantity of the paper is
the expected exposure of the deployed design when one tied order is drawn at random, so the largest / mean over the
traits must be taken for each tied order first and then averaged over the orders.  The two agree when there is one
order (always the case for the parallel rules) and differ only for serial methods with several tied orders.

This script recomputes, for every serial method, split and dataset whose selected design at alpha = 1e-3 has more
than one tied order, the per-order, per-trait acceptance rates under every attack model of spoof_sens.py (same
designs, splits, spoofed comparisons, PAD model), checks that the old aggregation of these per-order rates reproduces
the stored per-split values of spoof_sens_raw_<ds>.csv, and writes the corrected aggregation.

D4 (lfw_x_fing), SPRT, splits 4 and 7: the stored values come from the PC that computed the D4 thresholds of splits
2-9 (results/D4_spoof_provenance.csv).  The SPRT accept bound lies on a plateau of the histogram LLR, and a local
evaluation with the exact comparison accepts fewer face artifacts (Table 8 face rate 0.81 / 0.90 against 0.98).
Treating a cumulative LLR within 1e-9 (relative) of a bound as on the bound reproduces every stored per-split value of
these two splits (worst and mean of all nine attack models, to 1e-12), so the per-order rates of these two splits are
computed with this tolerance (TIE_TOL); every other combination uses the exact comparison of spoof_sens.py.

Outputs: results/tables/spoof_order_raw_<ds>.csv (per order and trait), results/tables/T_spoof_tieorder_check.csv,
results/tables/T_rev_spoof_trait.csv and T_spoof_sens.csv rewritten with the corrected aggregation (the v25 files are
kept as *_v25.csv), results/tables/spoof_sens_raw_<ds>.csv and spoof_trait_raw_<ds>.csv likewise (v25 kept).
Usage: python spoof_tieorder.py [--aggregate-only] [dataset ...]"""
import json, sys, os, glob, shutil, numpy as np, pandas as pd
from experiment_core import make_blocks
from serial_design import llr_function
from data import MATCHERS, data_file
from spoof_trait import TRAITS, ALPHA
from spoof_sens import paths, first_use, LAMS, SHIFTS, APCERS, BPCER, TIE_TOL, paths_tol

T = "../results/tables"
SERIAL = ["LR-P1-N2", "S1-Marcialis", "S2-Symmetric", "S3-SPRT", "S4-Direct"]
DSS = ["fing_x_face", "fing_x_fing", "face_x_face", "lfw_x_fing"]
MODELS = [("strength", l) for l in LAMS] + [("shift", d) for d in SHIFTS]
# TIE_TOL and paths_tol are defined in spoof_sens.py (v27) and re-exported here


def selection(ds):
    D4 = ds == "lfw_x_fing"
    sel = pd.read_csv(f"{T}/T_fresh_selected.csv" if D4 else f"{T}/T_rev_selected.csv")
    if D4: sel = sel[sel.calib == "boot"]
    return sel[(sel.dataset == ds) & np.isclose(sel.alpha, ALPHA)]


def run(ds):
    M = MATCHERS[ds]; TR = TRAITS[ds]; D4 = ds == "lfw_x_fing"
    sel = selection(ds); rows = []; D = None
    for seed in range(10):
        todo = [m for m in SERIAL if len(sel[(sel.seed == seed) & (sel.method == m)])
                and len(sel[(sel.seed == seed) & (sel.method == m)].orders.iloc[0].split("|")) > 1]
        if not todo: continue
        if D is None: D = dict(np.load(data_file(ds)))
        e3 = pd.read_csv(f"../results/E3fresh/fresh_{ds}_s{seed}.csv") if D4 else pd.read_csv(f"../results/E3b/main_{ds}_s{seed}.csv")
        if D4: e3 = e3[e3.calib == "boot"]
        e3 = e3[(e3.feasible == True) & np.isclose(e3.alpha, ALPHA)]
        tr, te = make_blocks(D, M, seed); G, Gt = tr["_G"], te["_G"]; I = ~Gt
        rng = np.random.default_rng(2026 + seed)                         # identical to spoof_trait.py / spoof_sens.py
        idx = rng.integers(0, int(Gt.sum()), size=Gt.shape)
        gen_draw = {m: te[m][0][Gt][idx] for m in M}
        sdg = {m: float(tr[m][0][G].std()) for m in M}
        llr = {m: llr_function(tr[m][0][G], tr[m][0][~G]) for m in M}

        def attacked(trait, model, par):
            out = {}
            for m in M:
                if m not in TR[trait]: out[m] = te[m][0]; continue
                out[m] = (1.0 - par) * te[m][0] + par * gen_draw[m] if model == "strength" else gen_draw[m] + par * sdg[m]
            return out
        for meth in todo:
            orders = sel[(sel.seed == seed) & (sel.method == meth)].orders.iloc[0].split("|")
            for order in orders:
                r = e3[(e3.method == meth) & (e3.order == order)].iloc[0]
                chain = order.split(">"); thr = [tuple(x) if isinstance(x, list) else x for x in json.loads(r.thr)]

                def decide(sc):
                    xs = [sc[m] for m in chain]
                    if meth == "S3-SPRT":
                        c = 0; cum = []
                        for m, x in zip(chain, xs): c = c + llr[m](x); cum.append(c)
                        xs = cum
                    tol = TIE_TOL.get((ds, meth, seed))
                    return paths(xs, thr) if tol is None else paths_tol(xs, thr, tol)
                fu = {t: first_use(chain, TR[t]) for t in TR}
                for t in TR:
                    if not any(m in chain for m in TR[t]): continue
                    row = {"dataset": ds, "seed": seed, "method": meth, "order": order, "n_orders": len(orders), "trait": t}
                    for mo, p in MODELS:
                        acc, used = decide(attacked(t, mo, p))
                        row[f"{mo}_{p:g}"] = float(acc[I].mean())
                        if mo == "strength" and p == 1.0:
                            met = used >= fu[t]
                            nb = sum((used >= fu[u]).astype(np.int16) for u in TR if u != t)
                            for a in APCERS:
                                row[f"pad_{a:g}"] = float((acc * np.where(met, a, 1.0) * (1.0 - BPCER) ** nb)[I].mean())
                    rows.append(row)
        print(ds, seed, todo, flush=True)
    return pd.DataFrame(rows)


COLS = [f"{mo}_{p:g}" for mo, p in MODELS] + [f"pad_{a:g}" for a in APCERS]


def aggregate():
    raw = pd.concat([pd.read_csv(f"{T}/spoof_order_raw_{ds}.csv", float_precision="round_trip") for ds in DSS], ignore_index=True)
    for f in ["T_rev_spoof_trait.csv", "T_spoof_sens.csv"] + [f"spoof_sens_raw_{d}.csv" for d in DSS] + [f"spoof_trait_raw_{d}.csv" for d in DSS]:
        if not os.path.exists(f"{T}/{f[:-4]}_v25.csv"): shutil.copy(f"{T}/{f}", f"{T}/{f[:-4]}_v25.csv")
    checks = []
    for ds in DSS:
        sens = pd.read_csv(f"{T}/spoof_sens_raw_{ds}_v25.csv", float_precision="round_trip"); trait = pd.read_csv(f"{T}/spoof_trait_raw_{ds}_v25.csv", float_precision="round_trip")
        # the perfect spoof of spoof_sens.py (lambda = 1) is the Table 8 analysis of spoof_trait.py
        mt = trait.merge(sens, on=["dataset", "seed", "method"])
        assert np.allclose(mt.spoof_trait_max, mt.strength_1_worst, rtol=0, atol=1e-12) and np.allclose(mt.spoof_trait_mean, mt.strength_1_mean, rtol=0, atol=1e-12), ds
        for (seed, meth), g in raw[raw.dataset == ds].groupby(["seed", "method"]):
            si = sens.index[(sens.seed == seed) & (sens.method == meth)][0]; ti = trait.index[(trait.seed == seed) & (trait.method == meth)][0]
            assert g.order.nunique() == sens.at[si, "n_orders"] > 1
            same = g.groupby("order").trait.apply(lambda x: tuple(sorted(x))).nunique() == 1
            for c in COLS:
                pt = g.groupby("trait")[c].mean(); bo = g.groupby("order")[c]
                ow, om = sens.at[si, f"{c}_worst"], sens.at[si, f"{c}_mean"]
                assert abs(pt.max() - ow) <= 1e-12 and abs(pt.mean() - om) <= 1e-12, (ds, seed, meth, c)   # v25 reproduced
                nw, nm = float(bo.max().mean()), float(bo.mean().mean())
                checks.append({"dataset": ds, "seed": seed, "method": meth, "model": c, "n_orders": g.order.nunique(),
                               "same_trait_sets": same, "tie_tol": TIE_TOL.get((ds, meth, seed), 0.0),
                               "worst_v25": ow, "worst_v26": nw, "mean_v25": om, "mean_v26": nm})
                sens.at[si, f"{c}_worst"] = nw; sens.at[si, f"{c}_mean"] = nm
                if c == "strength_1": trait.at[ti, "spoof_trait_max"] = nw; trait.at[ti, "spoof_trait_mean"] = nm
        sens.to_csv(f"{T}/spoof_sens_raw_{ds}.csv", index=False); trait.to_csv(f"{T}/spoof_trait_raw_{ds}.csv", index=False)
    ck = pd.DataFrame(checks)
    # Jensen: with the same traits in every tied order the mean of the maxima is at least the maximum of the means and
    # the mean is unchanged; with different trait sets the v25 per-trait average skipped the orders without the trait
    sm = ck[ck.same_trait_sets]
    assert (sm.worst_v26 >= sm.worst_v25 - 1e-12).all() and np.allclose(sm.mean_v26, sm.mean_v25, rtol=0, atol=1e-12)
    ck.to_csv(f"{T}/T_spoof_tieorder_check.csv", index=False)
    # aggregated tables, exactly as in spoof_trait.py and spoof_sens.py
    A = pd.concat([pd.read_csv(f"{T}/spoof_trait_raw_{ds}.csv", float_precision="round_trip") for ds in sorted(DSS)], ignore_index=True)
    agg = A.groupby(["dataset", "method"]).agg(spoof_trait_max=("spoof_trait_max", "mean"), spoof_trait_mean=("spoof_trait_mean", "mean"),
                                               n=("seed", "size")).reset_index()
    old = pd.read_csv(f"{T}/T_rev_spoof_trait_v25.csv", float_precision="round_trip"); assert list(old.dataset) == list(agg.dataset) and list(old.method) == list(agg.method)
    agg["source"] = old.source + "; v26: largest / mean over the traits per tied order, then averaged (spoof_tieorder.py)"
    agg.to_csv(f"{T}/T_rev_spoof_trait.csv", index=False)
    S = pd.concat([pd.read_csv(f"{T}/spoof_sens_raw_{ds}.csv", float_precision="round_trip") for ds in sorted(DSS)], ignore_index=True)
    val = [c for c in S.columns if c.endswith("_worst") or c.endswith("_mean") or c in ("frr_test", "frr_test_pad", "acq_gen", "acq_imp")]
    ag2 = S.groupby(["dataset", "method"])[val].mean().reset_index(); ag2["n"] = S.groupby(["dataset", "method"]).size().values
    old2 = pd.read_csv(f"{T}/T_spoof_sens_v25.csv", float_precision="round_trip")
    for c in ["frr_test", "frr_test_pad", "acq_gen", "acq_imp"]: assert np.allclose(old2[c], ag2[c], rtol=0, atol=1e-12)
    ag2["source"] = old2.source + "; v26: per tied order, then averaged (spoof_tieorder.py)"
    ag2.to_csv(f"{T}/T_spoof_sens.csv", index=False)
    return ck, agg, ag2


if __name__ == "__main__":
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if "--aggregate-only" not in sys.argv:
        for ds in args or DSS:
            run(ds).to_csv(f"{T}/spoof_order_raw_{ds}.csv", index=False)
    ck, agg, ag2 = aggregate()
    pd.set_option("display.width", 250)
    print(ck.groupby(["dataset", "method"])[["worst_v25", "worst_v26", "mean_v25", "mean_v26"]].mean().round(4).to_string())
    print(agg.round(3).to_string())
