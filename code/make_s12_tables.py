"""IJIS v25: bodies of Tables S33-S35 of Online Resource 1 (Sect. S12) from results/tables/*.csv (no manual transcription).
  tables/tab_s12_dep_body.tex   dependence between matchers (misspec_check.py)
  tables/tab_s12_mech_body.tex  partial artifacts on D1 (spoof_mechanism.py, T_spoof_sens.csv)
  tables/tab_s12_pad_body.tex   detector model (pad_sens.py)
Usage: PAPER=../paper_ijis python make_s12_tables.py"""
import os, numpy as np, pandas as pd

P = os.environ.get("PAPER", "../paper_ijis"); T = "../results/tables"
DS = {"fing_x_face": "D1", "fing_x_fing": "D2", "face_x_face": "D3", "lfw_x_fing": "D4"}
AL = {1e-2: "$10^{-2}$", 1e-3: "$10^{-3}$", 1e-4: "$10^{-4}$"}


def f(v, d=4): return "--" if pd.isna(v) else f"{v:.{d}f}"


def sg(v, d=4):
    """Signed number with math-mode signs, as in the other supplementary tables (v27)."""
    t = f"{abs(v):.{d}f}"
    return t if float(t) == 0 else ("$-$" if v < 0 else "$+$") + t


def dep():
    R = pd.read_csv(f"{T}/T_misspec_rows.csv"); R["ratio"] = R.frr_train / R.frr_prod.where(R.frr_prod > 0)
    C = pd.read_csv(f"{T}/T_misspec_check.csv"); lines = []
    for ds in ["fing_x_face", "fing_x_fing", "face_x_face", "lfw_x_fing"]:
        for a in sorted(R[R.dataset == ds].alpha.unique(), reverse=True):
            g = R[(R.dataset == ds) & np.isclose(R.alpha, a)]
            p, d = g[g.method == "LR-P1-N2"].set_index(["set", "seed"]), g[g.method == "S4-Direct"].set_index(["set", "seed"])
            k = p.index.intersection(d.index); p, d = p.loc[k], d.loc[k]
            dj, dp, dt = p.frr_train - d.frr_train, p.frr_prod - d.frr_prod, p.frr_test - d.frr_test
            c = C[(C.dataset == ds) & np.isclose(C.alpha, a)]
            chk = f"{c.flagged.iloc[0]:g} / {c.failed.iloc[0]:g}" if len(c) else "--"
            lines.append(f"{DS[ds]} & {AL[a]} & {len(k)} & {f(p.frr_train.mean())} & {f(p.frr_prod.mean())} & {f(p.ratio.median(), 2)} & "
                         f"{f(d.frr_train.mean())} & {f(d.frr_prod.mean())} & {f(d.ratio.median(), 2)} & {sg(dj.mean())} & {sg(dp.mean())} & "
                         f"{sg(dt.mean())} & {int((dj > 0).sum())} / {int((dp < 0).sum())} & {chk} \\\\")
    return "\n".join(lines) + "\n"


def mech():
    M = pd.read_csv(f"{T}/T_spoof_mechanism.csv").set_index("method"); S = pd.read_csv(f"{T}/T_spoof_sens.csv")
    S = S[S.dataset == "fing_x_face"].set_index("method"); lines = []
    for m, lab in [("LR-P1-N2", "Proposed"), ("S1-Marcialis", "Marcialis"), ("S2-Symmetric", "Symmetric"), ("S4-Direct", "Direct search")]:
        r = M.loc[m]; s = S.loc[m]
        lines.append(f"{lab} & {r.mean_stages:.2f} & {r.median_a_acc_nonfinal * 1e4:.1f} & {100 * r.share_zero_far_accept_nonfinal:.0f} & "
                     f"{r.median_a_rej_nonfinal:.2f} & {100 * r.mean_reach_imp_stage2:.0f} & {100 * r.mean_reach_imp_last_stage:.0f} & "
                     f"{r.median_a_acc_final * 1e4:.1f} & {s['strength_0.25_worst']:.3f} & {s['strength_0.5_worst']:.3f} & {s['strength_1_worst']:.3f} \\\\")
    return "\n".join(lines) + "\n"


def pad():
    X = pd.read_csv(f"{T}/T_pad_sens.csv"); lines = []
    for ds in ["fing_x_face", "fing_x_fing", "lfw_x_fing"]:
        g = X[X.dataset == ds]
        ks = [1.0] if ds == "fing_x_fing" else [0.5, 1.0, 2.0]
        for rho in [0.0, 0.5, 0.8]:
            for k in ks:
                h = g[np.isclose(g.rho, rho) & np.isclose(g.k, k)].set_index("method")
                b = [h.breakeven_bpcer.get(m, np.nan) for m in ["P0-Parallel", "P1-LLR", "P2-LogReg", "S3-SPRT"]]
                cell = lambda v: ("$>$0.05" if pd.isna(v) else ("0" if v == 0 else ("$<$0.0001" if v < 0.00005 else f"{v:.4f}")))
                kk = "--" if ds == "fing_x_fing" else f"{k:g}"
                p1 = h.frr_prop_b001.iloc[0]
                bf = min(h.loc[m].frr_meth_b001 for m in ["P0-Parallel", "P1-LLR", "P2-LogReg"])
                sp = cell(b[3])   # v27: D4 SPRT included (pad_sens.py reproduces the PC values of splits 4 and 7)
                lines.append(f"{DS[ds]} & {rho:g} & {kk} & {cell(b[0])} & {cell(b[1])} & {cell(b[2])} & {sp} & {p1:.4f} & {bf:.4f} \\\\")
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    for name, fn in [("tab_s12_dep_body", dep), ("tab_s12_mech_body", mech), ("tab_s12_pad_body", pad)]:
        open(f"{P}/tables/{name}.tex", "w").write(fn()); print(name)
