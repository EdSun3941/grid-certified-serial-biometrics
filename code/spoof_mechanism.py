"""IJIS v25 (pre-submission review, major comment 5b): why the proposed designs on D1 accept more partial artifacts than
the other decision-level serial rules.  For the designs selected at alpha = 1e-3 on the original splits (the designs of
Table 8 and Table S24; E3b, T_rev_selected, tie-averaged), the training stage FAR at the accept and at the reject
threshold of every stage is computed from the stored thresholds, together with the share of impostor claims that reach
each stage (training half).  A partial artifact of a trait can only be accepted at a stage that uses that trait, so the
exposure grows with the number of impostor claims passed on to such stages and with the stage FAR of their accept
thresholds.
Output: results/tables/T_spoof_mechanism.csv (per method: medians over the stages and splits) and
        results/tables/T_spoof_mechanism_rows.csv (one row per split, method, order and stage)."""
import json, numpy as np, pandas as pd
from experiment_core import make_blocks
from serial_design import rates_at
from data import MATCHERS, data_file

DS, ALPHA = "fing_x_face", 1e-3
METHODS = ["LR-P1-N2", "S1-Marcialis", "S2-Symmetric", "S4-Direct"]
OUT = "../results/tables"


def main():
    M = MATCHERS[DS]; D = dict(np.load(data_file(DS))); sel = pd.read_csv(f"{OUT}/T_rev_selected.csv")
    rows = []
    for seed in range(10):
        des = pd.read_csv(f"../results/E3b/main_{DS}_s{seed}.csv"); tr, _ = make_blocks(D, M, seed); G = tr["_G"]
        for meth in METHODS:
            s = sel[(sel.dataset == DS) & (sel.seed == seed) & np.isclose(sel.alpha, ALPHA) & (sel.method == meth)]
            orders = s.orders.iloc[0].split("|")
            for order in orders:
                r = des[(des.method == meth) & (des.order == order) & np.isclose(des.alpha, ALPHA) & (des.feasible == True)].iloc[0]
                thr = [tuple(x) if isinstance(x, list) else x for x in json.loads(r.thr)]
                chain = order.split(">"); reach = np.ones(int((~G).sum()), bool)    # impostor claims still undecided
                for k, m in enumerate(chain):
                    sc = tr[m][0]; imp = np.sort(sc[~G]); gen = np.sort(sc[G]); x = sc[~G]
                    last = k == len(chain) - 1
                    ta, trj = (thr[k], -np.inf) if last else thr[k]
                    a_acc, r_acc = rates_at(gen, imp, ta); a_rej, r_rej = rates_at(gen, imp, trj)
                    rows.append(dict(seed=seed, method=meth, order=order, w=1.0 / len(orders), stage=k + 1, n_stages=len(chain),
                                     matcher=m, last=last, reach_imp=float(reach.mean()), a_acc=a_acc, a_rej=a_rej,
                                     r_acc=r_acc, r_rej=r_rej, zero_far_accept=bool(ta > imp[-1])))
                    if not last: reach &= ~((x >= ta) | (x < trj))
        print(seed, flush=True)
    R = pd.DataFrame(rows); R.to_csv(f"{OUT}/T_spoof_mechanism_rows.csv", index=False)
    out = []
    for meth, g in R.groupby("method"):
        nl = g[~g["last"]]
        wm = lambda v, w: float(np.sum(v * w) / np.sum(w))
        out.append(dict(method=meth, mean_stages=wm(g.groupby(["seed", "order"]).n_stages.first().values,
                                                    g.groupby(["seed", "order"]).w.first().values),
                        median_a_acc_nonfinal=float(nl.a_acc.median()), median_a_rej_nonfinal=float(nl.a_rej.median()),
                        share_zero_far_accept_nonfinal=wm(nl.zero_far_accept.astype(float).values, nl.w.values),
                        n_nonfinal_stages=int(len(nl)),
                        median_a_acc_final=float(g[g["last"]].a_acc.median()),
                        mean_reach_imp_last_stage=wm(g[g["last"]].reach_imp.values, g[g["last"]].w.values),
                        mean_reach_imp_stage2=wm(g[g.stage == 2].reach_imp.values, g[g.stage == 2].w.values) if (g.stage == 2).any() else np.nan))
    T = pd.DataFrame(out); T["source"] = "spoof_mechanism.py: D1, alpha=1e-3, selected designs of the original splits (E3b), training half"
    T.to_csv(f"{OUT}/T_spoof_mechanism.csv", index=False)
    pd.set_option("display.width", 250); print(T.drop(columns=["source"]).round(5).to_string())


if __name__ == "__main__":
    main()
