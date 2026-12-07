"""Quantitative check of the constant-product model FAR x FRR = C of the earlier GP design (Lin et al., IEEE TDSC 2026)
on the score sets of this study.  That paper named "a more rigorous, quantitative validation of the FAR x FRR ~ constant
property across diverse, large-scale datasets" as future work; this script provides it for D1-D4.

For every matcher, on all subjects (as Table 3 of the paper) and on the ten training halves (seeds 0-9):
  * the operating staircase R(a) = min{FRR(t): FAR(t) <= a} and its corner points (data.staircase_points);
  * the two constants of the earlier design: EER^2 and the largest product a*r (over the corner points and over the
    sampled operating points);
  * R(a) and the product a*R(a) at a = 1e-1, 1e-2, 1e-3, 1e-4;
  * over the FAR range [1e-4, 1e-1]: the ratio of the largest to the smallest corner product, and the least-squares slope
    of log10 R(a) on log10 a over a grid of 20 points per decade (a constant product means a slope of -1);
  * the factor by which the hyperbola C/a (C = largest corner product, capped at one) overstates R(a) at a = 1e-3, 1e-4.

Only NumPy is needed, so that a subset can be processed where the large score file is stored:
    python hyp_product_check.py --ds fing_x_fing --data <folder with bssr1_fing_x_fing.npz> --out part_fing_x_fing.csv
    python hyp_product_check.py --merge part_*.csv        ->  ../results/tables/T_hyp_product.csv
Without arguments, all four subsets are read through data.data_file() and the table is written directly."""
import os, sys, csv, glob, argparse
import numpy as np

MATCHERS = {"fing_x_face": ["face_C", "face_G", "li_V", "ri_V"], "fing_x_fing": ["li_V", "ri_V"],
            "face_x_face": ["face_C", "face_G"], "lfw_x_fing": ["face_S", "li_V", "ri_V"]}
A_POINTS = [1e-1, 1e-2, 1e-3, 1e-4]
A_LO, A_HI = 1e-4, 1e-1
GRID = np.logspace(np.log10(A_LO), np.log10(A_HI), 61)          # 20 points per decade

def roc(gen, imp):                                               # as data.roc
    t = np.unique(np.concatenate([gen, imp])); t = np.append(t, np.inf)
    imp_s, gen_s = np.sort(imp), np.sort(gen)
    far = 1.0 - np.searchsorted(imp_s, t, side="left") / len(imp_s)
    frr = np.searchsorted(gen_s, t, side="left") / len(gen_s)
    return t, far, frr

def levels(far, frr):                                            # distinct FAR levels x_k (ascending) and y_k = R(x_k), as data.staircase_points
    o = np.lexsort((frr, far)); x, y = far[o], frr[o]
    ux, idx = np.unique(x, return_index=True)
    return ux, np.minimum.reduceat(y, idx)

def split_subjects(row_subject, col_subject, seed, train_frac=0.5):   # as data.split_subjects
    subj = np.unique(col_subject); rng = np.random.default_rng(seed); perm = rng.permutation(len(subj))
    tr = set(subj[perm[:int(round(train_frac * len(subj)))]].tolist())
    r_tr = np.array([s in tr for s in row_subject]); c_tr = np.array([s in tr for s in col_subject])
    return np.where(r_tr)[0], np.where(c_tr)[0]

def stats(gen, imp):
    t, far, frr = roc(gen, imp); x, y = levels(far, frr)
    e = int(np.argmin(np.abs(far - frr))); eer = float((far[e] + frr[e]) / 2)
    xc, yc = x[1:], y[:-1]; m = (xc > 0) & (yc > 0); xc, yc = xc[m], yc[m]            # corner points (x_{k+1}, y_k)
    ms = (x > 0) & (y > 0)
    R = lambda a: float(y[np.searchsorted(x, a, side="right") - 1])                    # R(a): level of the largest x_k <= a
    out = {"n_genuine": len(gen), "n_impostor": len(imp), "eer": eer, "eer2": eer ** 2,
           "c_corner": float(np.max(xc * yc)), "c_sample": float(np.max(x[ms] * y[ms]))}
    for a in A_POINTS:
        out[f"R_{a:g}"] = R(a); out[f"prod_{a:g}"] = a * R(a)
    r = (xc >= A_LO) & (xc <= A_HI); p = xc[r] * yc[r]
    out["n_corners_range"] = int(r.sum()); out["prod_min"] = float(p.min()); out["prod_max"] = float(p.max()); out["prod_ratio"] = float(p.max() / p.min())
    Rg = np.array([R(a) for a in GRID]); g = Rg > 0
    out["slope"] = float(np.polyfit(np.log10(GRID[g]), np.log10(Rg[g]), 1)[0]); out["n_grid"] = int(g.sum())
    for a in (1e-3, 1e-4):
        out[f"hyp_over_{a:g}"] = float(min(1.0, out["c_corner"] / a) / R(a)) if R(a) > 0 else float("nan")
    return out

def run(ds, folder):
    path = None
    for name in (f"bssr1_{ds}.npz", f"{ds}.npz"):
        if os.path.exists(os.path.join(folder, name)): path = os.path.join(folder, name)
    if path is None: raise FileNotFoundError(f"{ds}: score file not found in {folder}")
    D = np.load(path, allow_pickle=False); G = D["genuine"]; rs, cs = D["row_subject"], D["col_subject"]
    splits = [split_subjects(rs, cs, seed) for seed in range(10)]
    rows = []
    for mname in MATCHERS[ds]:
        S = D[f"S_{mname}"]
        rows.append(dict(dataset=ds, matcher=mname, scope="all", seed=-1, **stats(S[G], S[~G])))
        for seed, (r_tr, c_tr) in enumerate(splits):
            Sb = S[np.ix_(r_tr, c_tr)]; Gb = G[np.ix_(r_tr, c_tr)]
            rows.append(dict(dataset=ds, matcher=mname, scope="train", seed=seed, **stats(Sb[Gb], Sb[~Gb])))
        print(ds, mname, "done", flush=True)
    return rows

def write(rows, out):
    keys = list(rows[0].keys())
    with open(out, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys); w.writeheader(); w.writerows(rows)

if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--ds"); ap.add_argument("--data"); ap.add_argument("--out"); ap.add_argument("--merge", nargs="*")
    a = ap.parse_args()
    OUT = "../results/tables/T_hyp_product.csv"; SRC = "hyp_product_check.py (processed score files; all subjects and training halves of seeds 0-9)"
    if a.merge is not None:
        rows = []
        for p in sorted(sum([glob.glob(g) for g in a.merge], [])):
            rows += list(csv.DictReader(open(p)))
        order = {d: i for i, d in enumerate(["fing_x_face", "fing_x_fing", "face_x_face", "lfw_x_fing"])}
        rows.sort(key=lambda r: (order[r["dataset"]], MATCHERS[r["dataset"]].index(r["matcher"]), r["scope"] != "all", int(r["seed"])))
        for r in rows: r["source"] = SRC
        write(rows, OUT); print("written", OUT, len(rows), "rows")
    elif a.ds:
        write(run(a.ds, a.data), a.out); print("written", a.out)
    else:
        from data import data_file
        rows = []
        for ds in MATCHERS: rows += run(ds, os.path.dirname(data_file(ds)))
        for r in rows: r["source"] = SRC
        write(rows, OUT); print("written", OUT, len(rows), "rows")
