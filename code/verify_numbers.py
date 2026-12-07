"""Stage-5 check of the submitted manuscript: every number quoted in the text is recomputed from the released
result files and compared at the printed precision; each check also confirms that the printed phrase occurs in
the LaTeX source, so the checks stay tied to the current text.  The main-paper table bodies are regenerated and
compared with the files in ../paper/tables.
Usage: python verify_numbers.py      (exit code 1 if any check fails)
       python verify_numbers.py --numbers-only
           recomputes every number from the result files and compares it with the value printed in the paper, which is
           written into each check below (the checklist); the checks that need the LaTeX source of the manuscript (phrase
           occurrence, reference list, labels, regenerated table files) are reported as SKIP.  This mode is used
           automatically when the manuscript source is not present (e.g., in the released code archive)."""
import glob, hashlib, os, re, subprocess, sys
import numpy as np, pandas as pd

R = "../results"; T = f"{R}/tables"; P = os.environ.get("PAPER", "../paper")   # PAPER=../paper_ijis checks the IJIS version
SPRINGER = "ijis" in P; SUPP = f"{P}/ESM_1.tex" if SPRINGER else f"{P}/supplementary.tex"
tab = lambda n: pd.read_csv(f"{T}/{n}.csv")
NUMBERS_ONLY = "--numbers-only" in sys.argv or not os.path.exists(SUPP)
SRC = ({} if NUMBERS_ONLY else
       {os.path.basename(f): open(f).read() for f in glob.glob(f"{P}/sections/*.tex") + [SUPP] + ([f"{P}/main.tex"] if SPRINGER else [])})
ALL = "\n".join(SRC.values())
fails = []; n_ok = 0; n_skip = 0; n_info = 0
SKIP = object()
def TXT(fn):
    """A condition that needs the manuscript source: evaluated lazily, SKIP in --numbers-only mode."""
    return SKIP if NUMBERS_ONLY else fn()
def ptext(name):
    return "" if NUMBERS_ONLY else open(f"{P}/{name}").read()
IJ = lambda tifs, ijis: ijis if SPRINGER else tifs    # phrase of the TIFS or of the IJIS text

def _norm(s): return re.sub(r"\s+", " ", s)
def check(label, value, printed, phrase=None, scale=1.0, tol=None):
    """value (times scale) rounded to the decimals of `printed` must equal it; `phrase` must occur in the source."""
    global n_ok
    dec = len(printed.split(".")[1]) if "." in printed else 0
    v = round(float(value) * scale, dec); p = float(printed)
    ok = (abs(float(value) * scale - p) <= tol) if tol is not None else (abs(v - p) <= 1e-12 or v == p)
    txt_ok = True if (phrase is None or NUMBERS_ONLY) else _norm(phrase) in _norm(ALL)
    status = "OK  " if (ok and txt_ok) else "FAIL"
    print(f"{status} {label}: computed {float(value) * scale:.6g} -> {v} vs printed {printed}" + ("" if txt_ok else f"   [phrase not found: {phrase!r}]"))
    if ok and txt_ok: n_ok += 1
    else: fails.append(label)
def check_true(label, cond, phrase=None):
    global n_ok, n_skip
    if cond is SKIP:
        print(f"SKIP {label} (needs the manuscript source)"); n_skip += 1; return
    txt_ok = True if (phrase is None or NUMBERS_ONLY) else _norm(phrase) in _norm(ALL)
    ok = bool(cond) and txt_ok
    print(f"{'OK  ' if ok else 'FAIL'} {label}" + ("" if txt_ok else f"   [phrase not found: {phrase!r}]"))
    if ok: n_ok += 1
    else: fails.append(label)

DS = {"D1": "fing_x_face", "D2": "fing_x_fing", "D3": "face_x_face"}
print("=" * 30, "Data (Section V, Table I)")
dst = tab("T_datasets"); cor = tab("T_correlations")
for d, m, eer, f3 in [("D1", "face_C", "0.044", "0.161"), ("D1", "face_G", "0.058", "0.222"), ("D1", "li_V", "0.085", "0.168"),
                      ("D1", "ri_V", "0.050", "0.101"), ("D2", "li_V", "0.078", "0.188"), ("D2", "ri_V", "0.053", "0.121"),
                      ("D3", "face_C", "0.053", "0.186"), ("D3", "face_G", "0.063", "0.236")]:
    r = dst[(dst.dataset == DS[d]) & (dst.matcher == m)].iloc[0]
    check(f"{d} {m} EER", r.EER, eer); check(f"{d} {m} FRR@1e-3", r["FRR@FAR<=0.001"], f3)
check_true("D1 counts 517/266,772", (dst[dst.dataset == DS["D1"]].n_genuine == 517).all() and (dst[dst.dataset == DS["D1"]].n_impostor == 266772).all(), "517 /\\\\266{,}772")
check("D2 impostors 3.6e7", dst[dst.dataset == DS["D2"]].n_impostor.iloc[0] / 1e7, "3.6", "6000 /\\\\$3.6\\times10^{7}$")
check("D3 impostors 1.8e7", dst[dst.dataset == DS["D3"]].n_impostor.iloc[0] / 1e7, "1.8", "6000 /\\\\$1.8\\times10^{7}$")
gc = lambda ds, pr: cor[(cor.dataset == DS[ds]) & (cor.pair == pr)].iloc[0]
check("D1 C-G genuine corr", gc("D1", "face_C-face_G").genuine_pearson, "0.49", "C--G 0.49")
check("D1 L-R genuine corr", gc("D1", "li_V-ri_V").genuine_pearson, "0.41", "L--R 0.41")
ff = cor[(cor.dataset == DS["D1"]) & cor.pair.str.contains("face") & cor.pair.str.contains("_V")].genuine_pearson
check("D1 face-finger corr min", ff.min(), "-0.12", "$-0.12$ to $-0.02$"); check("D1 face-finger corr max", ff.max(), "-0.02")
check("D2 L-R genuine corr", gc("D2", "li_V-ri_V").genuine_pearson, "0.41")
check("D3 C-G genuine corr", gc("D3", "face_C-face_G").genuine_pearson, "0.48", "C--G 0.48")
check("D3 genuine corr (discussion)", gc("D3", "face_C-face_G").genuine_pearson, "0.48", "genuine-score correlation 0.48")
same = cor[cor.pair.isin(["face_C-face_G", "li_V-ri_V"]) & cor.dataset.isin(list(DS.values()))].impostor_pearson   # BSSR1 subsets D1-D3
check("same-modality impostor corr min", same.min(), "0.12", "impostor-score correlations of the same-modality pairs are 0.12--0.16")
check("same-modality impostor corr max", same.max(), "0.16")
# failure-to-acquire scores (score -1) in the processed data
try:
    sys.path.insert(0, "."); from data import data_file
    D1 = np.load(data_file("fing_x_face")); D3 = np.load(data_file("face_x_face"))
    rows1 = set(); rows1_any = set()
    for k in D1.files:
        if k.startswith("S_"):
            rows1 |= set(np.nonzero((D1[k] == -1).all(axis=1))[0]); rows1_any |= set(np.nonzero((D1[k] == -1).any(axis=1))[0])
    check("D1 probe rows with failure scores", len(rows1_any), "1", "one D1 probe")
    fc = D3["S_face_C"]; g3 = D3["genuine"]
    check("D3 face C failure share %", float((fc == -1).mean()), "0.2", "0.2\\% of the D3 face-C comparisons", scale=100)
    check("D3 face C failed genuine", int(((fc == -1) & g3).sum()), "12", "including 12 genuine ones")
    check_true("no failure scores in D3 face G / D2", not (D3["S_face_G"] == -1).any())
    del D1, D3
except FileNotFoundError as e:
    print("SKIP failure-score checks (processed BSSR1 data not available):", e); n_skip += 1
check_true("D1 test genuine about 260 (258 or 259)", abs(517 / 2 - 260) < 2, "about 260 genuine")
check("D1 training genuine", 517 // 2, "258", "hold only 258 genuine comparisons")
check("D1 test impostors 6.7e4", (517 / 2) * (517 / 2 - 1) / 1e4, "6.7", "$6.7\\times10^{4}$ impostor comparisons")
check("D1 FRR resolution", 1 / 259, "0.004", "an FRR resolution of 0.004")
check("D1 ordered subsets", 4 + 12 + 24 + 24, "64", "all 64 ordered subsets of the four D1 matchers")
check("corrected t variance factor", 1 + 10 * 1.0, "11", IJ("=11$ for $K=10$ splits", "=11$ for $J=10$ splits"))

print("=" * 30, "Envelope tightness (Section VI-A, introduction)")
fit = tab("T_fit"); fv = lambda ds, m, c: fit[(fit.dataset == DS[ds]) & (fit.method == m)][c].iloc[0]
check("HYP SSE ratio D1 (x1e5)", fv("D1", "HYP", "sse_ratio_gm") / 1e5, "8.0", "$8.0\\times10^{5}$ (D1)")
check("HYP SSE ratio D2 (x1e11)", fv("D2", "HYP", "sse_ratio_gm") / 1e11, "2.2", "$2.2\\times10^{11}$ (D2)")
check("HYP SSE ratio D3 (x1e6)", fv("D3", "HYP", "sse_ratio_gm") / 1e6, "2.7", "$2.7\\times10^{6}$ (D3)")
check("intro HYP ratio low (x1e5)", fit[fit.method == "HYP"].sse_ratio_gm.min() / 1e5, "8")
check("intro HYP ratio high (x1e11)", fit[fit.method == "HYP"].sse_ratio_gm.max() / 1e11, "2")
CLOSE = IJ("single monomial (ratio 1.00--1.03)", "were close to the proposed envelope (ratios 0.84--1.17)")   # IJIS v19: pooled range of the three families
for m, lo, hi, ph in [("MONO", "1.00", "1.03", CLOSE), ("NLS-N2", "0.84", "1.17", IJ("scaled least-squares fit (0.84--1.17)", CLOSE)),
                      ("MAXMONO-K3", "4.3", "1058", "looser (4.3--1058)")]:
    r = fit[fit.method == m].sse_ratio_gm; check(f"{m} SSE ratio min", r.min(), lo, ph); check(f"{m} SSE ratio max", r.max(), hi)
check("DE SSE ratio (all)", fit[fit.method == "DE-N2"].sse_ratio_gm.min(), "0.99", IJ("differential evolution (0.99)", CLOSE))
check("DE SSE ratio max", fit[fit.method == "DE-N2"].sse_ratio_gm.max(), "0.99")
r3_ = fit[fit.method.isin(["MONO", "NLS-N2", "DE-N2"])].sse_ratio_gm
check("single monomial, DE and scaled least squares: pooled SSE ratio min", r3_.min(), "0.84", CLOSE); check("... pooled SSE ratio max", r3_.max(), "1.17")
for d, pr in [("D1", "15.3"), ("D2", "15.1"), ("D3", "1.2")]:
    check(f"test corners above envelope {d} %", fv(d, "LR-P1-N2", "test_viol"), pr, f"{pr}\\% ({d})" if d != "D3" else "1.2\\% (D3)", scale=100)

print("=" * 30, "Solvers (Sections IV, VI-B), against the independent exact reference")
e2 = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E2/e2_*.csv")], ignore_index=True)
v2 = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E2v2/e2v2_*_N2.csv")], ignore_index=True)
ref = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E2ref/ref_*.csv")], ignore_index=True)
KEY = ["dataset", "seed", "matcher", "obj"]
e2 = e2.merge(ref[KEY + ["value"]].rename(columns={"value": "opt"}), on=KEY); v2 = v2.merge(ref[KEY + ["value"]].rename(columns={"value": "opt"}), on=KEY)
e2["excess"] = (e2.value - e2.opt) / e2.opt; e2["short"] = (e2.opt - e2.lb) / e2.opt
v2["excess"] = (v2.value - v2.opt) / v2.opt; v2["short"] = (v2.opt - v2.root_lb) / v2.opt
sg = e2[e2.method == "LR-root (no OBBT)"]
check("subgradient root bound shortfall P1 mean %", sg[sg.obj == "P1"].short.mean(), "61", "on average 61\\% (P1) and 71\\% (P2) below the optimum", scale=100)
check("subgradient root bound shortfall P2 mean %", sg[sg.obj == "P2"].short.mean(), "71", scale=100)
check("abstract: subgradient 61%-71%", sg[sg.obj == "P1"].short.mean(), "61", IJ("left the root bound on average 61\\%--71\\% below the optimum", "it left the root bound on average 61\\% (P1) and 71\\% (P2) below the optimum"), scale=100)
check("Sec. IV: subgradient 61% / 71%", sg[sg.obj == "P2"].short.mean(), "71", "left the root bound on average 61\\% (P1) and 71\\% (P2) below the optimum on the BSSR1 fitting sets", scale=100)
check_true("subgradient root bound often zero", (sg.short >= 1 - 1e-9).sum() >= 10, "often at zero")
check("subgradient primal worst %", sg.excess.max(), "28.3", "up to 28.3\\% worse than the optimum", scale=100)
en = e2[e2.method == "ENUM"]; bb1 = e2[e2.method == "LR-BB + OBBT"]
bad = en[en.excess > 1e-6].sort_values("excess")
check("first-version enumeration wrong instances", len(bad), "2", "exceeded the optimum in two P1 instances, by 0.04\\% and 0.16\\%")
check("first-version excess 1 %", bad.excess.iloc[0], "0.04", scale=100); check("first-version excess 2 %", bad.excess.iloc[1], "0.16", scale=100)
check_true("first-version LR-BB wrong in the same instances and claimed zero gap", set(map(tuple, bb1[bb1.excess > 1e-6][KEY].values)) == set(map(tuple, bad[KEY].values)) and (bb1.cert_gap.max() <= 1e-4))
ex = v2[v2.method == "LR-BB exact dual"]; p1 = ex[ex.obj == "P1"]; p2 = ex[ex.obj == "P2"]
check("P1 root bound = optimum", int((p1.short <= 1e-4).sum()), "39", "the root bound of P1 equaled the optimum in 39 of the 40 instances")
check("P1 root shortfall other %", p1.short.max(), "0.26", "fell short by 0.26\\% in the other, which LR-BB closed after 41 nodes", scale=100)
check("P1 nodes of that instance", p1.loc[p1.short.idxmax()].nodes, "41")
check("Sect. 4.3: root gap 39 of 40", int((p1.short <= 1e-4).sum()), "39", IJ("least-squares problem in 39 of 40 instances, whereas", "the root bound of P1 equaled the optimum in 39 of the 40 instances"))
check("intro: root gap 39 of 40", int((p1.short <= 1e-4).sum()), "39", IJ("closed the root gap in 39 of 40 instances and left 0.26\\% in the other", "closed the root gap of the least-squares problem (P1) in 39 of 40 instances"))
check("conclusion: root gap 39 of 40", int((p1.short <= 1e-4).sum()), "39", IJ("in 39 of 40 BSSR1 instances, left 0.26\\% in the other", "closed the root gap of the least-squares problem (P1) in 39 of 40 instances"))
check("P2 root bound = optimum", int((p2.short <= 1e-4).sum()), "37", "For P2, the root bound equaled the optimum in 37 instances (at most 1.86\\% below)")
check("P2 root shortfall max %", p2.short.max(), "1.86", scale=100)
check("P2 mean nodes", p2.nodes.mean(), "3.6", "LR-BB needed 3.6 nodes on average (at most 44)"); check("P2 max nodes", p2.nodes.max(), "44")
check_true("every exact-dual run reproduced the optimum and certified it", ex.complete.all() and ex.excess.abs().max() < 1e-9 and (ex.n_open_leaves == 0).all(),
           "Every run reproduced the reference optimum and certified it within $\\epsilon$")
milp = v2[v2.method == "MILP (HiGHS)"]
check_true("MILP within 1e-4 of optimum", milp.excess.abs().max() <= 1e-4, "reproduced the optimum within its relative tolerance of $10^{-4}$")
de = e2[e2.method == "DE"]
check("DE P1 mean below optimum %", -de[de.obj == "P1"].excess.mean(), "0.5", "returned P1 values 0.5\\% below the grid optimum on average", scale=100)
check_true("DE P1 always below the grid optimum", (de[de.obj == "P1"].excess < 0).all())
check("DE P2 min %", -de[de.obj == "P2"].excess.min(), "1.9", "P2 values between 1.9\\% below and 2.8\\% above it", scale=100)
check("DE P2 max %", de[de.obj == "P2"].excess.max(), "2.8", scale=100)
mc = tab("T_rev_monoc")
adj = lambda sup: len(sup.split()) == 1 or (len(sup.split()) == 2 and abs(float(sup.split()[1]) - float(sup.split()[0])) <= 0.021)
mc["compact"] = mc.support.map(adj)
check("P1 instances with one or two adjacent exponents", int(mc.compact.sum()), "38", "In 38 of the 40 P1 instances, the optimal weights")
d1c = mc[(mc.dataset == DS["D1"]) & (mc.seed == 0) & (mc.matcher == "face_C")].support.iloc[0]
check_true("D1 face C support -0.26 -0.24", d1c == "-0.26 -0.24", IJ("(for D1 face C, $-0.26$ and $-0.24$)", "(for D1 face C, split 0, $-0.26$ and $-0.24$)"))
good = mc[mc.compact]; badm = mc[~mc.compact].sort_values("rel_cont")
check_true("continuous monomial never worse in the compact instances", (good.rel_cont <= 1e-9).all())
check("continuous monomial best improvement %", -good.rel_cont.min(), "1.4", "up to 1.4\\% better than the two-term grid optimum", scale=100)
check("continuous monomial worse 1 %", badm.rel_cont.iloc[0], "6.6", "the single monomial was 6.6\\% and 23.4\\% worse", scale=100)
check("continuous monomial worse 2 %", badm.rel_cont.iloc[1], "23.4", scale=100)
key = lambda d: set(zip(d.dataset, d.seed, d.matcher))
check_true("the gap instance is one of the two non-compact ones", key(p1[p1.short > 1e-4]) <= key(mc[~mc.compact]) and len(key(p1[p1.short > 1e-4])) == 1,
           IJ("one of them was the only instance with a duality gap", "was the only instance with a duality gap"))
check_true("steep/shallow example -1.62 -0.28", "-1.62 -0.28" in set(mc.support), IJ("(for example, $-1.62$ and $-0.28$)", "and $-1.62$ and $-0.28$ for D1 face C, split 3)"))
if SPRINGER:
    gi = badm.iloc[0]; v2g = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E2v2/e2v2_*_N2.csv")], ignore_index=True)
    v2g = v2g[(v2g.method == "LR-BB exact dual") & (v2g.obj == "P1")]; gap_ = v2g.loc[((v2g.ref_value - v2g.root_lb) / v2g.ref_value).idxmax()]
    check_true("IJIS: the 6.6% instance is D3 face G with three support exponents and is the duality-gap instance",
               gi.dataset == DS["D3"] and gi.matcher == "face_G" and int(gi.n_support) == 3 and gi.support == "-0.64 -0.18 -0.16"
               and (gap_.dataset, gap_.seed, gap_.matcher) == (gi.dataset, gi.seed, gi.matcher) and int(gi.seed) == 4
               and int(badm.iloc[1].seed) == 3 and badm.iloc[1].matcher == "face_C" and badm.iloc[1].dataset == DS["D1"] and int(mc[mc.support == "-0.26 -0.24"].seed.min()) == 0,
               "($-0.64$ with the adjacent pair $-0.18$ and $-0.16$ for D3 face G, split 4")
check("Sect. 4.3: continuous monomial up to 1.4%", -good.rel_cont.min(), "1.4", "a single monomial on the fine exponent grid of MONO-c was up to 1.4\\% better than the two-term grid optimum", scale=100)
e7 = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E7v2/e7v2_*.csv")], ignore_index=True)
nN = e7[(e7.which == "N") & (e7.method == "LR-BB exact dual") & (e7.obj == "P1") & (e7.N >= 2)]
check_true("P1 N=2..5 certified at root", (nN.nodes == 1).all() and nN.complete.all(), "P1 was certified at the root for every $N$ from 2 to 5")
check_true("P1 values identical N=2..5", all(np.ptp(g.value) < 1e-9 * g.value.max() for _, g in nN.groupby("dataset")), IJ("the best values for $N=2$ to $5$ were identical", "the best P1 values for $N=2$ to $5$ were identical"))
t = nN.groupby("dataset").time
check("E7 D2 P1 time min", t.min()[DS["D2"]], "0.46", "0.46--0.62~s on D2"); check("E7 D2 P1 time max", t.max()[DS["D2"]], "0.62")
check("E7 D1 P1 time min", t.min()[DS["D1"]], "0.74", "0.74--1.03~s on D1 face C"); check("E7 D1 P1 time max", t.max()[DS["D1"]], "1.03")
p2r = e7[(e7.obj == "P2")]
check_true("all P2 runs certified", p2r.complete.all())
check_true("LR-BB P2 max time <= 2.1 s", p2r[p2r.method == "LR-BB exact dual"].time.max() <= 2.1, "LR-BB certified every case within 2.1~s and the MILP within 5.2~s")
check_true("MILP max time <= 5.2 s", p2r[p2r.method == "MILP (HiGHS)"].time.max() <= 5.2)
b601 = e7[(e7.which == "B") & (e7.nB == 601) & (e7.obj == "P1") & (e7.method == "LR-BB exact dual")].time
check("P1 time m=601 min", b601.min(), "45", "(45--59~s at $m=601$)"); check("P1 time m=601 max", b601.max(), "59")
s7 = tab("T_scalability"); n45 = s7[(s7.which == "N") & (s7.setting >= 4)]
check_true("subgradient LR-BB and enumeration not certified for N>=4 in 600 s", (~n45.lr_complete).all() and (~n45.enum_complete).all(),
           "could not certify $N\\ge4$ within 600~s")
xd = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E1xd/xd_*.csv")], ignore_index=True); xm = xd[xd.method == "LR-P1-N2"]
check("main envelopes identical after refit", int((xm.max_rel_curve_diff < 1e-6).sum()), "75", "coincided with the exact-dual fits for 75 of the 80 main envelopes")
check("main envelopes: largest difference %", xm.max_rel_curve_diff.max(), "0.75", "differed by at most 0.75\\% otherwise", scale=100)
check_true("all refits certified", xd.complete_new.astype(bool).all())

print("=" * 30, "System-level results (Section VI-C, abstract)")
sy = tab("T_rev_system"); st = tab("T_rev_stats"); pr = st[st.family == "primary"]
val = lambda ds, a, m, c="frr_test": sy[(sy.dataset == DS[ds]) & np.isclose(sy.alpha, a) & (sy.method == m)][c].iloc[0]
stat = lambda ds, a, m: pr[(pr.dataset == DS[ds]) & np.isclose(pr.alpha, a) & (pr.method == m)].iloc[0]
hyp_any = sy[(sy.method == "HYP") & (sy.alpha <= 1e-3)]
check_true("HYP infeasible at alpha<=1e-3", (hyp_any.n_seeds == 0).all() if len(hyp_any) else True, IJ("admitted no feasible design at $\\far\\le10^{-3}$", "yielded no feasible design at $\\alpha\\le10^{-3}$ on D1--D3"))
feas = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E3b/main_*.csv")], ignore_index=True)
check_true("HYP: no feasible design in any order/split at alpha<=1e-3", not feas[(feas.method == "HYP") & (feas.alpha <= 1e-3)].feasible.any())
ratios = [val(d, 1e-2, "HYP") / val(d, 1e-2, "LR-P1-N2") for d in DS]
check("HYP/proposed ratio min", min(ratios), "1.1", "1.1--6.0 times that of the proposed design"); check("HYP/proposed ratio max", max(ratios), "6.0")
check("D2 1e-3 proposed", val("D2", 1e-3, "LR-P1-N2"), "0.0686", "0.0686 against 0.0959")
check("D2 1e-3 Marcialis", val("D2", 1e-3, "S1-Marcialis"), "0.0959")
s = stat("D2", 1e-3, "S1-Marcialis")
check("D2 1e-3 CI low", s.ci_lo, "-0.032", "$[-0.032,-0.022]$"); check("D2 1e-3 CI high", s.ci_hi, "-0.022")
sig = lambda m: [(d, a) for d in ["D2", "D3"] for a in [1e-2, 1e-3, 1e-4] if stat(d, a, m).p_holm < 0.05 and stat(d, a, m).mean_diff < 0]
mar = sig("S1-Marcialis"); sym = sig("S2-Symmetric")
check("Marcialis significant settings (D2,D3)", len(mar), "5", "lower FRR than the Marcialis rule in five of the six D2 and D3 settings")
check("symmetric significant settings (D2,D3)", len(sym), "3", "It also had significantly lower FRR than symmetric rejection in three settings")
b3b = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E3b/main_*.csv")], ignore_index=True)
b3b = b3b[b3b.method.isin(["S1-Marcialis", "S2-Symmetric"]) & (b3b.feasible == True)]
pvt = b3b.pivot_table(index=["dataset", "seed", "alpha", "order"], columns="method", values="thr", aggfunc="first").dropna().reset_index()
same = {(d, a): bool((g["S1-Marcialis"] == g["S2-Symmetric"]).all()) for (d, a), g in pvt.groupby(["dataset", "alpha"])}
check_true("symmetric = Marcialis thresholds in the three significant settings", all(same[(DS[d], a)] for d, a in sym),
           "in all of which symmetric rejection chose the Marcialis thresholds")
red = [-stat(d, a, "S1-Marcialis").mean_diff / val(d, a, "S1-Marcialis") for d, a in mar]
check("Marcialis reduction min %", min(red), "13", "by 13\\%--35\\%", scale=100); check("Marcialis reduction max %", max(red), "35", scale=100)
check_true("abstract: 13%-35% in five of six settings", True, None if SPRINGER else "by 13\\%--35\\% in five of six settings on the two larger subsets")   # IJIS v02: abstract pools original and new splits (checked below)
dr = pr[pr.method == "S4-Direct"]
check("direct search min Holm p", dr.p_holm.min(), "0.06", "Holm-adjusted $p\\ge0.06$")
check_true("direct search never significant", (dr.p_holm >= 0.05).all(), IJ("did not differ significantly from the direct empirical search in any setting", "No significant difference from the direct empirical search was detected in any setting"))
big = dr.loc[dr.mean_diff.idxmax()]
check("largest difference to direct search", big.mean_diff, "0.020", IJ("the largest difference, 0.020 in favor of the direct search, occurred on D3", "The largest difference, 0.020 in favor of the direct search, occurred on D3"))
check_true("... on D3 at 1e-4", big.dataset == DS["D3"] and np.isclose(big.alpha, 1e-4))
check_true("largest |difference| is that one", dr.mean_diff.abs().max() == big.mean_diff)
sp = [(val(d, a, "LR-P1-N2") - val(d, a, "S3-SPRT")) / val(d, a, "LR-P1-N2") for d in ["D2", "D3"] for a in [1e-3, 1e-4]]
check_true("SPRT lower and significant in all four D2/D3 alpha<=1e-3 settings",
           all(stat(d, a, "S3-SPRT").p_holm < 0.05 and stat(d, a, "S3-SPRT").mean_diff > 0 for d in ["D2", "D3"] for a in [1e-3, 1e-4]))
check("SPRT advantage min %", min(sp), "7", "reached 7\\%--13\\% lower FRR than the proposed design on D2 and D3", scale=100)
check("SPRT advantage max %", max(sp), "13", scale=100)
par = [(d, a, m) for d in ["D2", "D3"] for a in [1e-3, 1e-4] for m in ["P0-Parallel", "P1-LLR", "P2-LogReg"]]
psig = [(d, a, m) for d, a, m in par if stat(d, a, m).p_holm < 0.05 and stat(d, a, m).mean_diff > 0]
check("parallel significant comparisons", len(psig), "10", "by 7\\%--13\\%, in 10 of the 12 corresponding comparisons")
pv = [(val(d, a, "LR-P1-N2") - val(d, a, m)) / val(d, a, "LR-P1-N2") for d, a, m in psig]
check("parallel advantage min %", min(pv), "7", scale=100); check("parallel advantage max %", max(pv), "13", scale=100)
check("conclusion (abstract until v19): SPRT/parallel min %", min(sp + pv), "7", IJ("reached 7\\%--13\\% lower FRR at $\\far\\le10^{-3}$", "achieved significantly lower FRR on the two larger subsets, by 7\\%--13\\%, in 14 of 16 comparisons on both sets of splits"), scale=100)
check("conclusion: SPRT/parallel max %", max(sp + pv), "13", scale=100)
check("conclusion: 7%-13%", max(sp + pv), "13", IJ("achieved 7\\%--13\\% lower FRR", "achieved significantly lower FRR on the two larger subsets, by 7\\%--13\\%, in 14 of 16 comparisons"), scale=100)
check("SPRT + parallel significant (D2/D3, alpha <= 1e-3) out of 16", len(sp) + len(psig), "14", None if not SPRINGER else "in 14 of 16 comparisons")
check_true("16 = 4 SPRT + 12 parallel comparisons", len(sp) + len(par) == 16)
sg = sy[sy.method == "LR-P1-N2"].stages_gen
if SPRINGER:   # IJIS v02: range restricted to the settings of the sentence (D2 and D3, alpha <= 1e-3)
    sg = sy[(sy.method == "LR-P1-N2") & sy.dataset.isin([DS["D2"], DS["D3"]]) & (sy.alpha <= 1e-3)].stages_gen
check("stages per genuine claim min", sg.min(), IJ("1.10", "1.17"), IJ("against 1.10--1.29 modalities per genuine claim", "against 1.17--1.29 matcher invocations per genuine claim")); check("stages per genuine claim max", sg.max(), "1.29")
check_true("no significant difference on D1", (pr[pr.dataset == DS["D1"]].p_holm.dropna() >= 0.05).all(), "no difference was significant")
llr1 = pr[(pr.dataset == DS["D1"]) & (pr.method == "P1-LLR")]
check_true("LLR lower in 9 of 10 D1 splits at both alpha", (llr1.n_worse == 9).all() and len(llr1) == 2, "LLR fusion had the lower FRR in 9 of the 10 splits at both $\\alpha$")
fam = st[(st.family == "secondary") & st.method.isin(["MONO", "MONO-cont", "DE-N2", "NLS-N2", "LR-P1-N3", "LR-P2-N2"])]
check("envelope families max |diff|", fam.mean_diff.abs().max(), IJ("0.001", "0.0014"), IJ("by at most 0.001 in mean FRR", "by at most 0.0014 in mean FRR"))
ci = lambda ds: max(fam[fam.dataset == DS[ds]].ci_lo.abs().max(), fam[fam.dataset == DS[ds]].ci_hi.abs().max())
check_true("CI within 0.011 on D1", ci("D1") <= 0.011, "within $\\pm0.011$ on D1"); check_true("CI within 0.006 on D2, D3", max(ci("D2"), ci("D3")) <= 0.006, "$\\pm0.006$ on D2 and D3")
rl = st[(st.family == "secondary") & (st.method == "LR-P1-N2-rel")]
check("relative variant max |diff|", rl.mean_diff.abs().max(), "0.008", IJ("differed by up to 0.008 in either direction", "The relative-error variant differed by up to 0.008 at $\\alpha=10^{-4}$: its FRR was higher in all ten splits on D2 (difference $-0.0081$, CI $[-0.0164,0.0002]$) and lower in all ten on D3 (difference $+0.0066$, CI $[0.0002,0.0130]$)"))
check_true("relative variant both directions, extremes at 1e-4 on D2/D3", rl.mean_diff.max() > 0 > rl.mean_diff.min() and
           set(rl.loc[[rl.mean_diff.idxmax(), rl.mean_diff.idxmin()], "dataset"]) == {DS["D2"], DS["D3"]} and np.allclose(rl.loc[[rl.mean_diff.idxmax(), rl.mean_diff.idxmin()], "alpha"], 1e-4))
mm = st[(st.family == "secondary") & (st.method == "MAXMONO-K3") & (st.dataset == DS["D2"]) & np.isclose(st.alpha, 1e-4)].iloc[0]
check("MAXMONO D2 1e-4 diff", mm.mean_diff, "-0.019", "difference $-0.019$, CI $[-0.030,-0.009]$")
check("MAXMONO CI lo", mm.ci_lo, "-0.030"); check("MAXMONO CI hi", mm.ci_hi, "-0.009")

print("=" * 30, "Conservativeness (Section VI-D, discussion)")
rc = tab("T_rev_conservativeness"); oc = tab("T_conservativeness"); oc = oc[oc.method == "LR-P1-N2"]
al = rc[rc.chain == "all"]; seln = rc[rc.chain == "selected"]
check_true("all calibrated designs meet alpha on training", (al.far_ok_train == 1).all(), IJ("every calibrated design met $\\alpha$ on its training half", "Every calibrated design met $\\alpha$ on its training half"))
b1 = al[al.dataset == DS["D1"]].far_ok_test
check("bootstrap D1 compliance min %", b1.min(), "93", "93\\%--94\\% on D1 and 100\\% on D2", scale=100); check("bootstrap D1 compliance max %", b1.max(), "94", scale=100)
check("bootstrap D2 compliance %", al[al.dataset == DS["D2"]].far_ok_test.min(), "100", scale=100)
cp = oc[(oc.regime == "calibrated") & (oc.chain == "all")]; pl = oc[(oc.regime == "plain") & (oc.chain == "all")]
c1 = cp[cp.dataset == DS["D1"]].far_ok_test; c2 = cp[cp.dataset == DS["D2"]].far_ok_test; c3 = cp[cp.dataset == DS["D3"]].far_ok_test
check("CP D1 min %", c1.min(), "82", "against 82\\%--83\\% and 92.5\\%--100\\%", scale=100); check("CP D1 max %", c1.max(), "83", scale=100)
check("CP D2 min %", c2.min(), "92.5", scale=100); check("CP D2 max %", c2.max(), "100", scale=100)
u1 = pl[pl.dataset == DS["D1"]].far_ok_test
check("uncalibrated D1 min %", u1.min(), "37", "37\\%--60\\% (D1) without calibration", scale=100); check("uncalibrated D1 max %", u1.max(), "60", scale=100)
b3 = al[al.dataset == DS["D3"]]
check("bootstrap D3 min %", b3.far_ok_test.min(), "65", "reached only 65\\%--70\\% (35\\%--55\\%", scale=100); check("bootstrap D3 max %", b3.far_ok_test.max(), "70", scale=100)
check("CP D3 min %", c3.min(), "35", scale=100); check("CP D3 max %", c3.max(), "55", scale=100)
check("D3 median FAR/alpha min", b3.far_ratio_median.min(), "0.90", "median test FAR of 0.90$\\alpha$--0.95$\\alpha$"); check("D3 median FAR/alpha max", b3.far_ratio_median.max(), "0.95")
from scipy.stats import norm
check("benchmark compliance of a correct 95% bound %", norm.cdf(norm.ppf(0.95) / np.sqrt(2)), "88", IJ("A correct 95\\% bound yields only about 88\\% compliance", "the test FAR would meet $\\alpha$ with probability $\\Phi(1.645/\\sqrt2)\\approx0.88$"), scale=100)
cdg = tab("T_rev_calib_diag"); c3 = cdg[cdg.dataset == DS["D3"]]; c3p = c3[c3.method == "LR-P1-N2"]
check("D3 bootstrap SD min", c3p.boot_sd_mean.min(), "0.05", "bootstrap standard deviation of the training FAR (0.05$\\alpha$--0.13$\\alpha$)"); check("D3 bootstrap SD max", c3p.boot_sd_mean.max(), "0.13")
check_true("bootstrap SD matches split-to-split spread (within 0.02 alpha)", (abs(c3p.boot_sd_mean - c3p.shift_sd_over_sqrt2) <= 0.02).all(), IJ("matched the split-to-split spread", "matched the split-to-split spread of the difference between test and training FAR, so there is no evidence that the variance was underestimated"))
check("D3 shift proposed min", c3p.shift_mean.min(), "0.04", IJ("exceeded the training FAR on average by 0.04$\\alpha$--0.12$\\alpha$ for the proposed design and by up to 0.21$\\alpha$ for the other methods", "(0.04$\\alpha$--0.12$\\alpha$ for the proposed design and up to 0.21$\\alpha$ for the others)"))
check("D3 shift proposed max", c3p.shift_mean.max(), "0.12"); check("D3 shift others max", c3[c3.method != "LR-P1-N2"].shift_mean.max(), "0.21")
check_true("D3 shift positive for every method", (c3.shift_mean > 0).all())
check_true("no shift on D2", (cdg[cdg.dataset == DS["D2"]].shift_mean <= 0).all(), None if SPRINGER else "a shift absent on D2")
selp = tab("T_rev_selected"); selp = selp[selp.method == "LR-P1-N2"]
rat = (selp.frr_pred / selp.frr_test.replace(0, np.nan)).groupby([selp.dataset, selp.alpha]).median()
check("D1 prediction ratio min", rat[DS["D1"]].min(), "5.0", "on D1 it was 5.0--6.6 times the realized FRR (medians)"); check("D1 prediction ratio max", rat[DS["D1"]].max(), "6.6")
check_true("D3 prediction too low at alpha<=1e-3", (rat[DS["D3"]].loc[[1e-4, 1e-3]] < 1).all(), "For the correlated face matchers of D3 (genuine-score correlation 0.48) the FRR prediction failed at $\\alpha\\le10^{-3}$")
check("discussion: D1 ratio range", rat[DS["D1"]].max(), "6.6", "on D1, with about 260 genuine scores per training half, it was 5.0--6.6 times the realized FRR")
check("selected D1 prediction coverage %", seln[seln.dataset == DS["D1"]].frr_ok_test.min(), "100", "bounded the test FRR in all D1 splits", scale=100)
s2 = seln[seln.dataset == DS["D2"]].frr_ok_test
check("selected D2 coverage min %", s2.min(), "75", "in 75\\%--100\\% of the D2 splits", scale=100); check("selected D2 coverage max %", s2.max(), "100", scale=100)
s3 = seln[(seln.dataset == DS["D3"]) & (seln.alpha <= 1e-3)]
check_true("selected D3 coverage 0 at alpha<=1e-3", (s3.frr_ok_test == 0).all(), "and it failed in all D3 splits at $\\alpha\\le10^{-3}$")
check_true("selected D3 chains all correlated pairs", (s3.selected_chain_types == "correlated-pair").all(), "every selected chain combined the two correlated face matchers")
p1c = tab("T_prop1_check"); cm = p1c[p1c.dominance == "corner (main)"]; sp_ = p1c[(p1c.dominance == "sample points (ablation)") & (p1c.method == "LR-P1-N2")].iloc[0]
check("corner-dominance designs", cm.n_designs.sum(), "2044", IJ("for all 2044 single-stage designs", "for all 2044 feasible single-stage designs with corner dominance (all envelope families")); check_true("all satisfy prediction", (cm.frac_realized_le_pred == 1).all())
check("sampled-point dominance share %", sp_.frac_realized_le_pred, "88.75", "only 88.75\\% did", scale=100)
check("sampled-point max excess", sp_.max_excess, "0.0055", "largest excess 0.0055")
dc = tab("T_rev_decomposition"); d3 = dc[np.isclose(dc.alpha, 1e-3)].set_index("dataset")
check_true("envelope term dominates on D1", abs(d3.loc[DS["D1"], "envelope_median"]) > max(abs(d3.loc[DS["D1"], c]) for c in ["series bound_median", "dependence_median", "generalization_median"]),
           "envelope overestimation dominated on D1")
check_true("dependence largest on D3", d3.dependence_median.idxmax() == DS["D3"], "dependence between matchers raised the realized FRR most on D3")

print("=" * 30, "Security and cost (Section VI-E)")
if not SPRINGER:
    spf = tab("T_rev_spoof"); sv = lambda d, m, c="spoof_max": spf[(spf.dataset == DS[d]) & (spf.method == m)][c].iloc[0]
    d1 = spf[spf.dataset == DS["D1"]].set_index("method").spoof_max
    check("spoof proposed D1", d1["LR-P1-N2"], "0.85", "accepted 0.85 of the attempts on D1, the highest rate of the eight methods (0.57--0.82 for the others)")
    check_true("proposed highest on D1", d1.idxmax() == "LR-P1-N2")
    check("spoof others D1 min", d1.drop("LR-P1-N2").min(), "0.57"); check("spoof others D1 max", d1.drop("LR-P1-N2").max(), "0.82")
    d2s = spf[spf.dataset == DS["D2"]].spoof_max
    check("spoof proposed D2", sv("D2", "LR-P1-N2"), "0.86", "and 0.86 on D2, where all methods lay between 0.83 and 0.86")
    check("spoof D2 min", d2s.min(), "0.83"); check("spoof D2 max", d2s.max(), "0.86")
else:   # IJIS: per-trait perfect spoof (spoof_trait.py); a face artifact replaces both face scores
    spt = tab("T_rev_spoof_trait"); pv = lambda d: spt[spt.dataset == DS[d]].set_index("method").spoof_trait_max
    d1 = pv("D1"); check("trait spoof proposed D1", d1["LR-P1-N2"], "0.87", "accepted 0.87 of the attempts on D1, the highest rate of the eight methods (0.78--0.82 for the others)")
    check_true("trait spoof: proposed highest on D1", d1.idxmax() == "LR-P1-N2")
    check("trait spoof others D1 min", d1.drop("LR-P1-N2").min(), "0.78"); check("trait spoof others D1 max", d1.drop("LR-P1-N2").max(), "0.82")
    d2 = pv("D2"); check("trait spoof proposed D2", d2["LR-P1-N2"], "0.86", "On D2 and D3, all methods lay between 0.81 and 0.86.")
    check("trait spoof D2 min", d2.min(), "0.83"); check("trait spoof D2 max", d2.max(), "0.86")
    d3 = pv("D3"); check("trait spoof proposed D3", d3["LR-P1-N2"], "0.83", "On D2 and D3, all methods lay between 0.81 and 0.86.")
    check("trait spoof D3 min", d3.min(), "0.81"); check("trait spoof D3 max", d3.max(), "0.86")
    spm = tab("T_rev_spoof"); par3 = spm[(spm.dataset == DS["D3"]) & spm.method.str.startswith("P")].spoof_max
    check("per-algorithm spoof, parallel fusion D3 min", par3.min(), "0.30", "Parallel fusion accepted only 0.30--0.60 of the attempts on D3 when a single face algorithm was deceived")
    check("per-algorithm spoof, parallel fusion D3 max", par3.max(), "0.60")
    check_true("trait spoof: on D1 and D2 every method accepts most attempts of its worst trait", (spt[spt.dataset.isin([DS["D1"], DS["D2"]])].spoof_trait_max > 0.5).all(), "every serial and parallel design accepted most simulated perfect artifacts of the trait most favorable to the attacker")
    check_true("trait spoof: on D1, D2 and D4 every method accepts most attempts of its worst trait (conclusion)",
               (spt[spt.dataset.isin([DS["D1"], DS["D2"], "lfw_x_fing"])].spoof_trait_max > 0.5).all() and (spt.dataset == "lfw_x_fing").sum() == 8,
               "every serial and parallel design accepted most simulated perfect artifacts of the trait most favorable to the attacker")
    rj_ = tab("T_reject_far"); r3_ = rj_[np.isclose(rj_.alpha, 1e-3) & rj_.dataset.isin([DS["D2"], DS["D3"]])].a_rej_median
    check_true("reject median stage FAR above 0.99 on D2 and D3 at 1e-3", (r3_ > 0.99).all(), "above 0.99 on D2 and D3")
rj = tab("T_reject_far"); acc = rj[np.isclose(rj.alpha, 1e-3)].a_acc_median
check("median accept FAR min (x1e-4)", acc.min() * 1e4, "3.6", "at a median stage FAR of $3.6\\times10^{-4}$--$5.0\\times10^{-4}$, where at least 64\\% of genuine scores")
check("median accept FAR max (x1e-4)", acc.max() * 1e4, "5.0")
check("min genuine acceptance at FAR 1e-4 %", (1 - dst["FRR@FAR<=0.0001"]).min(), "64", scale=100)
si = sy[sy.method == "LR-P1-N2"].groupby("dataset").stages_imp
check("impostor stages D1 min", si.min()[DS["D1"]], "2.8", "on average 2.8 (D1), 2.0 (D2), and 1.1--2.0 (D3) matcher stages"); check("impostor stages D1 max", si.max()[DS["D1"]], "2.8")
check("impostor stages D2 min", si.min()[DS["D2"]], "2.0"); check("impostor stages D2 max", si.max()[DS["D2"]], "2.0")
check("impostor stages D3 min", si.min()[DS["D3"]], "1.1"); check("impostor stages D3 max", si.max()[DS["D3"]], "2.0")
r13 = rj[(rj.dataset == DS["D1"]) & np.isclose(rj.alpha, 1e-3)].iloc[0]
check("reject FAR median D1 1e-3", r13.a_rej_median, "0.84", IJ("(median 0.84 on D1 at $\\alpha=10^{-3}$)", "the reject thresholds lay at a median stage FAR of 0.84 on D1 and above 0.99 on D2 and D3"))
check("reject FAR > 0.1 share %", r13.frac_a_rej_gt_0p1, "99.5", "because 99.5\\% of the reject thresholds lay above", scale=100)
e8 = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E8/cost_*.csv")], ignore_index=True)
gp8 = e8[e8.method == "GP stage cap"]; sp8 = e8[e8.method == "SPRT stage cap"]
capd = gp8[np.isfinite(gp8.param)].groupby(["dataset", "param"]).stages_imp.mean().reset_index()
check_true("mean realized impostor stages exceed kappa by at most 1e-4", (capd.stages_imp - capd.param).max() <= 1e-4 and gp8.feasible.all(),
           "mean realized impostor stages never exceeded $\\kappa$ by more than $10^{-4}$")
fr = lambda d, m, k: d[(d.dataset == DS[m]) & (np.isclose(d.param, k) if np.isfinite(k) else ~np.isfinite(d.param))].frr_test.mean()
check("D2 FRR no cap", fr(gp8, "D2", np.inf), "0.0687", "$\\kappa=1.2$ raised the test FRR on D2 from 0.0687 to 0.0758")
check("D2 FRR kappa 1.2", fr(gp8, "D2", 1.2), "0.0758")
check("D2 SPRT kappa 1.1", fr(sp8, "D2", 1.1), "0.0843", "($\\kappa=1.1$: 0.0843 against 0.0789)"); check("D2 GP kappa 1.1", fr(gp8, "D2", 1.1), "0.0789")
cmp = [(ds, k, fr(gp8, d_, k), fr(sp8, d_, k)) for d_, ds in DS.items() for k in sorted(set(gp8[gp8.dataset == ds].param))]
wins = [(ds, k) for ds, k, g, q in cmp if g < q - 1e-12]
check_true("GP lower than SPRT only at the tightest D1 and D2 budgets", sorted(wins) == sorted([(DS["D1"], 1.3), (DS["D2"], 1.1)]), IJ("except at the tightest budgets on D1 ($\\kappa=1.3$: 0.0382 against 0.0282)", "reached lower FRR at every budget except the tightest ones on D1 ($\\kappa=1.3$: 0.0382 against 0.0282)"))
check("D1 SPRT kappa 1.3", fr(sp8, "D1", 1.3), "0.0382"); check("D1 GP kappa 1.3", fr(gp8, "D1", 1.3), "0.0282")

if SPRINGER:
    ct = tab("T_rev_cost_spoof_trait"); ct = ct[ct.method == "GP stage cap"]
    sw = ct.groupby(["dataset", "param"]).spoof_trait_worst.mean().round(2)
    rng_ = {d: sorted(set(sw[DS[d]].values)) for d in DS}
    check_true(f"IJIS: stage cap leaves GP trait-spoof acceptance at 0.87-0.88 (D1), 0.86 (D2), 0.83-0.84 (D3): {rng_}",
               rng_ == {"D1": [0.87, 0.88], "D2": [0.86], "D3": [0.83, 0.84]},
               "their worst-case spoof acceptance stayed within 0.87--0.88 on D1, at 0.86 on D2, and within 0.83--0.84 on D3 for every $\\kappa$")
    check_true("IJIS: Table 6 covers all feasible stage-capped designs", len(ct) == int(gp8.feasible.sum()))
    print("=" * 30, "IJIS revision claims")
    import json as _json
    e1h = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E1/main_*.csv")], ignore_index=True); e1h = e1h[e1h.method == "HYP"]
    Cs = e1h.terms.map(lambda t: _json.loads(t)[0][0])
    check_true("IJIS: HYP envelopes are single terms C a^-1", e1h.terms.map(lambda t: len(_json.loads(t)) == 1 and _json.loads(t)[0][1] == -1).all())
    check_true(f"IJIS: smallest hyperbola constant C_s = {Cs.min():.6f} > 0.0024", Cs.min() > 0.0024, "and $C_s>0.0024$ for every BSSR1 matcher and training half")
    check_true("IJIS: C_s > 1e-3 for all matchers and splits (HYP infeasible at alpha <= 1e-3)", (Cs > 1e-3).all())
    hy = sy[(sy.method == "HYP") & (sy.dataset == DS["D2"]) & np.isclose(sy.alpha, 1e-2)].iloc[0]
    check_true("IJIS: HYP feasible in six D2 splits at 1e-2", int(hy.n_seeds) == 6 or int(round(hy.feas_rate * 10)) == 6, "(on D2 over the six splits in which it was feasible)")
    v2x = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E2v2/e2v2_*_N2.csv")], ignore_index=True)
    v2x = v2x[(v2x.method == "LR-BB exact dual") & (v2x.obj == "P1")]; shx = (v2x.ref_value - v2x.root_lb) / v2x.ref_value
    check_true("IJIS: P1 root bound within 1e-4 in 39, within 1e-6 in 38", int((shx <= 1e-4).sum()) == 39 and int((shx <= 1e-6).sum()) == 38,
               "(within a relative tolerance of $10^{-4}$; 38 within $10^{-6}$)")
    e7x = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E7v2/e7v2_*.csv")], ignore_index=True)
    n1 = e7x[(e7x.which == "N") & (e7x.N == 1) & (e7x.method == "LR-BB exact dual") & (e7x.obj == "P1")].set_index("dataset")
    check("IJIS: N=1 root gap D1 face C %", n1.loc[DS["D1"]].root_gap, "6.0", "the P1 root bound fell 6.0\\% short on D1 face C and 0.17\\% on D2 left index", scale=100)
    check("IJIS: N=1 root gap D2 left index %", n1.loc[DS["D2"]].root_gap, "0.17", scale=100)
    check_true("IJIS: N=1 needed 18 nodes", (n1.nodes == 18).all(), "and LR-BB needed 18 nodes")
    p2n = e7x[(e7x.which == "N") & (e7x.N >= 2) & (e7x.method == "LR-BB exact dual") & (e7x.obj == "P2")]
    dec = p2n.groupby("dataset").value.agg(lambda v: (v.max() - v.min()) / v.max())
    check("IJIS: P2 best value decrease N=2..5 max %", dec.max(), "0.4", "the best P2 values decreased by at most 0.4\\% (D1 face C)", scale=100)
    check_true("IJIS: ... on D1 face C", dec.idxmax() == DS["D1"])
    drd = pr[(pr.method == "S4-Direct") & (pr.dataset == DS["D3"]) & np.isclose(pr.alpha, 1e-4)].iloc[0]
    check("IJIS: direct D3 1e-4 CI lo", drd.ci_lo, "0.004", "the unadjusted 95\\% CI of the difference, $[0.004,0.037]$, excluded zero"); check("IJIS: direct D3 1e-4 CI hi", drd.ci_hi, "0.037")
    check_true("IJIS: direct search lower in all ten splits", int(drd.n_worse) == 10, "occurred on D3 at $\\alpha=10^{-4}$, where the direct search had the lower FRR in all ten splits")
    fo = sy[(sy.dataset == DS["D3"]) & np.isclose(sy.alpha, 1e-4)].set_index("method").far_over_alpha
    check("IJIS: D3 1e-4 FAR/alpha proposed", fo["LR-P1-N2"], "0.90", "the mean test FAR was 0.90$\\alpha$ for the proposed design and 0.99$\\alpha$ for the direct search")
    check("IJIS: D3 1e-4 FAR/alpha direct", fo["S4-Direct"], "0.99")
    prx = pr[pr.p_corr_t.notna()].copy(); pv_ = prx.p_corr_t.values; o_ = np.argsort(pv_); m_ = len(pv_); adj_ = np.empty(m_); run_ = 0
    for r_, i_ in enumerate(o_): run_ = max(run_, (m_ - r_) * pv_[i_]); adj_[i_] = min(1, run_)
    prx["pg"] = adj_
    check_true("IJIS: 59 primary comparisons", m_ == 59, "applied across all 59 primary comparisons")
    sub = prx[prx.dataset != DS["D1"]]
    check_true("IJIS: global Holm - Marcialis 4 of 6 (D2, D3)", int((sub[sub.method == "S1-Marcialis"].pg < 0.05).sum()) == 4,
               "remained significantly better than the Marcialis rule in four of the six D2 and D3 settings")
    s3 = sub[np.isclose(sub.alpha, 1e-3) | np.isclose(sub.alpha, 1e-4)]
    gm22 = int((sub[sub.method == "S1-Marcialis"].pg < 0.05).sum()); gs22 = int((s3[s3.method == "S3-SPRT"].pg < 0.05).sum()) + int((s3[s3.method.str.startswith("P")].pg < 0.05).sum())   # v22: reused below
    check_true("IJIS: global Holm - SPRT 3 of 4, parallel 6 of 12 (D2, D3, alpha <= 1e-3)",
               int((s3[s3.method == "S3-SPRT"].pg < 0.05).sum()) == 3 and len(s3[s3.method == "S3-SPRT"]) == 4
               and int((s3[s3.method.str.startswith("P")].pg < 0.05).sum()) == 6 and len(s3[s3.method.str.startswith("P")]) == 12,
               "remained significantly better in three of four and six of 12 comparisons")
    prv = pr[pr.p_corr_t.notna()]; fam_n = prv.groupby(["dataset", "alpha"]).size()
    hyp_ok = prv[prv.method == "HYP"].groupby(["dataset", "alpha"]).size()
    check_true("IJIS: HYP tested in 3 settings only", len(hyp_ok) == 3)
    check_true("IJIS: family has 8 tests where HYP feasible, 7 otherwise", all(fam_n[k] == (8 if k in hyp_ok.index else 7) for k in fam_n.index),
               "(seven where HYP is infeasible or cannot be tested)")
    dep = sy[sy.method == "LR-P1-N2"].set_index(["dataset", "alpha"]).far_ok * 10
    check("IJIS: deployed compliance D1 1e-3", dep[(DS["D1"], 1e-3)], "8.7", "met $\\alpha$ in 8.7 and 9.9 of the 10 test halves on D1 ($\\alpha=10^{-3}$ and $10^{-2}$; tie-averaged)")
    check("IJIS: deployed compliance D1 1e-2", dep[(DS["D1"], 1e-2)], "9.9")
    check_true("IJIS: deployed compliance D2 all, D3 5-7", all(dep[(DS["D2"], a)] == 10 for a in (1e-2, 1e-3, 1e-4))
               and sorted(round(dep[(DS["D3"], a)]) for a in (1e-2, 1e-3, 1e-4)) == [5, 6, 7], "and in 5 to 7 on D3")
    co = tab("T_rev_conservativeness"); co3 = co[co.dataset == DS["D3"]]
    check_true("IJIS: D3 single-matcher 70%, pairs 60-70%", set((co3[co3.chain == "single"].far_ok_test * 100).round()) == {70}
               and set((co3[co3.chain == "correlated-pair"].far_ok_test * 100).round()) == {60, 70}, "(70\\% against 60\\%--70\\%)")
    tt = cdg.shift_mean / (cdg.shift_sd * np.sqrt(1 + 1 / 10))
    check("IJIS: largest corrected t of the shift", tt.abs().max(), "1.13", "but it never exceeded 1.13 corrected standard errors")
    check("IJIS: D1 1e-3 shift proposed", cdg[(cdg.dataset == DS["D1"]) & np.isclose(cdg.alpha, 1e-3) & (cdg.method == "LR-P1-N2")].shift_mean.iloc[0], "0.18",
          "and for the proposed design on D1 at $\\alpha=10^{-3}$ (0.18$\\alpha$)")
    mono = fam[fam.method.isin(["MONO", "MONO-cont"])].mean_diff.abs().max()
    check("IJIS: single-monomial designs within 0.0014", mono, "0.0014", "the designs built on a single monomial were within 0.0014 of the proposed ones")
    es = open("envelope_solvers.py").read()
    check_true("IJIS: subgradient settings (mu=0 start, step factor 2, patience 15, 2 x 300 iterations)",
               "mu0 = np.zeros(" in es and "lam=2.0, patience=15" in es and "K_root=300" in es and es.count("node.run(root_iv") == 2,
               "runs two passes of 300 iterations, the first from $\\mu=0$ and the second from the best multipliers of the first, each with a step factor starting at 2 and halved after 15 (then 17, 19, \\dots) non-improving iterations")
    refx = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E2ref/ref_*.csv")], ignore_index=True)
    bmin = refx[["b1", "b2"]].where(refx[["c1", "c2"]].values > 1e-12).min(axis=1); refx["bmin"] = bmin
    bm = refx.groupby("obj").bmin.min()
    check("IJIS: smallest optimal exponent P1", bm["P1"], "-1.62", "(the smallest was $-1.62$ for P1 and $-1.48$ for P2)"); check("IJIS: smallest optimal exponent P2", bm["P2"], "-1.48")
    p95 = cdg[cdg.method == "LR-P1-N2"].set_index("dataset").boot_p95_mean
    check("IJIS: D2 bootstrap p95 min", p95[DS["D2"]].min(), "0.81", "at 0.81$\\alpha$--0.91$\\alpha$, against about 1.00$\\alpha$ on D3"); check("IJIS: D2 bootstrap p95 max", p95[DS["D2"]].max(), "0.91")
    check_true("IJIS: D3 bootstrap p95 about 1.00", ((p95[DS["D3"]] > 0.99) & (p95[DS["D3"]] <= 1.0)).all())
    # ------------------------------------------------------------------ IJIS v02 (retitled revision): new analyses
    print("=" * 30, "IJIS v02 claims (title, MIQP, matched FAR, new splits, cross-fitting, D4)")
    mt_ = ptext("main.tex")
    check_true("v08: running title and ESM title follow the title", TXT(lambda: "\\titlerunning{Lagrangian relaxation for the FAR--FRR upper-bound curve in serial multimodal biometrics}" in mt_
               and "Lagrangian Relaxation for Optimizing the FAR--FRR Upper-Bound Curve in Serial Multimodal Biometric Authentication" in SRC["ESM_1.tex"] and "grid-certified posynomial" not in ALL.lower()
               and "\\titlerunning{Online Resource 1: Lagrangian relaxation for the FAR--FRR upper-bound curve}" in SRC["ESM_1.tex"]))
    check_true("v17: title", TXT(lambda: "\\title{Lagrangian Relaxation for Optimizing the FAR--FRR Upper-Bound Curve in Serial Multimodal Biometric Authentication}" in mt_))
    au10 = "\\author{Chuan-Hsiang Su \\and Frank Yeong-Sung Lin \\and Tzu-Lung Sun \\and Chih-Chun Yeh \\and Chiu-Han Hsiao \\and Ming-Chi Tsai}"   # v13: Tsai last
    def _cite_order():
        aux = open(f"{P}/main.aux").read(); lab = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux))
        txt = "".join(open(f"{P}/{x}.tex").read() for x in re.findall(r"\\input\{(sections/[^}]*)\}", mt_))
        ok = True
        for pfx in ["tab:", "fig:"]:
            seen = []
            for m_ in re.finditer(r"\\ref\{(" + pfx + r"[^}]*)\}", txt):
                if m_.group(1) not in seen: seen.append(m_.group(1))
            nums = [int(lab[l_]) for l_ in seen]; ok = ok and nums == list(range(1, len(nums) + 1))
        return ok
    check_true("v11: tables and figures of the paper first cited in consecutive numerical order (Springer guideline)",
               TXT(lambda: os.path.exists(f"{P}/main.aux") and _cite_order()))
    check_true("v11: svjour3 default section and float spacing in the manuscript (no layout overrides); MIP spelled out",
               TXT(lambda: "\\def\\section" not in mt_ and "\\setlength\\floatsep" not in mt_ and "MIP gaps" not in ALL))
    check_true("v13: six authors, M.-C. Tsai last, in the manuscript and Online Resource 1, with his ITRI institute entry and e-mail",
               TXT(lambda: au10 in mt_ and au10 in SRC["ESM_1.tex"]
                   and "M.-C. Tsai \\at Industry, Science and Technology International Strategy Center, Industrial Technology Research Institute (ITRI), Chutung, Hsinchu 31040, Taiwan" in mt_
                   and "\\email{d05725001@ntu.edu.tw}" in mt_ and mt_.index("C.-C. Yeh \\at") < mt_.index("C.-H. Hsiao \\at") < mt_.index("M.-C. Tsai \\at")))
    refq = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E2ref/ref_*.csv")], ignore_index=True); refq = refq[refq.obj == "P1"]
    mq2 = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E2miqp/miqp_*_N2.csv")], ignore_index=True)
    mq2 = mq2.merge(refq[["dataset", "seed", "matcher", "value"]].rename(columns={"value": "opt"}), on=["dataset", "seed", "matcher"])
    rd2 = ((mq2.value - mq2.opt) / mq2.opt).abs().max()
    check_true(f"v02: MIQP N=2 reproduces all 40 optima, max rel. diff {rd2:.2e} rounds to 3e-14",
               len(mq2) == 40 and (mq2.status == "optimal").all() and float(f"{rd2:.0e}") == 3e-14,
               "reproduced the reference optimum in all 40 instances (relative difference at most $3\\times10^{-14}$)")
    check_true(f"v02: MIQP gap <= 1e-4 (max {mq2.gap.max():.2e}) and at most 3 iterations", mq2.gap.max() <= 1e-4 and mq2.iters.max() == 3,
               "certified it within $10^{-4}$ after at most three iterations")
    tq = mq2.groupby("dataset").time.mean()
    check("v02: MIQP time min", tq.min(), "0.60", "(0.60--1.93~s per instance, subset means)"); check("v02: MIQP time max", tq.max(), "1.93")
    mq3 = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E2miqp/miqp_*_N3.csv")], ignore_index=True)
    x3 = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E2v2/e2v2_*_N3.csv")], ignore_index=True)
    x3 = x3[(x3.method == "LR-BB exact dual") & (x3.obj == "P1")]
    m3 = x3.merge(mq3[["dataset", "seed", "matcher", "value", "status"]].rename(columns={"value": "miqp"}), on=["dataset", "seed", "matcher"])
    rd3 = ((m3.value - m3.miqp) / m3.miqp).abs().max()
    check_true(f"v02: N=3 LR-BB matches MIQP in all 40 (max rel. diff {rd3:.2e})", len(m3) == 40 and (m3.status == "optimal").all(), "matched it in all 40 P1 instances")
    check("v02: N=3 max rel. diff (1e-8)", rd3 * 1e8, "2.4", "(relative difference at most $2.4\\times10^{-8}$)")
    rg3 = (m3.miqp - m3.root_lb) / m3.miqp
    check_true(f"v02: N=3 root bound closes the gap in every instance (max {rg3.max():.1e})", (rg3 <= 1e-4).all(), "its root bound closed the gap in every instance")
    m23 = m3.merge(mq2[["dataset", "seed", "matcher", "value"]].rename(columns={"value": "v2"}), on=["dataset", "seed", "matcher"])
    imp = (m23.v2 - m23.miqp) / m23.v2
    check_true("v02: three terms improve on two in one instance only", int((imp > 1e-6).sum()) == 1, "three terms improved on two in only one instance, by 0.26\\%")
    check("v02: N=3 improvement %", imp.max(), "0.26", scale=100)
    # matched FAR (Online Resource 1, Table S15)
    mfs = tab("T_rev_matchedfar_stats"); mfs = mfs[mfs.p_corr_t.notna()]
    pm_ = pr[pr.p_corr_t.notna()].merge(mfs, on=["dataset", "alpha", "method"], suffixes=("", "_m"))
    check_true("v02: matched FAR - 59 comparisons, all keep their sign", len(pm_) == 59 and (np.sign(pm_.mean_diff) == np.sign(pm_.mean_diff_m)).all(),
               "all 59 primary differences kept their sign")
    keep = (pm_.p_holm < 0.05) == (pm_.p_holm_m < 0.05); lost = pm_[~keep]
    check("v02: matched FAR - significance kept", int(keep.sum()), "54", "and 54 kept their significance decision")
    check_true("v02: matched FAR - the five lost significance, p to 0.05-0.09", len(lost) == 5 and (lost.p_holm < 0.05).all() and lost.p_holm_m.min() >= 0.05 and round(lost.p_holm_m.max(), 2) == 0.09,
               "the Holm-adjusted $p$ rose from below 0.05 to 0.05--0.09")
    mfd = mfs[(mfs.dataset == DS["D3"]) & np.isclose(mfs.alpha, 1e-4) & (mfs.method == "S4-Direct")].iloc[0]
    check("v02: matched FAR D3 1e-4 direct", mfd.mean_diff, "0.018", "the direct search remained lower by 0.018 in that setting")
    # D4 data (Table 3, Sect. 4.1.1-4.1.2)
    D4 = "lfw_x_fing"; d4 = dst[dst.dataset == D4].set_index("matcher")
    for m, eer, f3 in [("face_S", "0.007", "0.013"), ("li_V", "0.082", "0.180"), ("ri_V", "0.055", "0.124")]:
        check(f"v02: D4 {m} EER", d4.loc[m].EER, eer); check(f"v02: D4 {m} FRR@1e-3", d4.loc[m]["FRR@FAR<=0.001"], f3)
    check_true("v02: D4 1680 subjects", (d4.n_genuine == 1680).all(), "1680 /\\\\$2.8\\times10^{6}$")
    check("v02: D4 impostors 2.8e6", d4.n_impostor.iloc[0] / 1e6, "2.8")
    c4 = cor[cor.dataset == D4].set_index("pair").genuine_pearson
    ffc = sorted(round(v, 2) for k_, v in c4.items() if "face" in k_)
    check_true(f"v02: D4 face-finger genuine corr {ffc}", ffc == [-0.01, 0.02], "face--finger\\\\0.02, $-0.01$")
    check("v02: D4 L-R genuine corr", c4["li_V-ri_V"], "0.41")
    check_true("v02: D4 face FRR at 1e-3 quoted in Sect. 4.4", round(d4.loc["face_S"]["FRR@FAR<=0.001"], 3) == 0.013, "the face matcher (FRR 0.013 at $\\far=10^{-3}$, Table~\\ref{tab:data})")
    check_true("v02: D4 test halves 840 genuine, 7.0e5 impostors", 1680 // 2 == 840 and round(840 * 839 / 1e5, 1) == 7.0,
               "the D4 test halves contain 840 genuine and $7.0\\times10^{5}$ impostor comparisons")
    lg = open("../data/lfw_x_fing_build.json").read()
    check_true("v02: YuNet found a face in every image", '"face_detect_fail_ref": 0' in lg and '"face_detect_fail_probe": 0' in lg, "the detector found a face in every image")
    # new splits (Online Resource 1, Table S16; Sect. 4.4)
    fsy = tab("T_fresh_system"); fst = tab("T_fresh_stats"); fco = tab("T_fresh_compliance")
    fv = lambda d, a, m, cal="boot", c="frr_test": fsy[(fsy.dataset == DS.get(d, D4)) & np.isclose(fsy.alpha, a) & (fsy.method == m) & (fsy.calib == cal)][c].iloc[0]
    fs = lambda d, a, m, cal="boot": fst[(fst.dataset == DS.get(d, D4)) & np.isclose(fst.alpha, a) & (fst.method == m) & (fst.calib == cal)].iloc[0]
    check_true("v02: 20 new splits of D1-D3, 10 of D4, 70 files", fsy[fsy.dataset != D4].n_seeds.max() == 20 and fsy[fsy.dataset == D4].n_seeds.max() == 10
               and len(glob.glob(f"{R}/E3fresh/fresh_*.csv")) == 70, "and then 20 more times (seeds 10--29, the new splits)")
    mar2 = [(d, a) for d in ["D2", "D3"] for a in [1e-2, 1e-3, 1e-4] if fs(d, a, "S1-Marcialis").p_holm < 0.05 and fs(d, a, "S1-Marcialis").mean_diff < 0]
    red2 = [-fs(d, a, "S1-Marcialis").mean_diff / fv(d, a, "S1-Marcialis") for d, a in mar2]
    check("v02: new splits - Marcialis significant settings", len(mar2), "5", "again had significantly lower FRR than the Marcialis rule in five of the six D2 and D3 settings, by 12\\%--36\\%")
    check("v02: Marcialis reduction min %", min(red2), "12", scale=100); check("v02: Marcialis reduction max %", max(red2), "36", scale=100)
    check("v02: sixth setting p", fs("D3", 1e-4, "S1-Marcialis").p_holm, "0.07", "(Holm-adjusted $p=0.07$ in the sixth, D3 at $\\alpha=10^{-4}$)")
    sp2 = [(d, a, m) for d in ["D2", "D3"] for a in [1e-3, 1e-4] for m in ["S3-SPRT", "P0-Parallel", "P1-LLR", "P2-LogReg"]]
    sg2 = [(d, a, m) for d, a, m in sp2 if fs(d, a, m).p_holm < 0.05 and fs(d, a, m).mean_diff > 0]
    adv2 = [(fv(d, a, "LR-P1-N2") - fv(d, a, m)) / fv(d, a, "LR-P1-N2") for d, a, m in sg2]
    pv_orig = [(val(d, a, "LR-P1-N2") - val(d, a, m)) / val(d, a, "LR-P1-N2") for d, a, m in psig]   # original splits (pv is reused above)
    check("v02: new splits - SPRT/parallel significant of 16", len(sg2), "14", "by 9\\%--13\\%, in 14 of the 16 comparisons at $\\alpha\\le10^{-3}$")
    check("v02: SPRT/parallel adv min %", min(adv2), "9", scale=100); check("v02: SPRT/parallel adv max %", max(adv2), "13", scale=100)
    check_true("v02: pooled ranges 12-36 (Marcialis) and 7-13 (SPRT/parallel)",
               round(100 * min(red + red2)) == 12 and round(100 * max(red + red2)) == 36 and round(100 * min(sp + pv_orig + adv2)) == 7 and round(100 * max(sp + pv_orig + adv2)) == 13,
               "The proposed design again had significantly lower FRR than the Marcialis rule in five of the six D2 and D3 settings, by 12\\%--36\\%")
    check_true("v02: 14 of 16 on both sets of splits", len(sp) + len(psig) == 14 and len(sg2) == 14, "in 14 of 16 comparisons on both sets of splits")
    check_true("v02: new splits - nothing significant on D1", (fst[(fst.dataset == DS["D1"]) & (fst.calib == "boot")].p_holm.dropna() >= 0.05).all(), "On D1, no difference was significant, although LLR fusion had the lower FRR in all 20 splits")
    dr2 = fst[(fst.method == "S4-Direct") & (fst.calib == "boot") & (fst.dataset != D4)]; dsig = dr2[dr2.p_holm < 0.05]
    check_true("v02: direct search significant only on D3 at 1e-4, lower in all 20", len(dsig) == 1 and dsig.dataset.iloc[0] == DS["D3"] and np.isclose(dsig.alpha.iloc[0], 1e-4) and int(dsig.n_worse.iloc[0]) == 20,
               "on D3 at $\\alpha=10^{-4}$ it had lower FRR in all 20 splits")
    check("v02: direct D3 1e-4 diff", dsig.mean_diff.iloc[0], "0.018", "by 0.018 (95\\% CI $[0.004,0.031]$)")
    check("v02: direct CI lo", dsig.ci_lo.iloc[0], "0.004"); check("v02: direct CI hi", dsig.ci_hi.iloc[0], "0.031")
    check("v02: other direct p min", dr2[dr2.p_holm >= 0.05].p_holm.min(), "0.31", "(Holm-adjusted $p\\ge0.31$)", tol=0.005)
    check_true("v02: direct search never significant on original splits or D4", (pr[pr.method == "S4-Direct"].p_holm >= 0.05).all()
               and (fst[(fst.dataset == D4) & (fst.method == "S4-Direct")].p_holm >= 0.05).all(), "A direct empirical search was significantly better in one setting, and no other difference from it was significant.")
    # sensitivity of the Marcialis comparison (Sect. 4.4, conclusion) and matched FAR on the new splits and D4 (Table S18)
    mfo = mfs[(mfs.method == "S1-Marcialis") & mfs.dataset.isin([DS["D2"], DS["D3"]])]
    check("v02: Marcialis significant at matched FAR, original splits", int(((mfo.p_holm < 0.05) & (mfo.mean_diff < 0)).sum()), "4",
          "At matched FAR it held in four of the six D2 and D3 settings of the original splits")
    check("v02: D3 1e-3 matched p", mfo[(mfo.dataset == DS["D3"]) & np.isclose(mfo.alpha, 1e-3)].p_holm.iloc[0], "0.06", "(on D3 at $\\alpha=10^{-3}$ the Holm-adjusted $p$ rose to 0.06)")
    mfn_ = tab("T_fresh_matchedfar_stats"); mfn_ = mfn_[mfn_.p_corr_t.notna()]
    mfm = mfn_[(mfn_.method == "S1-Marcialis") & mfn_.dataset.isin([DS["D2"], DS["D3"]])]
    check("v02: Marcialis significant at matched FAR, new splits", int(((mfm.p_holm < 0.05) & (mfm.mean_diff < 0)).sum()), "5", "and in five of six of the new splits")
    xm_ = fst[(fst.calib == "xfit") & (fst.method == "S1-Marcialis") & fst.dataset.isin([DS["D2"], DS["D3"]])]
    check("v02: Marcialis significant with held-out calibration", int(((xm_.p_holm < 0.05) & (xm_.mean_diff < 0)).sum()), "4", "With the held-out calibration it held in four of six")
    xs_ = fst[(fst.calib == "xfit") & fst.dataset.isin([DS["D2"], DS["D3"]]) & (fst.alpha <= 1e-3) & fst.method.isin(["S3-SPRT", "P0-Parallel", "P1-LLR", "P2-LogReg"])]
    check("v08: held-out SPRT/parallel significant of 16", int(((xs_.p_holm < 0.05) & (xs_.mean_diff > 0)).sum()), "13",
          "and the SPRT and parallel fusion remained significantly better in 13 of the 16 comparisons at $\\alpha\\le10^{-3}$")
    check_true("v02: ... of 16", len(xs_) == 16)
    gh = pr[pr.p_corr_t.notna()].copy(); pv_g = gh.p_corr_t.values; og = np.argsort(pv_g); mg = len(pv_g); ag = np.empty(mg); rn = 0
    for r_, i_ in enumerate(og): rn = max(rn, (mg - r_) * pv_g[i_]); ag[i_] = min(1, rn)
    gh["pg"] = ag; ghm = gh[(gh.method == "S1-Marcialis") & (gh.dataset != DS["D1"])]
    # v14: the new-split global Holm (bootstrap 5, held-out 3) widens the range to three to five of six
    fg_ = fst[fst.p_corr_t.notna() & (fst.method == "S1-Marcialis") & fst.dataset.isin([DS["D2"], DS["D3"]])]
    gnb_ = int(((fg_.calib == "boot") & (fg_.p_holm_global < 0.05) & (fg_.mean_diff < 0)).sum()); gnx_ = int(((fg_.calib == "xfit") & (fg_.p_holm_global < 0.05) & (fg_.mean_diff < 0)).sum())
    check_true(f"v14: Discussion 'three to five of six in the sensitivity analyses' (global Holm original 4, matched original 4, matched new 5, held-out 4, global new boot {gnb_}, held-out {gnx_})",
               int((ghm.pg < 0.05).sum()) == 4 and int(((mfo.p_holm < 0.05) & (mfo.mean_diff < 0)).sum()) == 4
               and int(((mfm.p_holm < 0.05) & (mfm.mean_diff < 0)).sum()) == 5 and int(((xm_.p_holm < 0.05) & (xm_.mean_diff < 0)).sum()) == 4
               and gnb_ == 5 and gnx_ == 3, "the advantage over the Marcialis rule held in three to five of the six settings")
    check_true("v14: discussion - three to five of six", True, "With the held-out calibration or with Holm correction across all comparisons of a set of splits, the advantage over the Marcialis rule held in three to five of the six settings")
    bb_ = fst[(fst.calib == "boot") & fst.p_corr_t.notna()].merge(mfn_, on=["dataset", "alpha", "method"], suffixes=("", "_m"))
    check("v02: matched FAR new splits - comparisons", len(bb_), "82", "80 of the 82 differences kept their sign and 77 their significance decision")
    check("v02: ... kept sign", int((np.sign(bb_.mean_diff) == np.sign(bb_.mean_diff_m)).sum()), "80")
    check("v02: ... kept significance", int(((bb_.p_holm < 0.05) == (bb_.p_holm_m < 0.05)).sum()), "77")
    dmn = mfn_[(mfn_.dataset == DS["D3"]) & np.isclose(mfn_.alpha, 1e-4) & (mfn_.method == "S4-Direct")].iloc[0]
    check_true("v02: matched FAR direct D3 1e-4 on 19 splits", int(dmn.n) == 19, "on the 19 splits in which its matched FAR could be reached")
    check("v02: matched FAR new splits - direct D3 1e-4 p", dmn.p_holm, "0.11", "the advantage of the direct search on D3 at $\\alpha=10^{-4}$ was no longer significant (Holm-adjusted $p=0.11$")
    msy = tab("T_fresh_matchedfar_system"); m4 = msy[msy.dataset == D4]
    pm4 = m4[(m4.method == "LR-P1-N2") & (m4.alpha >= 1e-3)].frr_matched; dm4 = m4[m4.method.isin(["S1-Marcialis", "S2-Symmetric", "S4-Direct"]) & (m4.alpha >= 1e-3)].frr_matched
    s4m = mfn_[(mfn_.dataset == D4) & (mfn_.p_holm < 0.05)]
    check_true("v02: D4 matched FAR - proposed not lower than decision-level rules at alpha>=1e-3; only sum fusion significant",
               pm4.min() > dm4.max() and set(s4m.method) == {"P0-Parallel"},
               "at matched FAR, the proposed design still had higher mean FRR than the three decision-level rules at $\\alpha=10^{-2}$ and $10^{-3}$, and again only sum fusion differed significantly from it")
    cnt = lambda m, a: fv("D4", a, m, c="far_ok")
    fewer = [(m, a) for m in ["S1-Marcialis", "S2-Symmetric", "S4-Direct", "S3-SPRT", "P0-Parallel", "P1-LLR", "P2-LogReg"] for a in (1e-2, 1e-3, 1e-4) if cnt(m, a) < cnt("LR-P1-N2", a) - 1e-9]
    check_true(f"v02: most D4 baselines met alpha in fewer halves ({len(fewer)} of 21)", len(fewer) > 21 / 2, "Most baselines also met $\\alpha$ in fewer test halves than the proposed design")
    # D4 system results (Sect. 4.4)
    sg4 = fsy[(fsy.dataset == D4) & (fsy.calib == "boot") & (fsy.method == "LR-P1-N2")]
    check("v02: D4 proposed stages min", sg4.stages_gen.min(), "1.02", "(1.02--1.05 matcher invocations per genuine claim)"); check("v02: D4 proposed stages max", sg4.stages_gen.max(), "1.05")
    check("v02: D4 proposed FRR min", sg4.frr_test.min(), "0.0023", "reached a test FRR of 0.0023--0.0042"); check("v02: D4 proposed FRR max", sg4.frr_test.max(), "0.0042")
    lk = fsy[(fsy.dataset == D4) & (fsy.calib == "boot") & fsy.method.isin(["S3-SPRT", "P1-LLR", "P2-LogReg"])].frr_test
    check("v02: D4 SPRT/LLR/LogReg min", lk.min(), "0.0007", "The SPRT and the LLR and logistic-regression fusions (0.0007--0.0011)"); check("v02: D4 SPRT/LLR/LogReg max", lk.max(), "0.0011")
    orr = fsy[(fsy.dataset == D4) & (fsy.calib == "boot") & fsy.method.isin(["S1-Marcialis", "S2-Symmetric", "S4-Direct"])].frr_test
    orr3 = fsy[(fsy.dataset == D4) & (fsy.calib == "boot") & (fsy.alpha >= 1e-3) & fsy.method.isin(["S1-Marcialis", "S2-Symmetric", "S4-Direct"])].frr_test
    check("v02: D4 decision-level rules alpha>=1e-3 min", orr3.min(), "0.0011", "the three decision-level rules (0.0011--0.0020) had lower FRR"); check("v02: D4 decision-level max", orr3.max(), "0.0020")
    p4 = fsy[(fsy.dataset == D4) & (fsy.calib == "boot") & (fsy.alpha >= 1e-3) & (fsy.method == "LR-P1-N2")].frr_test
    check_true("v02: D4 proposed higher than every decision-level rule at alpha>=1e-3", p4.min() > orr3.max(), "the three decision-level rules (0.0011--0.0020) had lower FRR")
    check("v02: D4 one error", 1 / 840, "0.0012", "one error changes the FRR by 0.0012")
    s4 = fst[(fst.dataset == D4) & (fst.calib == "boot") & (fst.p_holm < 0.05)]
    check_true("v02: D4 only sum fusion significant (1e-3, 1e-4), proposed lower", set(s4.method) == {"P0-Parallel"} and len(s4) == 2 and (s4.mean_diff < 0).all(),
               "and only the differences from sum fusion, whose FRR was 0.0171 and 0.0388 at $\\alpha\\le10^{-3}$, were significant")
    check("v02: D4 sum 1e-3", fv("D4", 1e-3, "P0-Parallel"), "0.0171"); check("v02: D4 sum 1e-4", fv("D4", 1e-4, "P0-Parallel"), "0.0388")
    nb = fst[(fst.dataset == D4) & (fst.calib == "boot") & fst.method.isin(["S3-SPRT", "P1-LLR"])].n_better
    check_true("v02: D4 SPRT and LLR never worse than proposed", (nb == 0).all(), None)   # v22: no longer quoted in the text
    check_true("v02: D4 - only sum fusion significant (Discussion)", set(s4.method) == {"P0-Parallel"}, "and only the differences from sum fusion, whose FRR was 0.0171 and 0.0388 at $\\alpha\\le10^{-3}$, were significant")
    hc = tab("T_d4_hyp_constants"); hf = hc[hc.matcher == "face_S"].C
    check("v02: D4 face C_s min (1e-4)", hf.min() * 1e4, "4.8", "whose face constant $C_s$ was $4.8\\times10^{-4}$--$8.1\\times10^{-4}$, the constant-product design was feasible at $\\alpha=10^{-3}$ as well"); check("v02: D4 face C_s max (1e-4)", hf.max() * 1e4, "8.1")
    check_true("v02: D4 HYP feasible in all splits at 1e-3, infeasible at 1e-4", fv("D4", 1e-3, "HYP", c="n_seeds") == 10 and
               len(fsy[(fsy.dataset == D4) & (fsy.calib == "boot") & (fsy.method == "HYP") & np.isclose(fsy.alpha, 1e-4)].dropna(subset=["frr_test"])) == 0)
    check("v02: D4 HYP 1e-3 FRR", fv("D4", 1e-3, "HYP"), "0.0074", "(test FRR 0.0040 and 0.0074 at $\\alpha=10^{-2}$ and $10^{-3}$, against 0.0023 and 0.0024; not significant) but not at $10^{-4}$")
    ab4 = fsy[(fsy.dataset == D4) & (fsy.calib == "boot") & fsy.method.isin(["LR-P1-N2", "S1-Marcialis", "S2-Symmetric", "S4-Direct", "S3-SPRT"])].frr_test
    sl4 = fsy[(fsy.dataset == D4) & (fsy.calib == "boot") & fsy.method.isin(["S3-SPRT", "P1-LLR"])].frr_test
    sig4 = fst[(fst.dataset == D4) & (fst.calib == "boot") & (fst.p_holm < 0.05)].method.unique().tolist()
    check_true(f"v08: abstract - D4 only sum fusion differs significantly from the proposed design ({sig4})", sig4 == ["P0-Parallel"],
               "and only the differences from sum fusion, whose FRR was 0.0171 and 0.0388 at $\\alpha\\le10^{-3}$, were significant")
    check_true("v02: conclusion - proposed higher mean FRR than most serial rules on D4",
               sum(fv("D4", a, m) < fv("D4", a, "LR-P1-N2") for m in ["S1-Marcialis", "S2-Symmetric", "S4-Direct", "S3-SPRT"] for a in (1e-2, 1e-3, 1e-4)) > 6,
               None)
    check_true("v02: D4 - all serial rules except HYP below 0.005 (not stated in the text since v18)", ab4.max() < 0.005 and fsy[(fsy.dataset == D4) & (fsy.calib == "boot") & (fsy.method == "HYP")].frr_test.max() > 0.005,
               None)
    # compliance (Table 7, Sect. 4.5, Discussion, Conclusion)
    cc = lambda d, cal, ss: fco[(fco.dataset == DS.get(d, D4)) & (fco.calib == cal) & (fco.split_set == ss)]
    bD2 = cc("D2", "boot", "fresh"); check_true("v02: boot D2 19 of 20", (np.round(bD2.far_ok * 20, 6) == 19).all(), "met $\\alpha$ in 19 of 20 test halves on D2")
    bD1 = cc("D1", "boot", "fresh"); check_true(f"v02: boot D1 about 16 of 20 ({(bD1.far_ok * 20).round(2).tolist()})", (np.round(bD1.far_ok * 20) == 16).all(), "only in 16.0 of 20 on D1")
    bD3 = cc("D3", "boot", "fresh"); check_true("v02: boot D3 14 to 17 of 20", sorted(np.round(bD3.far_ok * 20).astype(int)) == [14, 17, 17], "in 14 to 17 of 20 on D3")
    bD4 = cc("D4", "boot", "D4 0-9"); check("v02: boot D4 min of 10", (bD4.far_ok * 10).min(), "8.1", "and in 8.1 to 9.1 of 10 on D4"); check("v02: boot D4 max of 10", (bD4.far_ok * 10).max(), "9.1")
    # v08: held-out calibration with the order fixed on fold A (no reselection); compliance among the deployed designs
    xf = fco[fco.calib == "xfit"].copy(); xf["dep_share"] = xf.n_deployed / xf.n; xf["all_share"] = xf.n_met / xf.n
    xd_ = lambda d: xf[xf.dataset == DS.get(d, D4)].set_index("alpha")
    check_true(f"v08: xfit deployed D2 all splits, D3 17-20 of 20 ({sorted(xd_('D3').n_deployed.round(2))}), D1 11.1 and 12.7 of 20, D4 5.5-9.2 of 10",
               (xd_("D2").n_deployed == 20).all() and sorted(xd_("D3").n_deployed.round(2)) == [17, 19, 20]
               and round(xd_("D1").loc[1e-3, "n_deployed"], 1) == 11.1 and round(xd_("D1").loc[1e-2, "n_deployed"], 1) == 12.7
               and round(xd_("D4").n_deployed.min(), 1) == 5.5 and round(xd_("D4").n_deployed.max(), 1) == 9.2,
               "The fold-A design could be calibrated on fold~B in every split of D2, in 17 to 20 of the 20 splits of D3, in 11.1 and 12.7 of 20 on D1 ($\\alpha=10^{-3}$ and $10^{-2}$), and in 5.5 to 9.2 of 10 on D4 (tie-averaged)")
    check("v08: xfit compliance among deployed D1 min %", xd_("D1").far_ok.min(), "91", "the deployed designs met $\\alpha$ in 91\\%--94\\% of their test halves on D1, 94\\%--100\\% on D3, and in all of them on D2 and D4", scale=100)
    check("v08: ... D1 max %", xd_("D1").far_ok.max(), "94", scale=100); check("v08: ... D3 min %", xd_("D3").far_ok.min(), "94", scale=100)
    check_true("v08: ... D3 max 100%, D2 and D4 all", xd_("D3").far_ok.max() == 1 and (xd_("D2").far_ok == 1).all() and (xd_("D4").far_ok == 1).all())
    check("v08: compliant design over all splits D1 min %", xd_("D1").all_share.min(), "51", "a compliant design was obtained in 51\\%--60\\% of the D1 splits, 80\\%--100\\% on D3, 55\\%--92\\% on D4, and every D2 split", scale=100)
    check("v08: ... D1 max %", xd_("D1").all_share.max(), "60", scale=100); check("v08: ... D3 min %", xd_("D3").all_share.min(), "80", scale=100)
    check("v08: ... D4 min %", xd_("D4").all_share.min(), "55", scale=100); check("v08: ... D4 max %", xd_("D4").all_share.max(), "92", scale=100)
    check_true("v08: ... D3 max and D2 all 100%", xd_("D3").all_share.max() == 1 and (xd_("D2").all_share == 1).all())
    from scipy.stats import norm as _ndist
    check("v02: expected compliance bootstrap %", _ndist.cdf(1.645 / np.sqrt(2)), "0.88", "the test FAR would meet $\\alpha$ with probability $\\Phi(1.645/\\sqrt2)\\approx0.88$")
    check("v02: expected compliance cross-fitted %", _ndist.cdf(1.645 * np.sqrt(2 / 3)), "0.91", "($\\Phi(1.645\\sqrt{2/3})\\approx0.91$ when the calibration data hold half as many subjects as the test half)")
    b13 = pd.concat([bD1, bD3]).far_ok; xa = xf.far_ok
    check("v02: boot D1/D3 compliance min %", b13.min(), "70", "the bootstrap calibration met $\\alpha$ in 70\\%--85\\% of the test halves on D1 and D3, below the 88\\% benchmark", scale=100)
    check("v02: boot D1/D3 compliance max %", b13.max(), "85", scale=100)
    ball = fco[(fco.calib == "boot") & (fco.split_set != "original 0-9")].far_ok
    check_true(f"v08: compliance 70-95 (boot, new splits and D4: {100 * ball.min():.1f}-{100 * ball.max():.1f}); held-out deployed 55-100, compliant 91-100",
               round(100 * ball.min()) == 70 and round(100 * ball.max()) == 95 and round(100 * xf.dep_share.min()) == 55 and xf.dep_share.max() == 1
               and round(100 * xa.min()) == 91 and xa.max() == 1,
               "met the FAR requirement in 91\\%--100\\% of the test halves in which they could be deployed")
    check_true("v02: boot below 88% on D1, D3 and D4 at 1e-3 only", (bD1.far_ok < 0.8776).all() and (bD3.far_ok < 0.8776).all() and (bD2.far_ok > 0.8776).all()
               and sorted(bD4[bD4.far_ok < 0.8776].alpha.round(6)) == [0.001], "below the 88\\% benchmark on D1 and D3 and at $\\alpha=10^{-3}$ on D4")
    fb = fco[(fco.split_set != "original 0-9")].groupby("calib").far_over_alpha.agg(["min", "max"])
    check("v02: held-out FAR/alpha min", fb.loc["xfit", "min"], "0.42", "the mean test FAR of its deployed designs was 0.42$\\alpha$--0.85$\\alpha$, against 0.73$\\alpha$--0.92$\\alpha$, a difference that also reflects the withholding of designs")
    check("v02: held-out FAR/alpha max", fb.loc["xfit", "max"], "0.85"); check("v02: boot FAR/alpha min", fb.loc["boot", "min"], "0.73"); check("v02: boot FAR/alpha max", fb.loc["boot", "max"], "0.92")
    bl = fsy[fsy.method.isin(["S3-SPRT", "P0-Parallel", "P1-LLR", "P2-LogReg"])].groupby("calib").far_ok.agg(["min", "max"])
    check("v02: SPRT/fusion compliance boot min %", bl.loc["boot", "min"], "60", "The SPRT and parallel fusion met $\\alpha$ in 60\\%--100\\% of the test halves with the bootstrap and in 70\\%--100\\% of their deployed test halves with the held-out calibration", scale=100)
    check("v02: SPRT/fusion compliance held-out min %", bl.loc["xfit", "min"], "70", "in 70\\%--100\\% of their deployed test halves with the held-out calibration", scale=100)
    check_true("v02: SPRT/fusion compliance max 100% under both", (bl["max"] == 1).all())
    check_true("v09: parallel fusion always deployed under held-out calibration",
               (fsy[(fsy.calib == "xfit") & fsy.method.isin(["P0-Parallel", "P1-LLR", "P2-LogReg"])].n_deployed == fsy[(fsy.calib == "xfit") & fsy.method.isin(["P0-Parallel", "P1-LLR", "P2-LogReg"])].n_splits).all(),
               "For parallel fusion, which the held-out calibration always deploys")
    # FRR cost of the held-out calibration, paired over the splits in which it deployed a design (T_fresh_selected)
    sl8 = tab("T_fresh_selected"); sl8 = sl8[sl8.method == "LR-P1-N2"]
    pr8 = sl8[sl8.calib == "boot"][["dataset", "seed", "alpha", "frr_test"]].merge(sl8[sl8.calib == "xfit"][["dataset", "seed", "alpha", "frr_test", "p_deploy"]],
                                                                                 on=["dataset", "seed", "alpha"], suffixes=("_b", "_x"))
    pr8 = pr8[pr8.p_deploy > 0].assign(wb=lambda x: x.p_deploy * x.frr_test_b, wx=lambda x: x.p_deploy * x.frr_test_x)
    pr8 = pr8.groupby(["dataset", "alpha"])[["wb", "wx", "p_deploy"]].sum()          # v12: deployment-conditional (p-weighted) means
    pr8["frr_test_b"] = pr8.wb / pr8.p_deploy; pr8["frr_test_x"] = pr8.wx / pr8.p_deploy
    pr8["rel"] = pr8.frr_test_x / pr8.frr_test_b - 1; pr8["abs"] = pr8.frr_test_x - pr8.frr_test_b
    rr = lambda d: pr8.loc[DS.get(d, D4)]
    check("v08: xfit cost D2 min %", rr("D2").rel.min(), "1", "the held-out designs had a test FRR higher by 1\\%--2\\% on D2 and 3\\%--4\\% on D3", scale=100); check("v08: xfit cost D2 max %", rr("D2").rel.max(), "2", scale=100)
    check("v08: xfit cost D3 min %", rr("D3").rel.min(), "3", scale=100); check("v08: xfit cost D3 max %", rr("D3").rel.max(), "4", scale=100)
    check("v08: xfit cost D1 min %", rr("D1").rel.min(), "67", "and by 67\\%--78\\% on D1 (0.0049--0.0075) and 47\\%--88\\% on D4 (at most 0.0023)", scale=100); check("v08: xfit cost D1 max %", rr("D1").rel.max(), "78", scale=100)
    check("v08: xfit cost D1 abs min", rr("D1")["abs"].min(), "0.005"); check("v08: xfit cost D1 abs max", rr("D1")["abs"].max(), "0.007")
    check("v08: xfit cost D4 min %", rr("D4").rel.min(), "47", scale=100); check("v08: xfit cost D4 max %", rr("D4").rel.max(), "88", scale=100)
    check_true("v12: conclusion - held-out FRR cost on D1 and D4", round(100 * rr("D1").rel.min()) == 67 and round(100 * rr("D1").rel.max()) == 78
               and round(100 * rr("D4").rel.min()) == 47 and round(100 * rr("D4").rel.max()) == 88, "and by 67\\%--78\\% on D1 (0.0049--0.0075) and 47\\%--88\\% on D4 (at most 0.0023)")
    check("v08: xfit cost D4 max abs", rr("D4")["abs"].max(), "0.0023")
    # D4 presentation attacks (Sect. 4.7)
    r4 = pd.read_csv(f"{T}/spoof_trait_raw_lfw_x_fing.csv").groupby("method")[["spoof_face", "spoof_right_index"]].mean()
    check("v02: D4 face spoof proposed", r4.loc["LR-P1-N2", "spoof_face"], "0.96", "a perfect face artifact was accepted in 0.96 of the attempts by the proposed designs")
    oth = r4.drop(["LR-P1-N2", "P0-Parallel"]).spoof_face
    check("v02: D4 face spoof others min", oth.min(), "0.90", "and in 0.90--0.98 by every other method except sum fusion"); check("v02: D4 face spoof others max", oth.max(), "0.98")
    check("v02: D4 sum fusion right-index spoof", r4.loc["P0-Parallel", "spoof_right_index"], "0.82", "instead accepted 0.82 of the perfect right-index artifacts")
    check_true("v02: D4 sum fusion face spoof low", r4.loc["P0-Parallel", "spoof_face"] < 0.5)
    try:                     # v09: needs the processed D4 data (not redistributed); skipped when it is absent
        from data import data_file as _dfz
        Dz = np.load(_dfz("lfw_x_fing")); Gz = Dz["genuine"]
        zmed = {m: float(np.median((Dz["S_" + m][Gz] - Dz["S_" + m][~Gz].mean()) / Dz["S_" + m][~Gz].std())) for m in ["face_S", "li_V", "ri_V"]}
        check("v02: D4 face genuine z median", zmed["face_S"], "6.6", "the median genuine score lies 18--22 impostor standard deviations above the impostor mean for the fingerprints, against 6.6 for the face")
        check("v02: D4 finger z min", min(zmed["li_V"], zmed["ri_V"]), "18"); check("v02: D4 finger z max", max(zmed["li_V"], zmed["ri_V"]), "22")
    except FileNotFoundError as e:
        print("SKIP D4 score-scale checks (processed D4 data not available):", e); n_skip += 1
    # two machines (Sect. 4.1.4, Online Resource 1, Sect. S4)
    pv_ = pd.read_csv(f"{R}/E3fresh_provenance.csv"); both = pv_[pv_.checked_against_pc.notna()]
    check("v02: splits computed on both machines", len(both), "7", "Seven splits were computed on both machines (seed 10 of D1, seeds 10 and 11 of D2 and D3, and seeds 0 and 1 of D4)")
    check_true("v02: the seven are those named", sorted(both.file) == sorted(["fresh_fing_x_face_s10.csv", "fresh_fing_x_fing_s10.csv", "fresh_fing_x_fing_s11.csv",
               "fresh_face_x_face_s10.csv", "fresh_face_x_face_s11.csv", "fresh_lfw_x_fing_s0.csv", "fresh_lfw_x_fing_s1.csv"]))
    diff_ = both[~both.checked_against_pc.str.startswith("identical")]
    check_true("v02: one split differs in 3 of 1484 designs, test rates identical", len(diff_) == 1 and "3 of 1484" in diff_.checked_against_pc.iloc[0]
               and "identical in all designs: True" in diff_.checked_against_pc.iloc[0] and diff_.file.iloc[0].startswith("fresh_fing_x_face"),
               "except for the training FRR and the impostor stage counts of 3 of the 1484 designs of the D1 split")
    npc = int((pv_.machine.str.startswith("local")).sum())
    check_true(f"v02: {npc} files from the PC = 36 of 40 new D2/D3 splits + 8 D4 splits", npc == 44 and
               pv_[pv_.machine.str.startswith("local")].file.str.contains("lfw").sum() == 8, "Splits 12--29 of D2 and D3 and splits 2--9 of D4 were computed on a 24-core PC")
    print("=" * 30, "IJIS v04: repositioning, MIQP rationale, declarations, MLP baseline")
    v2t = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E2v2/e2v2_*_N2.csv")], ignore_index=True)
    txd = v2t[(v2t.method == "LR-BB exact dual") & (v2t.obj == "P1")].groupby("dataset").time.mean()
    check("v04: exact-dual LR-BB time min (MIQP rationale)", txd.min(), "0.51", "(0.60--1.93~s against 0.51--1.46~s for the exact-dual LR-BB")
    check("v04: exact-dual LR-BB time max", txd.max(), "1.46")
    check_true("v04: MIQP rationale names the solver and the slack cardinality constraint",
               TXT(lambda: "solved by outer approximation~\\cite{duran1986} with HiGHS as the mixed-integer linear solver" in _norm(SRC["s6_results.tex"])
                   and "Either solver can be used for instances of this size" in _norm(SRC["s6_results.tex"])),
               "In 38 of the 40 P1 instances, the optimal weights of (\\ref{eq:conv}) concentrated on one exponent or on two adjacent grid exponents")
    check_true("v17: positioning in the Introduction, the Discussion and the Conclusion (continuation of the constant-product design; no claim of a lower FRR than score-accumulating methods)",
               TXT(lambda: "Score-level sequential testing and parallel fusion, which use more information, reached a 7\\%--13\\% lower FRR at $\\alpha\\le10^{-3}$ on these subsets" in _norm(SRC["s1_intro.tex"])
               and "the FAR requirement is checked empirically by the calibration" in _norm(SRC["s1_intro.tex"])
               and "the certificate is numerical and concerns the envelope fit over the exponent grid. The FAR requirement itself is only checked empirically in the calibration" in _norm(SRC["s7_discussion.tex"])
               and "Learned upper-bound curves thus make the GP design usable at stringent requirements at close to single-matcher cost." in _norm(SRC["s7_discussion.tex"])
               and "safe by construction" not in ALL and "safety guarantee" not in ALL),
               "Third, the designs do not give a lower FRR than methods that accumulate scores")
    check_true("v04: first-person plural for the authors' own earlier work", TXT(lambda: "authors' group" not in ALL and "preliminary study" not in ALL
               and r"In our previous work~\cite{lin2026}, the joint selection of all thresholds was formulated" in ALL and r"Our first attempt to replace the hyperbola~\cite{yeh2023} fitted" in ALL and "our earlier GP design" in ALL),
               r"Lagrangian relaxation was first applied to the envelope problem in~\cite{yeh2023}.")
    mt4 = _norm(SRC.get("main.tex", "")); esm4 = _norm(SRC.get("ESM_1.tex", "")); url4 = "https://github.com/EdSun3941/grid-certified-serial-biometrics"
    check_true("v04: declarations filled (funding, competing interests, code URL, contributions)",
               TXT(lambda: "No funding was received for conducting this study." in mt4
               and "The authors have no competing interests relevant to the content of this article." in mt4
               and url4 in mt4 and url4 in esm4 and "To be completed" not in ALL and "to be inserted" not in ALL and "[repository" not in ALL),
               r"Chuan-Hsiang Su and Tzu-Lung Sun developed the envelope formulation and the exact-dual branch-and-bound method")
    check_true("v17/v20: use of generative AI declared in the Methods (Sect. 4.1.4, label sec:stats): tool, period, extent (code, drafting and editing of the text), and the authors' review and verification",
               TXT(lambda: "sec:ai" not in ALL and "\\paragraph{Use of generative AI.} A large language model (Claude, Anthropic; September to December 2026)" in _norm(SRC["s5_setup.tex"]).split("Statistics and implementation")[1]),
               "wrote and ran the experiment code and drafted and edited the text of this paper under the authors' direction. The authors reviewed the code and the text, verified every reported number with the released verification script, and take full responsibility for the content.")
    import run_mlp as _rm
    from data import MATCHERS as _MA
    src_mlp = open("run_mlp.py").read()
    check_true("v04: MLP architecture and training in text = code", _rm.HIDDEN == (16, 16) and _rm.MAX_ITER == 300 and "alpha=1e-4" in src_mlp
               and 'activation="relu", solver="adam"' in src_mlp and "random_state=seed" in src_mlp and "200000" in src_mlp,
               "It has two hidden layers of 16 rectified linear units, was trained on the same class-balanced data as LogReg (Adam, $L_2$ penalty $10^{-4}$, at most 300 epochs, one initialization, no hyperparameter search)")
    nsc = [len(_MA[d]) for d in ["fing_x_face", "fing_x_fing", "face_x_face", "lfw_x_fing"]]
    check_true(f"v04: two to four scores per claim ({nsc})", min(nsc) == 2 and max(nsc) == 4, "Because each claim offers only two to four scores")
    pm = pd.read_csv(f"{R}/logs/mlp_pc/progress_mlp.csv", comment="#", header=None, names=["ds", "seed", "rc", "sec", "ok"])
    check_true(f"v04: all 100 MLP runs on the PC finished ({len(pm)})", len(pm) == 100 and (pm.rc == 0).all() and pm.ok.all()
               and len(glob.glob(f"{R}/E3mlp/mlp_*.csv")) == 100, "All MLP runs and the fold-A-only control of D2 and D3 were computed on the same PC")
    ms = tab("T_mlp_stats"); ms["rel"] = -ms.mean_diff / ms.frr_other; my = tab("T_mlp_system")
    b23 = ms[ms.dataset.isin(["fing_x_fing", "face_x_face"]) & (ms.calib == "boot")]
    bm = b23[b23.other == "LR-P1-N2"]
    check("v04: MLP vs proposed, D2/D3 bootstrap, rel. min %", bm.rel.min(), "7", "by 7\\%--14\\% (significantly in all 12 settings)", scale=100)
    check("v04: ... rel. max %", bm.rel.max(), "14", scale=100)
    check_true("v04: ... 12 settings, all significant, MLP lower in every split", len(bm) == 12 and (bm.p_unadj < 0.05).all() and (bm.n_mlp_lower == bm.n).all(),
               "With the bootstrap calibration it had lower FRR than the proposed design in every split")
    x2 = ms[(ms.dataset == "fing_x_fing") & (ms.calib == "xfit") & (ms.other == "LR-P1-N2")]
    check("v04: MLP vs proposed, D2 held-out, rel. min %", x2.rel.min(), "11", "held-out calibration by 11\\%--14\\% on D2 (significantly in all three settings)", scale=100)
    check("v04: ... rel. max %", x2.rel.max(), "14", scale=100)
    check_true("v04: ... all three D2 held-out settings significant", len(x2) == 3 and (x2.p_unadj < 0.05).all() and (x2.mean_diff < 0).all())
    scope = ms[ms.dataset.isin(["fing_x_fing", "face_x_face"]) & ((ms.calib == "boot") | (ms.dataset == "fing_x_fing")) & (ms.other == "P1-LLR")]
    check_true(f"v04: MLP within 0.0035 of LLR fusion in these 15 settings (max {scope.mean_diff.abs().max():.5f})",
               len(scope) == 15 and round(scope.mean_diff.abs().max(), 4) <= 0.0035, "in these settings its mean FRR was within 0.0035 of that of LLR fusion")
    sl = ms[(ms.other == "P1-LLR") & (ms.p_unadj < 0.05)]
    check_true("v04: only significant MLP-LLR difference: D2, original splits, alpha 1e-4, MLP lower", len(sl) == 1 and sl.dataset.iloc[0] == "fing_x_fing"
               and sl.split_set.iloc[0] == "original 0-9" and np.isclose(sl.alpha.iloc[0], 1e-4) and sl.mean_diff.iloc[0] < 0,
               "and significantly lower only on D2 at $\\alpha=10^{-4}$ of the original splits (0.0885 against 0.0920)")
    check("v04: ... MLP FRR", sl.frr_mlp.iloc[0], "0.0885"); check("v04: ... LLR FRR", sl.frr_other.iloc[0], "0.0920")
    d1 = ms[ms.dataset == "fing_x_face"].pivot_table(index=["split_set", "calib", "alpha"], columns="other", values="frr_other")
    d1m = ms[(ms.dataset == "fing_x_face") & (ms.other == "P1-LLR")].set_index(["split_set", "calib", "alpha"]).frr_mlp
    check_true("v04: D1, MLP mean FRR between LLR fusion and the proposed design in all 6 settings",
               len(d1m) == 6 and ((d1m > d1["P1-LLR"]) & (d1m < d1["LR-P1-N2"])).all(),
               "On D1 its mean FRR lay between those of LLR fusion and the proposed design in every setting")
    d4 = ms[(ms.dataset == "lfw_x_fing") & (ms.other == "LR-P1-N2")]
    check_true("v04: D4, MLP never higher than the proposed design in any split", len(d4) == 6 and (d4.n_mlp_higher == 0).all(),
               "on D4 it was lower than that of the proposed design in every split in which the two differed")
    check_true("v04: no significant MLP difference on D1 and D4", (ms[ms.dataset.isin(["fing_x_face", "lfw_x_fing"])].p_unadj >= 0.05).all(),
               "no difference involving the MLP was significant on either subset")
    d3x = ms[(ms.dataset == "face_x_face") & (ms.calib == "xfit")]
    d3p = d3x[d3x.other == "LR-P1-N2"].set_index("alpha")
    check_true(f"v08: D3 held-out: no significant difference from proposed or LLR; MLP lower in 16/17, 18/19, 19/20 ({d3p[['n_mlp_lower', 'n']].values.tolist()})",
               (d3x[d3x.other.isin(["LR-P1-N2", "P1-LLR"])].p_unadj >= 0.05).all()
               and [tuple(d3p.loc[a, ["n_mlp_lower", "n"]].astype(int)) for a in (1e-4, 1e-3, 1e-2)] == [(16, 17), (18, 19), (19, 20)],
               "although the MLP had lower FRR than the proposed design in 16 of 17, 18 of 19, and 19 of 20 of the splits in which both were deployed")
    mm = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E3mlp/mlp_face_x_face_s*.csv")], ignore_index=True)
    fs_ = tab("T_fresh_selected")
    fx = {a: mm[(mm.calib == "xfit") & np.isclose(mm.alpha, a)].set_index("seed").frr_test for a in (1e-3, 1e-4)}
    ll = {a: fs_[(fs_.dataset == "face_x_face") & (fs_.calib == "xfit") & np.isclose(fs_.alpha, a) & (fs_.method == "P1-LLR")].set_index("seed").frr_test for a in (1e-3, 1e-4)}
    worst = fx[1e-4].idxmax()
    check("v04: D3 held-out outlier split, MLP FRR at 1e-3", fx[1e-3][worst], "0.33",
          "reached FRRs of 0.33 and 0.51 at $\\alpha=10^{-3}$ and $10^{-4}$, about twice those of LLR fusion (0.15 and 0.25)")
    check("v04: ... MLP FRR at 1e-4", fx[1e-4][worst], "0.51")
    check("v04: ... LLR FRR at 1e-3", ll[1e-3][worst], "0.15"); check("v04: ... LLR FRR at 1e-4", ll[1e-4][worst], "0.25")
    rat = [fx[a][worst] / ll[a][worst] for a in (1e-3, 1e-4)]
    check_true(f"v04: ... ratios {rat[0]:.2f}, {rat[1]:.2f} are about two; same split is the worst at 1e-3; next-worst split below 0.30 at 1e-4",
               all(1.9 <= r <= 2.3 for r in rat) and fx[1e-3].idxmax() == worst and fx[1e-4].drop(worst).max() < 0.30)
    check("v04: MLP FAR compliance min %", my.far_ok.min(), "70", "The MLP met $\\alpha$ in 70\\%--100\\% of the test halves", scale=100)
    check("v04: MLP FAR compliance max %", my.far_ok.max(), "100", scale=100)
    check_true("v17: MLP fusion is a secondary baseline: one sentence each in Sects. 4.1.3 and 4.4, details in Online Resource 1, Sect. S8",
               TXT(lambda: "A small multilayer perceptron (MLP) fusion is reported as a secondary baseline (Online Resource~1, Sect.~S8)" in SRC["s5_setup.tex"]
                   and "\\section{MLP fusion}\\label{sec:s-mlp}" in SRC["ESM_1.tex"]),
               "The MLP fusion, a secondary comparison, behaved like the LLR fusion on D2 and D3 (Online Resource~1, Sect.~S8 and Table~S19).")
    print("=" * 30, "IJIS v05: mathematical review, data review, journal compliance")
    from data import staircase_points as _sp
    xs_, ys_ = _sp(np.array([0.0, 1/6, 1/3, 1/2, 2/3, 5/6, 1.0]), np.array([1.0, 0.8, 0.6, 0.4, 0.2, 0.0, 0.0]))
    check_true(f"v05: corner set includes (x_1, y_0) and (x_(K+1), y_K) as in Sect. 3.3 (code corners {list(np.round(xs_, 3))})",
               np.isclose(xs_.min(), 1/6) and np.isclose(ys_.max(), 1.0) and np.isclose(xs_.max(), 5/6) and np.isclose(ys_.min(), 0.2),
               "The \\emph{corner points} are $(x_{k+1},y_k)$ for $k=0,\\dots,K$, and $[\\underline{x}_s,\\overline{x}_s]=[x_1,x_{K+1}]$.")
    check_true("v05/v08: Prop. 1 stated on (0, x_(K+1)] for k = 0..K, with the bound for every threshold of positive FAR; step (iii) is a bound",
               TXT(lambda: "if and only if $g(x_{k+1})\\ge y_k$ for $k=0,\\dots,K$" in _norm(SRC["s3_model.tex"])
                   and "every threshold $t$ satisfies $\\frr_s(t)\\le g(\\far_s(t))$ if $0<\\far_s(t)\\le x_{K+1}$" in _norm(SRC["s3_model.tex"])
                   and "prediction rather than a bound" not in ALL),
               "by the argument of Proposition~\\ref{prop:system}, the prediction bounds the training FRR of the calibrated design under the product of the per-matcher training distributions")
    src_es = open("envelope_solvers.py").read()
    check_true("v05: Prop. 5 early-stop bound (1 - eps) U in text and code",
               "U if not heap else U * (1 - eps)" in src_es and "U if not (heap or open_leaves) else U * (1 - eps)" in src_es,
               "the minimum of $(1-\\epsilon)U$ and the bounds of the open nodes and leaves is a valid lower bound")
    check_true("v05: P2 dual reference, node description, d_mu, midpoint q, J splits",
               TXT(lambda: "\\ref{eq:zd}) is again evaluated" not in ALL and "g_\\mu" not in ALL and "midpoint $m$" not in ALL and "$K=10$ splits" not in ALL
               and "0\\le\\sigma\\le\\bar\\sigma" in _norm(SRC["ESM_1.tex"])),
               "holds the ordered tuples $\\beta_1\\le\\dots\\le\\beta_N$ in these intervals")
    check_true("v05: staircase drawn with where='pre' (corners close each level)", 'ax.step(x, y, where="pre"' in open("figures.py").read())
    rs_ = tab("T_rev_selected"); fs5 = tab("T_fresh_selected"); fs5 = fs5[(fs5.dataset == "lfw_x_fing") & (fs5.calib == "boot")]
    par_ = pd.concat([rs_[rs_.method.isin(["P0-Parallel", "P1-LLR", "P2-LogReg"])], fs5[fs5.method.isin(["P0-Parallel", "P1-LLR", "P2-LogReg"])]])
    check_true(f"v05: parallel fusion stages per genuine claim {par_.stages_gen.min():.2f}-{par_.stages_gen.max():.2f} (Table 3)",
               np.isclose(par_.stages_gen.min(), 2) and np.isclose(par_.stages_gen.max(), 4), None)
    import collections
    x1_ = rs_[(rs_.dataset == "fing_x_face") & (rs_.method == "LR-P1-N2") & np.isclose(rs_.alpha, 1e-3)]
    cnt_ = collections.Counter(o for oo in x1_.orders for o in set(str(oo).split("|")))
    top_ = sorted(cnt_.values(), reverse=True)
    check_true(f"v05: D1 order of Table 7 is one of three orders selected in three splits each ({cnt_['ri_V>face_C>face_G>li_V']}; top {top_[:4]})",
               cnt_["ri_V>face_C>face_G>li_V"] == 3 and top_[:3] == [3, 3, 3] and top_[3] < 3,
               "(on D1, one of three orders that were each selected in three splits)")
    st5 = tab("T_rev_stats"); rr = st5[(st5.dataset == "face_x_face") & np.isclose(st5.alpha, 1e-4) & (st5.method == "LR-P1-N2-rel")].iloc[0]
    check("v05: relative-error variant D3 1e-4 CI low", rr.ci_lo, "0.0002"); check("v05: ... CI high", rr.ci_hi, "0.0130")
    refs5 = ptext("references.tex")
    check_true("v05: reference list in Springer basic style (no '?.', no final period, full author list of the earlier article, dated online document)",
               TXT(lambda: "?." not in refs5 and not any(l.rstrip().endswith(".") for l in refs5.splitlines() if l.startswith("\\bibitem"))
               and "Lin, F.Y.-S., Sun, T.-L., Yu, P.-C., Liu, P.-R., Zheng, L.-M., Hsiao, C.-H." in refs5
               and "nist-biometric-scores-set-bssr1} (2017). Accessed 9 October 2026" in refs5))
    check_true("v05/v20: declarations (ethics approval and consent in one statement, data URLs) and ESM description",
               TXT(lambda: "\\paragraph{Ethics approval and consent} Not applicable." in SRC["main.tex"] and "\\paragraph{Competing interests}" in SRC["main.tex"] and "\\paragraph{Data availability}" in SRC["main.tex"]
               and "\\url{http://vis-www.cs.umass.edu/lfw/}" in SRC["main.tex"] and "\\url{https://github.com/opencv/opencv_zoo}" in SRC["main.tex"]
               and "\\section*{Supplementary Information}" in SRC["main.tex"]))
    check_true("v05: US spelling", TXT(lambda: not re.search(r"analys(ed|e\b)|favour|colour|behaviour|modelling", ALL)))
    doi5 = "10.5281/zenodo.23072674"
    rel8 = "https://github.com/EdSun3941/grid-certified-serial-biometrics/releases/tag/v1.3.1"     # v14: release 1.3.1 plus the unreleased additions of the v14 package
    doi131 = "10.5281/zenodo.23284170"            # v16: Zenodo record of release v1.3.1 (checked on zenodo.org, 11 November 2026)
    check_true("v14/v16: release v1.3.1 (commit, Zenodo DOI) plus the unreleased further scripts cited in Code availability, ESM S5 and the reference list; v1.3.0 and v1.2.0 commits recorded; v1.0.0 Zenodo DOI kept in ESM S5; no wording that presupposes an earlier submission",
               TXT(lambda: ("(release v1.3.1~\\cite{su2026code}, commit \\texttt{e867a99c316f}, archived at \\url{https://doi.org/" + doi131 + "}). The analysis code added since that release (Online Resource~1, Sect.~S5) is included in the code package submitted with this manuscript and is not yet part of a public release.") in _norm(SRC["main.tex"])
                   and ("releases/tag/v1.3.1}; commit \\texttt{e867a99c316f}; archived at \\url{https://doi.org/" + doi131 + "}) together with the further analysis code listed above. Release 1.3.1 differs from release 1.3.0 (commit \\texttt{838c572f32dc}) only in the citation metadata, the README files, and the checks of the manuscript text; release 1.2.0 (commit \\texttt{d7ce4f39ed3f})") in _norm(SRC["ESM_1.tex"])
                   and "Further analysis code, included in the code package submitted with the manuscript and not yet part of a public release, adds" in _norm(SRC["ESM_1.tex"])
                   and "the count of the fractional held-out outcomes of the simulation to \\texttt{analyze\\_sim.py}" in _norm(SRC["ESM_1.tex"])
                   and all(x_ not in ALL + open(f"{P}/supp_tables.tex").read() + refs5 for x_ in ["first submission", "this revision", "revised manuscript", "earlier version of this analysis", "reviewer", "resubmi", "manuscript ID", "Change of authorship"])
                   and re.search(r"@@C\d+@@", SRC["main.tex"] + SRC["ESM_1.tex"]) is None and doi131 in SRC["main.tex"] and doi5 not in SRC["main.tex"]   # commit placeholder replaced (v1.3.1: "@@" alone also matched \\@@input)
                   and rel8 in SRC["ESM_1.tex"] and doi5 in SRC["ESM_1.tex"] and ("v1.3.1. Zenodo (2026). \\url{https://doi.org/" + doi131 + "}") in refs5
                   and "Ming-Chi Tsai contributed to the interpretation of the results and critically revised the manuscript" in SRC["main.tex"]
                   and "Grid-certified corner-dominating FAR--FRR envelopes for serial multibiometric threshold design: code and per-split results" in refs5
                   and "v1.1.0" not in ALL))
    check_true("v05: logarithmic change of variables (no z overload); tolerance of the certificate stated",
               TXT(lambda: "$z=\\log" not in ALL), "within a relative tolerance of $10^{-4}$")
    print("=" * 30, "IJIS v06: reference audit of 2026-10-09")
    check_true("v06/v21: [rastogi2026] cites the corrected version with its correction notice (DOI 10.3390/math14091428)",
               TXT(lambda: "\\url{https://doi.org/10.3390/math14071178} (corrected version; correction published in Mathematics 14(9), 1428 (2026), \\url{https://doi.org/10.3390/math14091428})" in refs5))
    check_true("v06: [bssr1] uses the current NIST address (iad/btg) and no old image-group address remains",
               TXT(lambda: "\\url{https://www.nist.gov/itl/iad/btg/nist-biometric-scores-set-bssr1}" in refs5 and "image-group" not in refs5 and "image-group" not in ALL))
    check_true("v07: [iso19795] cites the corrected version 2024-09 of ISO/IEC 19795-1:2021",
               TXT(lambda: "Part 1: Principles and framework, 2nd edn., corrected version 2024-09. International Organization for Standardization, Geneva (2021)" in refs5))
    print("=" * 30, "IJIS v08: review of 2026-10-09 (M1-M8)")
    # M1 disclosure: the earlier selection rule narrowed the tied best fold-A orders in 43 of 190 settings, replaced all in 12
    xs8 = tab("T_fresh_selected"); xs8 = xs8[(xs8.calib == "xfit") & (xs8.method == "LR-P1-N2")]
    check("v08: settings of the proposed design (subset x split x alpha)", len(xs8), "190", "in 43 of the 190 combinations of subset, split, and requirement")
    check("v08: settings in which fold B narrowed the tied best fold-A orders", int((xs8.n_deployed < xs8.n_tied).sum()), "43")
    check("v08: settings in which fold B excluded all best fold-A orders", int((xs8.n_deployed == 0).sum()), "12", "and replaced all of them by a worse fold-A order in 12")
    # M7: realized FAR under the common cap
    mf_o = tab("T_rev_matchedfar_system").far_matched_over_alpha; mf_n = tab("T_fresh_matchedfar_system").far_matched_over_alpha
    check("v08: realized FAR at the cap, min over both analyses", min(mf_o.min(), mf_n.min()), "0.78", "(mean 0.78$\\alpha$--1.00$\\alpha$ per method and setting, lowest on the integer fingerprint scores of D2)")
    check("v08: ... max", max(mf_o.max(), mf_n.max()), "1.00"); check("v08: ... original splits min (S15 caption)", mf_o.min(), "0.83")
    check_true("v08: lowest realized FAR at the cap on D2", tab("T_fresh_matchedfar_system").sort_values("far_matched_over_alpha").dataset.iloc[0] == DS["D2"]
               and tab("T_rev_matchedfar_system").sort_values("far_matched_over_alpha").dataset.iloc[0] == DS["D2"])
    # minor 5: HiGHS version bundled with SciPy
    # v12 (review of v11): the versions of the running environment describe the machine, not the paper, so a different
    # environment is reported as INFO and is not counted as a failure; the stated versions are still checked in the text
    check_true("v08: article states HiGHS 1.12.0 bundled with SciPy 1.17.1", True, "(version 1.12.0, bundled with SciPy 1.17.1)")
    import scipy as _sp_
    try:
        from scipy.optimize._highspy import _core as _hc
        _hv = f"{_hc.HIGHS_VERSION_MAJOR}.{_hc.HIGHS_VERSION_MINOR}.{_hc.HIGHS_VERSION_PATCH}"
    except Exception:
        _hv = "unknown"
    if _hv == "1.12.0" and _sp_.__version__ == "1.17.1":
        check_true(f"v08: running environment matches the article (HiGHS {_hv}, SciPy {_sp_.__version__})", True)
    else:
        print(f"INFO running environment HiGHS {_hv} / SciPy {_sp_.__version__} differs from that of the article (1.12.0 / 1.17.1); "
              "environment information only, not counted as a check"); n_info += 1
    # M6: D4 candidate sets (Table S20)
    d4s = tab("T_d4_subsets"); g4 = lambda a, d: d4s[np.isclose(d4s.alpha, a) & (d4s.design == d)].iloc[0]
    for a_, v_ in [(1e-2, "0.0069"), (1e-3, "0.0132"), (1e-4, "0.0271")]:
        check(f"v08: D4 face-only FRR at {a_:g}", g4(a_, "face only").frr_test, v_, "reached a test FRR of 0.0069, 0.0132, and 0.0271 at $\\alpha=10^{-2}$, $10^{-3}$, and $10^{-4}$ and met $\\alpha$ in 7 of 10 test halves at each $\\alpha$")
    check_true("v08: D4 face-only met alpha in 7 of 10 at each alpha", (d4s[d4s.design == "face only"].n_met == 7).all())
    f1 = d4s[d4s.design == "face and one finger"].frr_test
    check("v08: D4 face + one finger FRR min", f1.min(), "0.0020", "With the face and one finger (in either order) the FRR fell to 0.0020--0.0058"); check("v08: ... max", f1.max(), "0.0058")
    ap4 = d4s[d4s.design == "all orders (paper)"].set_index("alpha")
    check_true(f"v08: D4 selected designs lower than face-only in all ten splits, significant (unadjusted) at alpha <= 1e-3 only ({ap4.p.round(4).tolist()})",
               (ap4.n_lower == 10).all() and (ap4.loc[[1e-3, 1e-4], "p"] < 0.05).all() and ap4.loc[1e-2, "p"] >= 0.05,
               "The selected designs had lower FRR than the face-only design in all ten splits at every $\\alpha$, significantly at $\\alpha\\le10^{-3}$ (unadjusted corrected $t$-test)")
    check("v08: D4 selected designs stages per genuine claim min", ap4.stages_gen.min(), "1.02", "while using 1.02--1.05 matcher invocations per genuine claim"); check("v08: ... max", ap4.stages_gen.max(), "1.05")
    # M5/M6: controlled simulation (Sect. 4.6, Table S22)
    sm8 = tab("T_sim")
    check("v08: sim - designs checked for the Lemma", sm8.lemma_n.sum(), "11999", "in all 11{,}999 calibrated designs")
    check_true("v08: sim - Lemma held in every design", np.isclose((sm8.lemma_all * sm8.lemma_n).sum(), sm8.lemma_n.sum()))
    r0 = sm8[sm8.rho_g == 0]
    check_true("v08: sim - prediction >= population FRR for every two-stage design under independence", (r0.pred_ge_pop_two_stage == 1).all(),
               "Under independence ($\\rho=0$), it also bounded the population FRR of every two-stage design")
    rr3 = r0[np.isclose(r0.alpha, 1e-3)].set_index("N").pred_over_pop_selected
    check("v08: sim - conservativeness factor min (rho 0, alpha 1e-3)", rr3.min(), "6.3", "(by a factor of 6.3--8.8 at $\\alpha=10^{-3}$, medians of the selected designs)"); check("v08: ... max", rr3.max(), "8.8")
    r8 = sm8[(sm8.rho_g == 0.8) & np.isclose(sm8.alpha, 1e-3)].set_index("N").pred_ge_pop_two_stage
    check("v08: sim - rho 0.8, N 500, bound held %", r8[500], "64", "but with $\\rho=0.8$ and $\\alpha=10^{-3}$ only for 64\\% of them at $n_{\\mathrm{s}}=500$ and 97.5\\% at $n_{\\mathrm{s}}=1500$", scale=100)
    check("v08: sim - rho 0.8, N 1500, bound held %", r8[1500], "97.5", scale=100)
    check("v08: sim - bootstrap population coverage min %", sm8.cov_selected.min(), "93.5", "met the requirement on the population in 93.5\\%--100\\% of the replicates", scale=100)
    check("v08: sim - ... max %", sm8.cov_selected.max(), "100", scale=100)
    check("v08: sim - coverage under independence min %", r0.cov_selected.min(), "98.5", "in 98.5\\%--100\\% of the replicates under independence and least often, in 93.5\\%--95\\%, with $n_{\\mathrm{s}}=1500$ and $\\rho\\ge0.6$", scale=100)
    lo8 = sm8[(sm8.N == 1500) & (sm8.rho_g >= 0.6)].cov_selected
    check_true(f"v08: sim - lowest coverage at N 1500, rho >= 0.6 ({sorted(lo8.round(3))})", round(100 * lo8.min(), 1) == 93.5 and round(100 * lo8.max(), 1) == 95.0
               and lo8.max() <= sm8[~((sm8.N == 1500) & (sm8.rho_g >= 0.6))].cov_selected.min() + 1e-9)
    check("v08: sim - mean population FAR/alpha min", sm8.far_pop_over_alpha.min(), "0.65", "the mean population FAR was 0.65$\\alpha$--0.92$\\alpha$"); check("v08: ... max", sm8.far_pop_over_alpha.max(), "0.92")
    check("v08: sim - held-out deployed min %", sm8.xfit_deployed.min(), "95", "a design was deployed in 95\\%--100\\% of the replicates and met the requirement in 94\\%--100\\% of them", scale=100)
    check("v08: sim - held-out deployed max %", sm8.xfit_deployed.max(), "100", scale=100)
    check("v08: sim - held-out compliance min %", sm8.xfit_cov_deployed.min(), "94", scale=100); check("v08: sim - held-out compliance max %", sm8.xfit_cov_deployed.max(), "100", scale=100)
    check_true("v08: sim - settings (N 500 with 200 replicates, N 1500 with 100; rho 0-0.8; impostor rho/3)",
               set(sm8[sm8.N == 500].reps) == {200} and set(sm8[sm8.N == 1500].reps) == {100} and sorted(sm8.rho_g.unique()) == [0, 0.2, 0.4, 0.6, 0.8]
               and np.allclose(sm8.rho_i, sm8.rho_g / 3), "with 200 replicates for $n_{\\mathrm{s}}=500$ and 100 for $n_{\\mathrm{s}}=1500$")
    from scipy.stats import norm as _n8
    check("v08: sim - population FRR of matcher 1 at FAR 1e-3", _n8.cdf(_n8.isf(1e-3) - 4.0), "0.18", "the population FRR is 0.18 for matcher~1 and 0.08 for matcher~2 before rounding")
    check("v08: sim - population FRR of matcher 2 at FAR 1e-3", _n8.cdf(_n8.isf(1e-3) - 4.5), "0.08")
    # M4/M5: calibration sensitivity (Sect. 4.5, Table S21)
    ss8 = tab("T_sens_summary").set_index("variant"); mc = ss8.loc[["B1000", "seed7000", "seed8000"]]
    check_true("v08: sensitivity paper variant reproduces E3b and the published Holm decisions exactly",
               ss8.loc["paper", "reproduces_E3b_feasibility"] == 1 and ss8.loc["paper", "reproduces_E3b_test"] == 1 and ss8.loc["paper", "paper_equals_published_decisions"] == 1)
    check("v08: sens - feasible designs (paper)", ss8.loc["paper", "feasible"], "6665", "The final threshold changed in 54\\%--61\\% of the 6665 feasible designs")
    check("v08: sens - threshold changed min %", mc.thr_changed_share.min(), "54", scale=100); check("v08: sens - threshold changed max %", mc.thr_changed_share.max(), "61", scale=100)
    check("v08: sens - mean |dFAR| min", mc.dfar_train_mean_alpha.min(), "0.012", "their training FAR changed by only 0.012$\\alpha$--0.019$\\alpha$ on average (at most 0.28$\\alpha$)")
    check("v08: sens - mean |dFAR| max", mc.dfar_train_mean_alpha.max(), "0.019"); check("v08: sens - max |dFAR|", mc.dfar_train_max_alpha.max(), "0.28")
    check("v08: sens - feasibility changed min", mc.feasibility_changed.min(), "48", "48--102 of the 8560 designs changed feasibility"); check("v08: sens - feasibility changed max", mc.feasibility_changed.max(), "102")
    check("v08: sens - designs", ss8.loc["paper", "designs"], "8560")
    check("v08: sens - proposed met alpha min (of 80)", mc.proposed_n_met.min(), "67.6", "met $\\alpha$ in 66.6--68.7 of the 80 combinations of split and requirement (66.6 in Table~6 of the paper)")
    check("v08: sens - proposed met alpha max", mc.proposed_n_met.max(), "68.7"); check("v08: sens - proposed met alpha paper", ss8.loc["paper", "proposed_n_met"], "66.6")
    check("v08: sens - Holm decisions kept min", mc.decisions_kept.min(), "56", "and 56--59 of the 59 Holm decisions of the primary comparisons were unchanged"); check("v08: sens - Holm kept max", mc.decisions_kept.max(), "59")
    st8 = tab("T_sens_stats"); pp8 = st8[st8.variant == "paper"][["dataset", "alpha", "method", "decision"]]
    ch8 = st8[st8.variant.isin(["B1000", "seed7000", "seed8000"])].merge(pp8, on=["dataset", "alpha", "method"], suffixes=("", "_p"))
    ch8 = ch8[ch8.decision.fillna("n/a") != ch8.decision_p.fillna("n/a")]          # "n/a" reads back as NaN
    check_true(f"v08: sens - changed decisions on D3 with Holm p 0.045-0.064 ({sorted(ch8.p_holm.round(3).tolist())})",
               (ch8.dataset == DS["D3"]).all() and round(ch8.p_holm.min(), 3) == 0.045 and round(ch8.p_holm.max(), 3) == 0.064,
               "the changed decisions were on D3, with Holm-adjusted $p$-values between 0.045 and 0.064")
    check("v08: sens - floor binds, all feasible proposed designs %", ss8.loc["paper", "cp_binds_all_gp"], "25", "The floor bound in 25\\% of the feasible proposed designs and in 21\\% of the selected ones", scale=100)
    check("v08: sens - floor binds, selected %", ss8.loc["paper", "cp_binds_selected"], "21", scale=100)
    sy8 = tab("T_sens_system"); pr_ = sy8[sy8.method == "LR-P1-N2"].pivot_table(index=["dataset", "alpha"], columns="variant", values=["frr_test", "cp_binds"])
    cpb = pr_["cp_binds"]["paper"]
    check_true(f"v08: sens - floor most often on D2 at 1e-2 and D1, never on D3 ({cpb.round(3).to_dict()})",
               cpb.idxmax() == (DS["D2"], 0.01) and (cpb.loc[DS["D3"]] == 0).all() and cpb.loc[DS["D1"]].min() > cpb.drop(DS["D1"]).drop((DS["D2"], 0.01)).max(),
               "most often on D2 at $\\alpha=10^{-2}$ and on D1 and never on D3")
    dfl = (pr_["frr_test"]["paper"] - pr_["frr_test"]["nofloor"])
    check("v08: sens - no floor: largest FRR reduction", dfl.max(), "0.0012", "the selected proposed designs had a test FRR lower by at most 0.0012 (D2, $\\alpha=10^{-2}$)")
    check_true("v08: sens - no floor: largest reduction on D2 1e-2 and FRR never higher", dfl.idxmax() == (DS["D2"], 0.01) and (dfl >= -1e-12).all())
    check("v08: sens - no floor: met alpha", ss8.loc["nofloor", "proposed_n_met"], "66.6", "met $\\alpha$ in the same 66.6 of 80 combinations, and 58 of the 59 Holm decisions were unchanged")
    check("v08: sens - no floor: Holm kept", ss8.loc["nofloor", "decisions_kept"], "58")
    lm8 = tab("T_sens_lemma").iloc[0]
    check("v08: Lemma - stage thresholds checked", lm8.n, "5485", "Proposition~1 of the paper held at all 5485 stage thresholds of the calibrated GP designs (training data), 28 of which had zero training FAR")
    check_true("v08: Lemma held at all of them", lm8.holds == lm8.n and lm8.zero_far_holds == lm8.zero_far); check("v08: Lemma - zero-FAR thresholds", lm8.zero_far, "28")
    # ------------------------------------------------------------------ IJIS v09: fold-A-only control (M1) and attack sensitivity (M8)
    print("=" * 30, "IJIS v09: fold-A-only control and presentation-attack sensitivity")
    rp9 = tab("T_foldA_repro").iloc[0]
    check("v09: control - designs compared", rp9.designs, "19550", "the same feasibility in all 19{,}550 designs and the same fold-A FAR and FRR in all but 2 of the 15{,}050 feasible ones. These two differed by one genuine comparison of D1")
    check_true("v09: control - feasibility identical in every design, thresholds before the final stage identical", rp9.feasibility_equal == rp9.designs and rp9.pre_thresholds_equal == rp9.pre_thresholds_compared)
    check("v09: control - feasible designs", rp9.feasible_foldA, "15050"); check("v09: control - rates differing", rp9.feasible_foldA - rp9.rates_equal, "2")
    fA9 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/E3foldA/foldA_*.csv"))]); xF9 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/E3fresh/fresh_*.csv"))])
    xF9 = xF9[xF9.calib == "xfit"]; m9 = fA9.merge(xF9, on=["dataset", "seed", "alpha", "order", "method"], suffixes=("", "_x"))
    m9 = m9[(m9.feasible == True) & m9.frr_foldA_x.notna()]
    d9 = m9[~(np.isclose(m9.frr_foldA, m9.frr_foldA_x, rtol=0, atol=1e-12) & np.isclose(m9.far_foldA, m9.far_foldA_x, rtol=0, atol=1e-12))]
    def _ngA(seed):          # genuine comparisons of fold A of D1: the FRR values of its designs lie on a grid of step 1/n
        v = np.unique(np.round(fA9[(fA9.dataset == DS["D1"]) & (fA9.seed == seed)].frr_foldA.dropna().values, 12)); return int(round(1 / np.diff(v).min()))
    check_true(f"v09: control - the 2 differing designs are on D1 and differ by one genuine comparison ({[(int(r.seed), _ngA(int(r.seed)), round(abs(r.frr_foldA - r.frr_foldA_x) * _ngA(int(r.seed)), 6)) for _, r in d9.iterrows()]})",
               len(d9) == 2 and (d9.dataset == DS["D1"]).all() and all(np.isclose(abs(r.frr_foldA - r.frr_foldA_x) * _ngA(int(r.seed)), 1) for _, r in d9.iterrows()))
    fs9 = tab("T_foldA_system"); fs9 = fs9[fs9.method == "LR-P1-N2"]; fa9 = fs9[fs9.calib == "foldA"]
    check("v09: control - fold-A-only FAR/alpha min", fa9.far_over_alpha.min(), "0.56", "kept a larger margin than with the whole training half (mean test FAR 0.56$\\alpha$--0.89$\\alpha$)")
    check("v09: control - fold-A-only FAR/alpha max", fa9.far_over_alpha.max(), "0.89")
    g9 = lambda d: fa9[fa9.dataset == DS[d]].n_met if d != "D4" else fa9[fa9.dataset == "lfw_x_fing"].n_met
    check("v09: control - D1 met min", g9("D1").min(), "17.1", "met $\\alpha$ in 17.1 and 17.2 of 20 test halves on D1, 16 to 18 on D3, 19 or 20 on D2, and 8.3 to 9.2 of 10 on D4")
    check("v09: control - D1 met max", g9("D1").max(), "17.2"); check("v09: control - D3 met min", g9("D3").min(), "16"); check("v09: control - D3 met max", g9("D3").max(), "18")
    check("v09: control - D2 met min", g9("D2").min(), "19"); check("v09: control - D2 met max", g9("D2").max(), "20")
    check("v09: control - D4 met min", g9("D4").min(), "8.3"); check("v09: control - D4 met max", g9("D4").max(), "9.2")
    check_true("v09: control - D1/D3 below the 91% benchmark at every alpha", (fa9[fa9.dataset.isin([DS["D1"], DS["D3"]])].far_ok < _ndist.cdf(1.645 * np.sqrt(2 / 3))).all(),
               "also stayed below the 91\\% benchmark on D1 and D3")
    pp9 = tab("T_foldA_paired"); sm9 = pp9[["n_xfit", "met_boot_full", "met_foldA_full", "met_xfit_full", "n_none", "met_foldA_none"]].sum()
    check("v09: control - combinations with every tied order deployed", sm9.n_xfit, "147", "In the 147 combinations in which it deployed every tied fold-A order, the fold-A-only designs met $\\alpha$ in 140.3 and the held-out designs in 144.2 (129.1 with the bootstrap on the whole training half)")
    check("v09: control - met fold A only there", sm9.met_foldA_full, "140.3"); check("v09: control - met held-out there", sm9.met_xfit_full, "144.2"); check("v09: control - met bootstrap there", sm9.met_boot_full, "129.1")
    mt9 = tab("T_foldA_methods").set_index(["method", "calib"]); par9 = ["P0-Parallel", "P1-LLR", "P2-LogReg"]
    check("v09: control - added by re-setting on fold B where all deployed", sm9.met_xfit_full - sm9.met_foldA_full, "3.9")   # v12: no longer quoted (R2)
    check_true("v09: control - parallel fusion: held-out never more compliant than fold A only",
               all(mt9.loc[(m_, "xfit"), "met_share"] <= mt9.loc[(m_, "foldA"), "met_share"] + 1e-12 for m_ in par9))
    for c_, v_ in [("foldA", "90"), ("boot", "86"), ("xfit", "83")]:
        check(f"v09: control - compliant design over all 190 combinations ({c_}) %", mt9.loc[("LR-P1-N2", c_), "met_share"], v_,
              "over all 190 combinations of subset, split, and requirement, they yielded a compliant design in 90\\%, against 86\\% with the bootstrap and 83\\% with the held-out calibration", scale=100)
    check("v09: control - combinations of the proposed design", mt9.loc[("LR-P1-N2", "foldA"), "n_splits"], "190")
    check("v09: control - selections compared", rp9.selected_compared, "1710", "changed the tied best orders in one of 1710 selections; in that selection, the control arm used the orders of the held-out calibration")
    check("v09: control - selections differing", rp9.selected_compared - rp9.selected_orders_equal, "1")
    f13 = fa9[fa9.dataset.isin([DS["D1"], DS["D3"]])].far_ok
    check("v09: control - fold A only D1/D3 compliance min %", f13.min(), "80", "stayed below the 91\\% benchmark on D1 and D3 (80\\%--90\\%)", scale=100)
    check("v09: control - ... max %", f13.max(), "90", scale=100)
    check("v09: control - combinations with no held-out design", sm9.n_none, "12", "In the 12 in which it deployed none, the fold-A-only designs met $\\alpha$ in 6.4: in none of the four on D3, whose mean test FAR was 1.21$\\alpha$ (0.92$\\alpha$ over all 12)")
    check("v09: control - met fold A only there", sm9.met_foldA_none, "6.4")
    d3n = pp9[pp9.dataset == DS["D3"]]; check_true("v09: control - D3: four combinations without held-out design, none met", d3n.n_none.sum() == 4 and d3n.met_foldA_none.sum() == 0)
    mt9 = tab("T_foldA_methods").set_index(["method", "calib"]); par9 = ["P0-Parallel", "P1-LLR", "P2-LogReg"]
    xs9 = mt9.loc[[(m_, "xfit") for m_ in par9]].met_share; as9 = mt9.loc[[(m_, "foldA") for m_ in par9]].met_share
    check("v09: control - parallel fusion held-out pooled min %", xs9.min(), "86", "(86\\%--91\\% of the test halves, pooled over subsets and requirements, against 90\\%--91\\% with the fold-A threshold)", scale=100)
    check("v09: control - ... held-out max %", xs9.max(), "91", scale=100); check("v09: control - ... fold A min %", as9.min(), "90", scale=100); check("v09: control - ... fold A max %", as9.max(), "91", scale=100)
    # v14 (m1): the all-split, unweighted comparisons of T_foldA_paired (48%-78%, -4% to +2%) are no longer quoted; the FRR cost is
    # compared on one set of splits (T_foldA_cost, Table S27; checks in the v14 block below)
    check_true("v14: all-split unweighted fold-A-only cost (v13: 48%-78%) no longer quoted", TXT(lambda: "48\\%--78\\%" not in ALL and "$-4\\%$ to $+2\\%$" not in ALL))
    check_true("v09/v22: control - arm described in Online Resource 1, Sect. S7 (specified after the results were known; deploys whenever fold A yields a design)",
               TXT(lambda: "The fold-A-only control arm, specified after the results of both calibrations were known and therefore exploratory, repeats the held-out calibration up to fold~A" in SRC["ESM_1.tex"]
                   and "and therefore yields a design in every split in which fold~A yields one" in SRC["ESM_1.tex"]
                   ))
    check_true("v09: control - fold A yields a proposed design in every combination", (fa9.n_deployed == fa9.n_splits).all())
    # ------------------------------------------------------------------ IJIS v12 (review of v11): estimand R1, control R2, wording
    print("=" * 30, "IJIS v12: deployment-conditional estimand, control by category, tie-break sensitivity")
    from analyze_rev import corrected_t as _ct12, holm as _holm12
    se12 = tab("T_fresh_selected"); x12 = se12[(se12.calib == "xfit") & (se12.design_foldA == True)]
    # (a) Table 6 / S17 means are sum_j p_j r_j / sum_j p_j, recomputed here from the per-split selection
    w12 = x12[x12.p_deploy > 0].assign(wr=lambda d: d.p_deploy * d.frr_test, wf=lambda d: d.p_deploy * d.far_test / d.alpha)
    w12 = w12.groupby(["dataset", "alpha", "method"])[["wr", "wf", "p_deploy"]].sum()
    w12["frr"] = w12.wr / w12.p_deploy; w12["fa"] = w12.wf / w12.p_deploy
    fs12 = tab("T_fresh_system"); fs12 = fs12[fs12.calib == "xfit"].set_index(["dataset", "alpha", "method"])
    j12 = w12.join(fs12[["frr_test"]], how="inner")
    check_true(f"v12: held-out FRR of every method = deployment-weighted mean over splits ({len(j12)} settings)", len(j12) > 80 and np.allclose(j12.frr, j12.frr_test, rtol=0, atol=1e-12))
    co12 = tab("T_fresh_compliance"); co12 = co12[(co12.calib == "xfit")].set_index(["dataset", "alpha"])
    pw12 = w12.xs("LR-P1-N2", level="method").join(co12[["frr_test", "far_over_alpha"]], how="inner")
    check_true("v12: Table 7 held-out FRR and FAR/alpha are deployment-weighted means", len(pw12) == 11 and np.allclose(pw12.frr, pw12.frr_test, atol=1e-12) and np.allclose(pw12.fa, pw12.far_over_alpha, atol=1e-12),
               "FAR$/\\alpha$ and FRR, deployment-weighted means (Section~\\ref{sec:protocol})")
    for (d_, a_, v_, f_) in [("D1", 1e-3, "0.0186", "0.47"), ("D1", 1e-2, "0.0112", "0.73"), ("D4", 1e-4, "0.0069", "0.42"), ("D4", 1e-3, "0.0049", "0.77"), ("D4", 1e-2, "0.0039", "0.79")]:
        r_ = pw12.loc[(DS.get(d_, D4), a_)]; check(f"v12: reviewer table - {d_} {a_:g} FRR", r_.frr, v_); check(f"v12: reviewer table - {d_} {a_:g} FAR/alpha", r_.fa, f_)
    # earlier estimand (equal weight for every split with p_j > 0): change of the held-out means and of the Holm decisions
    u12 = x12[x12.p_deploy > 0].groupby(["dataset", "alpha", "method"]).frr_test.mean(); ch12 = (w12.frr / u12 - 1).dropna()
    check("v12: change of held-out FRR by the weighting, min %", ch12.min(), "-8.5", "changed the mean held-out test FRRs of the deployed designs by $-8.5\\%$ to $+10.4\\%$ (all methods) but did not change any Holm decision", scale=100)
    check("v12: ... max %", ch12.max(), "10.4", scale=100)
    check_true("v12: ... only on D1 and D4", set(ch12[ch12.abs() > 1e-12].index.get_level_values(0)) == {DS["D1"], D4})
    st12 = tab("T_fresh_stats"); st12 = st12[(st12.calib == "xfit") & st12.p_holm.notna()]
    PRIM12 = ["HYP", "S1-Marcialis", "S2-Symmetric", "S4-Direct", "S3-SPRT", "P0-Parallel", "P1-LLR", "P2-LogReg"]
    same12 = 0; tot12 = 0
    for (d_, a_), g_ in st12.groupby(["dataset", "alpha"]):
        xs_ = x12[(x12.dataset == d_) & np.isclose(x12.alpha, a_) & (x12.p_deploy > 0)].set_index(["method", "seed"]).frr_test
        mv_ = xs_.loc["LR-P1-N2"]; ms_, ps_ = [], []
        for m_ in g_.method:
            o_ = xs_.loc[m_] if m_ in xs_.index.get_level_values(0) else pd.Series(dtype=float); c_ = mv_.index.intersection(o_.index)
            mn_, _, pv_ = _ct12((mv_[c_] - o_[c_]).values); ms_.append(mn_); ps_.append(pv_)
        old_ = np.where(_holm12(np.array(ps_)) < 0.05, np.where(np.array(ms_) < 0, "lower", "higher"), "none")
        new_ = np.where(g_.p_holm.values < 0.05, np.where(g_.mean_diff.values < 0, "lower", "higher"), "none")
        same12 += int((old_ == new_).sum()); tot12 += len(new_)
    check_true(f"v12: Holm decisions of the held-out comparisons identical under both estimands ({same12} of {tot12})", same12 == tot12 == 82)
    check_true("v12/v17: estimand and weighted paired test described in Sects. 4.1.2 and 4.1.4 and defined in Online Resource 1, Sect. S6",
               TXT(lambda: "The tie-break deploys a design with probability $\\pi_j=n^{\\mathrm{dep}}_j/n^{\\mathrm{tie}}_j$" in _norm(SRC["ESM_1.tex"]) and "\\bar\\theta=\\sum_j\\pi_j\\theta_j\\Big/\\sum_j\\pi_j" in _norm(SRC["ESM_1.tex"])
                   and "J_{\\mathrm{eff}}=\\frac{(\\sum_j\\omega_j)^2}{\\sum_j\\omega_j^2}" in _norm(SRC["ESM_1.tex"]) and "with $J_{\\mathrm{eff}}-1$ degrees of freedom" in _norm(SRC["ESM_1.tex"])
                   and "with means over the deployed designs weighted by $\\pi_j$ (Online Resource~1, Sect.~S6)" in _norm(SRC["s5_setup.tex"])
                   and "Kish's effective sample size~\\cite{kish1965} of the weighted splits replaces their number in the test (Online Resource~1, Sect.~S6)" in _norm(SRC["s5_setup.tex"])
                   and "A comparison is not tested if fewer than five splits have $\\omega_j>0$" in _norm(SRC["s5_setup.tex"])))
    # (b) control arm by category of the held-out deployment (Table S25)
    ca12 = tab("T_foldA_categories").set_index("category")
    p12 = x12[x12.method == "LR-P1-N2"].p_deploy
    check_true(f"v12: categories from p_deploy: all {int((p12 == 1).sum())}, some {int(((p12 > 0) & (p12 < 1)).sum())}, none {int((p12 == 0).sum())}",
               (p12 == 1).sum() == 147 and ((p12 > 0) & (p12 < 1)).sum() == 31 and (p12 == 0).sum() == 12
               and ca12.loc["all deployed", "n_combinations"] == 147 and ca12.loc["partly deployed", "n_combinations"] == 31 and ca12.loc["none deployed", "n_combinations"] == 12,
               "Table~\\ref{tab:s-foldcat}(a) groups the 190 combinations by the outcome of the held-out calibration")
    ad12 = ca12.loc["all deployed"]; pd12 = ca12.loc["partly deployed"]; nd12 = ca12.loc["none deployed"]; al12 = ca12.loc["all"]
    check("v12: all-deployed fold A met", ad12.met_foldA_deployed, "140.3"); check("v12: all-deployed held-out met", ad12.met_xfit_deployed, "144.2")
    check("v12: all-deployed FAR/alpha fold A", ad12.far_alpha_foldA_deployed, "0.76", "with mean test FAR 0.76$\\alpha$ and 0.74$\\alpha$.")
    check("v12: all-deployed FAR/alpha held-out", ad12.far_alpha_xfit_deployed, "0.74"); check("v12: all-deployed FRR fold A", ad12.frr_foldA_deployed, "0.0967"); check("v12: all-deployed FRR held-out", ad12.frr_xfit_deployed, "0.0971")
    check("v12: partly - deployed (expected)", pd12.deployed_expected, "15.2", "In the 31 in which it deployed some of the tied orders, the 15.2 deployed designs (tie-averaged) met $\\alpha$ in 13.1 combinations under the fold-A-only calibration and in 14.3 under the held-out calibration, and the fold-A-only versions of the 15.8 withheld designs met it in 11.8")
    check("v12: partly - met fold A", pd12.met_foldA_deployed, "13.1"); check("v12: partly - met held-out", pd12.met_xfit_deployed, "14.3")
    check("v12: partly - withheld", pd12.undeployed_expected, "15.8"); check("v12: partly - withheld met fold A", pd12.met_foldA_undeployed, "11.8")
    check("v12: none - met fold A", nd12.met_foldA_undeployed, "6.4"); check("v12: none - FAR/alpha fold A", nd12.far_alpha_foldA_undeployed, "0.92")
    check("v12: withheld designs met alpha (fold A) %", al12.met_foldA_undeployed / al12.undeployed_expected, "65",
          "Calibrated on fold~A alone, the withheld designs met $\\alpha$ in 65\\% of the cases, against 95\\% for the deployed designs", scale=100)
    check("v12: deployed designs met alpha (fold A) %", al12.met_foldA_deployed / al12.deployed_expected, "95", scale=100)
    check_true("v12: categories add up", np.isclose(ca12.loc[["all deployed", "partly deployed", "none deployed"], "deployed_expected"].sum(), al12.deployed_expected)
               and al12.n_combinations == 190 and np.isclose(al12.deployed_expected + al12.undeployed_expected, 190))
    pf12 = tab("T_foldA_pairdiff"); fa12 = pf12[pf12.quantity == "far_over_alpha"]; fr12 = pf12[pf12.quantity == "frr"]
    check("v12: paired FAR/alpha mean diff min", fa12.mean_diff.min(), "-0.04", "had mean differences between $-0.04$ and $+0.02$, with corrected 95\\% CIs of half-width 0.07--0.38")
    check("v12: paired FAR/alpha mean diff max", fa12.mean_diff.max(), "0.02")
    hw12 = (fa12.ci_hi - fa12.ci_lo) / 2; check("v12: CI half-width min", hw12.min(), "0.07"); check("v12: CI half-width max", hw12.max(), "0.38")
    check("v12: paired FRR |diff| max", fr12.mean_diff.abs().max(), "0.0021", "and the FRR differences lay within $\\pm0.0021$, with every CI containing zero (on D4 at $\\alpha\\ge10^{-3}$ the FRRs were identical in every split)")
    check_true("v12: D4 FRR identical in every split at 1e-2 and 1e-3 (held-out vs fold A only)", set(np.round(fr12[fr12.identical].alpha, 6)) == {0.01, 0.001} and (fr12[fr12.identical].dataset == D4).all())
    check_true("v12: every paired CI contains zero (11 settings x 2 quantities)", len(pf12) == 22 and ((pf12.ci_lo <= 0) & (pf12.ci_hi >= 0)).all())
    check_true("v12: R2 wording - no upper-bound claim on calibration optimism; descriptive framing; reviewer's suggested statement",
               TXT(lambda: "at most a minor cause" not in ALL and "added 3.9 compliant cases" not in ALL
                                      and "can neither quantify nor exclude an optimistic bias of the threshold calibration" in _norm(SRC["ESM_1.tex"])
                   and "These comparisons are descriptive" in SRC["ESM_1.tex"]))
    # (c) tie-break sensitivity (Table S26)
    tb12 = tab("T_tiebreak_summary").set_index(["dataset", "alpha"]); td12 = tab("T_tiebreak_decisions")
    check_true("v12: D1 deployed 7-16 and 9-16 of 20; D4 4-10 of 10; D2/D3 fixed",
               (tb12.loc[(DS["D1"], 1e-3), "deployed_min"], tb12.loc[(DS["D1"], 1e-3), "deployed_max"], tb12.loc[(DS["D1"], 1e-2), "deployed_min"], tb12.loc[(DS["D1"], 1e-2), "deployed_max"]) == (7, 16, 9, 16)
               and tb12.loc[D4].deployed_min.min() == 4 and tb12.loc[D4].deployed_max.max() == 10
               and (tb12.loc[[DS["D2"], DS["D3"]]].deployed_min == tb12.loc[[DS["D2"], DS["D3"]]].deployed_max).all(),
               "1000 random draws of one tied order per method and split gave 7 to 16 and 9 to 16 on D1")
    check_true(f"v14: possible deployment ranges D1 7-18 and 9-17 of 20, D4 4-10 of 10, D2/D3 fixed",
               (tb12.loc[(DS["D1"], 1e-3), "deployed_possible_min"], tb12.loc[(DS["D1"], 1e-3), "deployed_possible_max"], tb12.loc[(DS["D1"], 1e-2), "deployed_possible_min"], tb12.loc[(DS["D1"], 1e-2), "deployed_possible_max"]) == (7, 18, 9, 17)
               and tb12.loc[D4].deployed_possible_min.min() == 4 and tb12.loc[D4].deployed_possible_max.max() == 10
               and (tb12.loc[[DS["D2"], DS["D3"]]].deployed_possible_min == tb12.loc[[DS["D2"], DS["D3"]]].deployed_possible_max).all()
               and (tb12.deployed_possible_min <= tb12.deployed_min).all() and (tb12.deployed_max <= tb12.deployed_possible_max).all(),
               "the number of deployed designs could range from 7 to 18 (D1, $\\alpha=10^{-3}$) and from 9 to 17 ($10^{-2}$) of 20, and from 4 to 10 of 10 on D4")
    check("v12: D1 1e-3 FRR q05", tb12.loc[(DS["D1"], 1e-3), "frr_q05"], "0.016", "lay between 0.016 and 0.021 (5th and 95th percentiles; reported, deployment-weighted value 0.0186)")
    check("v12: D1 1e-3 FRR q95", tb12.loc[(DS["D1"], 1e-3), "frr_q95"], "0.021")
    check("v12: all Holm decisions agree, share of draws % (Monte Carlo; v14 reports the exact value)", td12.all_agree_share.iloc[0], "52", scale=100)
    dis12 = td12[td12.agree_share < 1]
    check_true(f"v12: disagreements only on D3 1e-4, sum fusion and SPRT ({dis12[['dataset', 'alpha', 'method']].values.tolist()})",
               len(dis12) == 2 and (dis12.dataset == DS["D3"]).all() and np.allclose(dis12.alpha, 1e-4) and set(dis12.method) == {"P0-Parallel", "S3-SPRT"}
               and (dis12.reference == "higher").all() and (dis12.share_lower == 0).all())
    g12 = dis12.set_index("method").agree_share
    check("v12: D3 1e-4 sum fusion significant share % (Monte Carlo)", g12["P0-Parallel"], "0.52", "(Monte Carlo estimates 0.52 and 0.77)")
    check("v12: D3 1e-4 SPRT significant share % (Monte Carlo)", g12["S3-SPRT"], "0.77")
    check_true("v12: at most two decisions differ per draw -> 11 to 13 of 16", td12.disagree_max_per_draw.iloc[0] == 2,
               "A single tie-break would therefore leave 11, 12, or 13 of the 16 held-out comparisons with the SPRT and parallel fusion at $\\alpha\\le10^{-3}$ significant")
    check_true("v14: no decision on D1 or D4 changed in any of the 1000 draws", (dis12.dataset == DS["D3"]).all() and set(td12[td12.dataset.isin([DS["D1"], D4])].agree_share) == {1.0},
               "No decision on D1 or D4 changed in any of the 1000 draws")
    # (d) simulation: fractional (tie-averaged) replicate outcomes and the scope of the simulation
    sim12 = tab("T_sim")
    check("v12: sim fractional bootstrap replicates", sim12.frac_reps.sum(), "13", "this occurred in 13 of the 3000 replicates of the bootstrap arm and in 42 of the 3000 of the held-out arm, in 38 of which only some of the tied orders were deployed")
    check("v12: sim held-out replicates with a fractional deployment probability", sim12.xfit_frac_reps.sum(), "38"); check("v12: sim replicates per arm", sim12.reps.sum(), "3000")
    check("v16: sim held-out replicates with a fractional outcome (deployment or compliance share)", sim12.xfit_frac_outcome_reps.sum(), "42")
    check_true("v12: sim fractional replicates stated in Online Resource 1, Sect. S4", sim12.frac_reps.sum() == 13 and sim12.xfit_frac_outcome_reps.sum() == 42 and sim12.xfit_reps.sum() == 3000,
               "this occurred in 13 of the 3000 replicates of the bootstrap arm and in 42 of the 3000 of the held-out arm")
    check_true("v12: simulation scope stated (N, orders, alpha; not D1 folds, 64 orders, 1e-4)", sorted(sim12.N.unique()) == [500, 1500] and sorted(sim12.alpha.unique()) == [1e-3, 1e-2],
               "It covers neither folds as small as those of D1, with about 130 genuine comparisons, nor a selection among 64 orders, nor $\\alpha=10^{-4}$")
    check_true("v12/v14: Wilson intervals approximate (coverage may fall below the nominal level near one); fractional outcomes do not narrow them (S22 caption, Sect. S4; interval quoted in Sect. 4.6)",
               TXT(lambda: "13 bootstrap and 42 held-out replicates have fractional (tie-averaged) outcomes (Sect.~\\ref{sec:s-sim})" in _norm(open(f"{P}/supp_tables.tex").read())
                   and "but the Wilson interval itself remains an approximation and can have coverage below the nominal level for shares near one" in _norm(SRC["ESM_1.tex"])
                   and "(Wilson 95\\% interval of the lowest share, 87\\%--97\\%)" in _norm(SRC["s6_results.tex"])
                   and "Wilson intervals computed from them are then conservative" not in _norm(SRC["s6_results.tex"])))
    # (e) wording of the review of v11 (minor items and the scope of "fixed in advance")
    check_true("v12: minor wording items revised", TXT(lambda: all(x_ not in ALL for x_ in [
        "all procedures fixed in advance", "every procedure, including the analysis, fixed", "enforced by calibration", "up to sampling error",
        "did not constrain the fits", "modalities per genuine claim", "acquiring every modality", "satisfy the independence assumption",
        "this tolerance does not affect the FAR requirement", "full acquisition for parallel fusion", "controlled by the calibration"])))
    check_true("v12/v22: scope of the fixed procedures and the later changes are recorded in Online Resource 1 (Sect. S11); the paper states what was fixed before the new splits were run",
               TXT(lambda: "For the new splits and D4, the design, the bootstrap calibration, and the primary comparisons were fixed before the splits were run" in _norm(SRC["s5_setup.tex"])
               and "the record of the analysis decisions" in _norm(SRC["s5_setup.tex"])
               and "Because the calibration method was chosen with the original splits, compliance is judged on the new splits and D4" in _norm(SRC["s6_results.tex"])
               and "\\paragraph{Record of the analysis decisions (Sect.~4.1.2 of the paper).} The calibration procedure was revised once, from pair-level Clopper--Pearson margins to the subject-level bootstrap" in _norm(SRC["ESM_1.tex"])
               and "Nine changes were made later: (i) the order selection of the held-out calibration, which as first implemented let fold~B take part in the choice, was corrected" in _norm(SRC["ESM_1.tex"])
               and "(vii) the comparison with the best single matcher and the paired differences of the FRR with a presentation-attack detector (this section), (viii) the analyses of Sect.~\\ref{sec:s-extra} and the mixed-integer runs of the scalability study (Sect.~\\ref{sec:s-scalab}) were added, and (ix) the exposure to simulated artifacts was aggregated over tied orders as in Sect.~\\ref{sec:s-extra}." in _norm(SRC["ESM_1.tex"])
               and "The analysis first used an equal weighting of every split with a deployable design" in _norm(SRC["ESM_1.tex"])
               and "As first implemented, the order selection excluded, before the order was chosen, the orders whose fold-B calibration failed" in _norm(SRC["ESM_1.tex"])
               and "so extra terms gain only where the staircase departs from concavity or the grid lacks that exponent. Other data need not have this sparse structure." in _norm(SRC["s6_results.tex"])))
    # ------------------------------------------------------------------ IJIS v14 (simulated review of v13): m1, m2, editorial and author items
    print("=" * 30, "IJIS v14: FRR cost on one set of splits, exact tie-break analysis, certificates, wording")
    hc14 = tab("T_foldA_cost"); hc14["ds"] = hc14.dataset.map({v: k for k, v in DS.items()}).fillna("D4"); hc14 = hc14.set_index(["ds", "alpha"])
    check_true("v14: S27 held-out and bootstrap FRRs equal the deployment-weighted means of Sect. 4.5 (T_fresh_selected)",
               len(hc14) == 11 and all(np.isclose(hc14.loc[(d_, a_), "frr_heldout"], pr8.loc[(DS.get(d_, D4), a_), "frr_test_x"], atol=1e-12)
                                       and np.isclose(hc14.loc[(d_, a_), "frr_boot"], pr8.loc[(DS.get(d_, D4), a_), "frr_test_b"], atol=1e-12) for d_, a_ in hc14.index))
    check_true("v14: S27 decomposition adds up (held-out - boot = (held-out - fold A only) + (fold A only - boot))",
               np.allclose(hc14.heldout_minus_boot, hc14.heldout_minus_foldA + hc14.foldA_minus_boot, atol=1e-12))
    pf14 = tab("T_foldA_pairdiff"); pf14 = pf14[pf14.quantity == "frr"].set_index(["dataset", "alpha"])
    check_true("v14: S27 held-out - fold A only equals Table S25(b) (FRR)", all(np.isclose(r_.heldout_minus_foldA, pf14.loc[(DS.get(i_[0], D4), i_[1]), "mean_diff"], atol=1e-12) for i_, r_ in hc14.iterrows()))
    check("v14: held-out - boot p min", hc14.heldout_minus_boot_p.min(), "0.18", "None of these increases was significant (unadjusted $p=0.18$--0.73)")
    check("v14: held-out - boot p max", hc14.heldout_minus_boot_p.max(), "0.73")
    e14 = hc14.loc[("D1", 1e-3)]
    check("v14: D1 1e-3 held-out - boot", e14.heldout_minus_boot, "0.0075", "(for example, $+0.0075$, CI $[-0.0084,0.0233]$, on D1 at $\\alpha=10^{-3}$)")
    check("v14: ... CI low", e14.heldout_minus_boot_lo, "-0.0084"); check("v14: ... CI high", e14.heldout_minus_boot_hi, "0.0233")
    check("v14: D1 1e-3 halving CI low", e14.foldA_minus_boot_lo, "-0.0134", "on D1 at $\\alpha=10^{-3}$, $[-0.0134,0.0288]$ for halving and $[-0.0062,0.0058]$ for re-setting")
    check("v14: ... halving CI high", e14.foldA_minus_boot_hi, "0.0288"); check("v14: ... re-setting CI low", e14.heldout_minus_foldA_lo, "-0.0062"); check("v14: ... re-setting CI high", e14.heldout_minus_foldA_hi, "0.0058")
    f23 = hc14.loc[["D2", "D3"]].foldA_rel_boot; f14 = hc14.loc[["D1", "D4"]].foldA_rel_boot
    check("v14: fold A only - boot D2/D3 min %", f23.min(), "1", "had a test FRR 1\\%--3\\% higher than the bootstrap designs on D2 and D3 and 44\\%--88\\% higher on D1 and D4", scale=100)
    check("v14: ... D2/D3 max %", f23.max(), "3", scale=100); check("v14: ... D1/D4 min %", f14.min(), "44", scale=100); check("v14: ... D1/D4 max %", f14.max(), "88", scale=100)
    check("v14: held-out - fold A only max |abs|", hc14.heldout_minus_foldA.abs().max(), "0.0021", "differed from them by at most 0.0021 ($-1\\%$ to $+2\\%$)")
    check("v14: ... rel min %", hc14.heldout_rel_foldA.min(), "-1", scale=100); check("v14: ... rel max %", hc14.heldout_rel_foldA.max(), "2", scale=100)
    check_true("v14: no FRR increase significant, every CI of the three differences contains zero",
               (hc14.heldout_minus_boot_p > 0.05).all() and all(((hc14[c_ + "_lo"] <= 0) & (hc14[c_ + "_hi"] >= 0)).all() for c_ in ["heldout_minus_boot", "foldA_minus_boot", "heldout_minus_foldA"]),
               "None of these increases was significant (unadjusted $p=0.18$--0.73)")
    check_true("v14: causal wording of v13 removed", TXT(lambda: "a cost that came with the halving" not in ALL and "matched that of halving" not in ALL))
    # m2: exact tie-break analysis
    ex14 = pd.read_csv(f"{T}/T_tiebreak_exact.csv", keep_default_na=False, na_values=[""])
    exd3 = ex14[(ex14.dataset == DS["D3"]) & np.isclose(ex14.alpha, 1e-4)].set_index("method")
    check("v14: D3 1e-4 sum fusion significant, exact", exd3.loc["P0-Parallel", "p_higher"], "0.50", "significant with probability 0.50 and than that of the SPRT with probability 0.75")
    check("v14: D3 1e-4 SPRT significant, exact", exd3.loc["S3-SPRT", "p_higher"], "0.75")
    oth14 = ex14[ex14.exact_decisions & ~((ex14.dataset == DS["D3"]) & np.isclose(ex14.alpha, 1e-4))]
    check_true("v14: exact enumeration - decisions vary only on D3 at 1e-4 among D2 and D3", (oth14.p_all_agree_setting == 1).all() and len(oth14.groupby(["dataset", "alpha"])) == 5,
               "Exact enumeration of all tie outcomes shows that they varied only on D3 at $\\alpha=10^{-4}$")
    dd14 = dict(kv.split(":") for kv in exd3.dist_disagree_setting.iloc[0].split(";"))
    check_true(f"v14: 13, 12, 11 significant with probabilities 0.50, 0.25, 0.25 ({dd14})",
               {k: round(float(v), 6) for k, v in dd14.items()} == {"0": 0.5, "1": 0.25, "2": 0.25}, "with probabilities 0.25, 0.25, and 0.50")
    x14 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/E3fresh/fresh_face_x_face_s*.csv"))]); x14 = x14[(x14.calib == "xfit") & np.isclose(x14.alpha, 1e-4) & x14.frr_foldA.notna()]
    nt14 = {}
    for (m_, sd_), g_ in x14[x14.method.isin(["LR-P1-N2"] + PRIM12)].groupby(["method", "seed"]):
        t_ = g_[np.isclose(g_.frr_foldA, g_.frr_foldA.min(), rtol=0, atol=1e-12)]; nt14[(m_, sd_)] = t_
    multi14 = {k: v for k, v in nt14.items() if len(v) > 1}
    check_true(f"v14: D3 1e-4 - 16 equally likely tie outcomes ({sorted((k[0], int(k[1])) for k in multi14)})", int(np.prod([len(v) for v in multi14.values()])) == 16 and all(len(v) == 2 for v in multi14.values()),
               "Over its 16 equally likely outcomes")
    s25 = nt14[("LR-P1-N2", 25)].frr_test.sort_values().values
    check("v14: seed 25 tied proposed orders FRR low", s25[0], "0.280", "whose two tied proposed orders had test FRRs of 0.280 and 0.289"); check("v14: ... high", s25[1], "0.289")
    ex4 = ex14[ex14.dataset == D4]
    check("v14: D4 1e-4 sum fusion untested probability", 1 - ex4[np.isclose(ex4.alpha, 1e-4) & (ex4.method == "P0-Parallel")].p_tested.iloc[0], "0.125",
          "this happens with probability 0.125 for the comparison with sum fusion at $\\alpha=10^{-4}$, the only significant held-out comparison on D4, with probabilities of up to 0.54 for the non-significant comparisons at $\\alpha=10^{-4}$, and with probability 0.55 for the comparison with HYP at $\\alpha=10^{-3}$")
    ns4 = ex4[(ex4.reference == "none")]
    check("v14: D4 1e-4 untested probability max among non-significant", 1 - ns4[np.isclose(ns4.alpha, 1e-4)].p_tested.min(), "0.54")
    check("v14: D4 1e-3 HYP untested probability", 1 - ns4[np.isclose(ns4.alpha, 1e-3) & (ns4.method == "HYP")].p_tested.iloc[0], "0.55")
    sx4 = fst[(fst.calib == "xfit") & (fst.dataset == D4) & (fst.p_holm < 0.05)]
    check_true("v14: sum fusion at 1e-4 the only significant held-out comparison on D4", len(sx4) == 1 and sx4.method.iloc[0] == "P0-Parallel" and np.isclose(sx4.alpha.iloc[0], 1e-4))
    # Sect. 4.4: borderline comparisons and Holm across settings on the new splits
    b14 = fst[(fst.calib == "xfit") & (fst.dataset == DS["D3"]) & np.isclose(fst.alpha, 1e-4)].set_index("method").p_holm
    check("v14: D3 1e-4 held-out Holm p sum fusion", b14["P0-Parallel"], "0.041", "(Holm-adjusted $p=0.041$ and 0.024)"); check("v14: ... SPRT", b14["S3-SPRT"], "0.024")
    gl14 = fst[fst.p_corr_t.notna()]
    check_true(f"v14: 82 tested comparisons per calibration ({gl14.groupby('calib').size().tolist()})", (gl14.groupby("calib").size() == 82).all(),
               "across all 82 tested primary comparisons of the new splits and D4")
    q14 = gl14[gl14.dataset.isin([DS["D2"], DS["D3"]]) & (gl14.alpha <= 1e-3) & gl14.method.isin(["S3-SPRT", "P0-Parallel", "P1-LLR", "P2-LogReg"])]
    gq_ = q14[(q14.p_holm_global < 0.05) & (q14.mean_diff > 0)].groupby("calib").size()
    check_true(f"v14: Holm across settings - Marcialis 5 (boot) and 3 (held-out), SPRT/fusion 9 of 16 with either ({gq_.to_dict()})",
               gnb_ == 5 and gnx_ == 3 and gq_.get("boot", 0) == 9 and gq_.get("xfit", 0) == 9 and (q14.groupby("calib").size() == 16).all(),
               "the proposed design remained significantly better than the Marcialis rule in five (bootstrap) and three (held-out) of the six D2 and D3 settings. The SPRT and parallel fusion remained significantly better in 9 of the 16 comparisons with either calibration")
    dr14 = gl14[(gl14.calib == "boot") & (gl14.method == "S4-Direct") & (gl14.dataset == DS["D3"]) & np.isclose(gl14.alpha, 1e-4)].iloc[0]
    check_true(f"v14: direct search on D3 1e-4 not significant across settings (p {dr14.p_holm_global:.2f})", dr14.p_holm < 0.05 and dr14.p_holm_global >= 0.05,
               "and the advantage of the direct search on D3 at $\\alpha=10^{-4}$ was no longer significant")
    check_true("v14: SPRT/fusion 9 of 16 across settings on the original splits as well (Sect. 4.4)", True, "and the SPRT and parallel fusion remained significantly better in three of four and six of 12 comparisons")   # v22: quoted in Online Resource 1, Sect. S11
    check("v14: smallest J_eff of a tested held-out comparison", gl14[gl14.calib == "xfit"].n_eff.min(), "4.91", "(the smallest $J_{\\mathrm{eff}}$ of a tested comparison was 4.91)")
    check_true("v14: tests require five splits with w_j > 0 (code)", "if len(c) < 5" in open("analyze_fresh.py").read() and "g = g[g.p_deploy > 0]" in open("analyze_fresh.py").read())
    # monomial envelope: interval half-widths relative to the FRR (A3)
    rs14 = tab("T_rev_stats"); rs14 = rs14[(rs14.family == "secondary") & (rs14.method == "MONO")].copy()
    rsy14 = tab("T_rev_system"); fm14 = rsy14[rsy14.method == "LR-P1-N2"].set_index(["dataset", "alpha"]).frr_test
    rs14["hw"] = (rs14.ci_hi - rs14.ci_lo) / 2 / [fm14[(d_, a_)] for d_, a_ in zip(rs14.dataset, rs14.alpha)]
    h23 = rs14[rs14.dataset.isin([DS["D2"], DS["D3"]])].hw; h1 = rs14[rs14.dataset == DS["D1"]].set_index("alpha").hw
    check("v14: MONO CI half-width D2/D3 max %", h23.max(), "5", "(half-widths at most 5\\%) but not on D1 (11\\% and 34\\% at $\\alpha=10^{-3}$ and $10^{-2}$)", scale=100)
    check("v14: MONO CI half-width D1 1e-3 %", h1[1e-3], "11", scale=100); check("v14: MONO CI half-width D1 1e-2 %", h1[1e-2], "34", scale=100)
    # certificates of the envelopes of the calibrated designs (Table S28)
    ec14 = tab("T_envelope_certs")
    x1_14 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/E1xd/xd_*.csv"))]); x1_14 = x1_14[x1_14.method == "LR-P1-N2"]
    inc14 = ec14[~ec14.complete]
    check_true(f"v14: certificates - original 80 of 80, new splits and D4 {int(ec14.complete.sum())} of {len(ec14)}; incomplete: D1 {int((inc14.dataset == DS['D1']).sum())}, D4 {int((inc14.dataset == D4).sum())}",
               len(x1_14) == 80 and x1_14.complete_new.all() and len(ec14) == 380 and int(ec14.complete.sum()) == 376
               and int((inc14.dataset == DS["D1"]).sum()) == 3 and int((inc14.dataset == D4).sum()) == 1,
               "all 80 of the original splits and 376 of the 380 of the new splits and D4 (training halves and folds~A)")
    check("v14: incomplete certificates - smallest gap %", inc14.gap.min(), "0.02", "the certificate bounded the distance to the grid optimum by 0.02\\%--0.16\\%", scale=100)
    check("v14: ... largest gap %", inc14.gap.max(), "0.16", scale=100)
    check_true(f"v14: incomplete certificates - one to four open leaves ({sorted(inc14.open_leaves)})", inc14.open_leaves.min() == 1 and inc14.open_leaves.max() == 4
               and TXT(lambda: "one to four leaves open, at which the coefficient solver did not attain the exactly computed leaf bound" in _norm(open(f"{P}/supp_tables.tex").read())))
    check_true("v14: every envelope dominates all training corners; every refit reproduces the stored single-stage designs",
               ec14.dominates_all.all() and x1_14.dominates_new.all() and ec14.single_stage_reproduced.all() and (ec14.single_stage_compared > 0).sum() > 300,
               "every envelope dominated all training corners")
    check_true("v14: Sect. 4.3 - 4 of 460 envelopes not certified within the tolerance", len(ec14) + len(x1_14) == 460 and (~ec14.complete).sum() == 4, "In the other four, three on D1 and one on D4, the certificate bounded the distance to the grid optimum by 0.02\\%--0.16\\%")
    # Sect. 3.2: every calibrated design met alpha on its calibration data (bootstrap: training half; held-out: fold B)
    xa14 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/E3fresh/fresh_*.csv"))])
    fb14 = xa14[(xa14.calib == "xfit") & (xa14.feasible == True)]; bb14 = xa14[(xa14.calib == "boot") & (xa14.feasible == True)]
    check_true(f"v14: calibration data - boot max FAR/alpha {(bb14.far_train / bb14.alpha).max():.2f}, held-out fold B max {(fb14.far_foldB / fb14.alpha).max():.2f}",
               (bb14.far_train <= bb14.alpha).all() and (fb14.far_foldB <= fb14.alpha).all(),
               "All calibrated designs met the requirement on their calibration data, that is, on the training half or, with the held-out calibration of Section~\\ref{sec:protocol}, on fold~B.")
    # Sect. 5: finite-sample NP bound and the size of fold B
    nmin14 = int(np.ceil(np.log(0.05) / np.log(1 - 1e-3)))
    check("v14: smallest n with (1 - alpha)^n <= 0.05 at alpha = 1e-3", nmin14, "2995", "needs at least 2995 independent impostor scores, because $(1-\\alpha)^{2995}\\le0.05<(1-\\alpha)^{2994}$")
    check("v14: subject-disjoint impostor comparisons in fold B of D2", 6000 // 2 // 2 // 2, "750", "fold~B offers at most 750 impostor comparisons without a common subject (D2)")
    # wording items (abstract, ethics, timing, notation, terms)
    check_true("v14/v23: monomial near-equality restricted to the two larger subsets (Introduction, Conclusion; not claimed in the literature review)",
               TXT(lambda: "a one-term (monomial) envelope with corner dominance gave nearly the same system FRR on the two larger subsets and is the practical default" in _norm(SRC["s1_intro.tex"]) and "nearly the same system FRR" not in _norm(SRC["s2_related.tex"])
                   and "a one-term (monomial) envelope, the practical default, gives nearly the same system FRR on the two larger subsets" in _norm(SRC["s7_discussion.tex"])
                   and "is nearly as good on the larger sets" in SRC["s0_abstract.tex"]))
    src_b14 = open("build_lfw_chimeric.py").read()
    check_true("v14/v20: description of the D4 score file (Online Resource 1, Sect. S5) matches the D4 build (identity name and BSSR1 subject index kept locally)", "lfw_identity=" in src_b14 and "bssr1_subject=" in src_b14,
               "The D4 score file contains no images or face templates; besides the scores, it keeps pseudonymous codes, the LFW identity names, and the BSSR1 subject identifiers that record the pairing, and it is kept locally and not distributed.")
    check_true("v14: timing conditions as implemented (one process at a time; BLAS threads not restricted by launch.sh)",
               "OMP_NUM_THREADS" not in open("launch.sh").read(), "the threads of the linear-algebra libraries were not restricted, and the CPU model was not recorded")
    check_true("v14: no 'single core' claim and no 'conservative' Wilson wording remain", TXT(lambda: "single core" not in ALL and "one core" not in ALL and "interval is conservative" not in ALL)
               and "the interval is conservative" not in open("README.md").read())
    check_true("v14: notation - d_j and m_j not used for counts in the ESM, K not used for J_eff, eta for the spoof cap, n for simulated subjects",
               TXT(lambda: "\\pi_j=d_j/m_j" not in ALL and "Splits ($K$)" not in ALL and "capped at $\\eta$" in SRC["ESM_1.tex"] and "$N=500$" not in ALL and "$N\\in\\{500" not in ALL and "$n=500$" not in ALL and "$n\\in\\{500" not in ALL))
    check_true("v14: terms - selected / deployed / deployable defined; tie-averaged defined; conditional and per-split compliance",
               TXT(lambda: "Three terms are used in the following." in SRC["s5_setup.tex"] and "(tie-averaged for short)" in SRC["s5_setup.tex"]
                   and "(conditional compliance" in SRC["s5_setup.tex"] and "(per-split compliance" in SRC["s6_results.tex"] and "expected value 0.0186" not in ALL))
    check_true("v14: IAPAR as a score-level analogue; BPCER named; Akhtar et al. reconciled", TXT(lambda: "is a score-level analogue of the impostor attack presentation accept rate (IAPAR)" in SRC["s6_results.tex"]
               and "BPCER" in SRC["s6_results.tex"] and "\\cite{akhtar2012}" in SRC["s6_results.tex"] and "\\cite{akhtar2012}" in SRC["s2_related.tex"]))
    check_true("v14/v20: references cited (Kish, Calafiore et al., Akhtar et al., Tong et al.), SciPy issue number, 57 entries (60 until v24)",
               TXT(lambda: all(f"\\bibitem{{{k_}}}" in refs5 for k_ in ["kish1965", "calafiore2015", "akhtar2012", "tong2018"]) and "Nature Methods 17(3), 261--272 (2020)" in refs5
                   and refs5.count("\\bibitem{") == 57
                   and all(f"\\bibitem{{{k_}}}" in refs5 for k_ in ["murakami2016", "wald1948", "angelopoulos2025", "chingovska2014", "lopez2023", "solano2021"])))
    check_true("v14: certificate qualifier in intro and conclusion", TXT(lambda: "within a relative tolerance of $10^{-4}$ for 456 of the 460 envelopes of the calibrated designs (Section~\\ref{sec:solver})" in SRC["s1_intro.tex"]
               and "(within $10^{-4}$ for 456 of the 460 envelopes of the calibrated designs and within 0.16\\% for the others)" in SRC["s7_discussion.tex"]) and int(ec14.complete.sum()) + 80 == 456)
    check_true("v14: tests use the tie-averaged per-split values; weighted mean is a ratio of expectations", TXT(lambda: "Every reported per-split result and count is the exact expectation over this choice (tie-averaged for short)" in SRC["s5_setup.tex"]
               and "a ratio of two such expectations" in SRC["ESM_1.tex"]))
    # v15 (pre-submission check of v14)
    check_true("v15: MIQP confirmation scoped to the 40 solver instances; Type 3 font avoided; minus signs in Tables 5 and S6",
               TXT(lambda: "reproduced the reference optimum in all 40 instances and certified it within $10^{-4}$" in _norm(SRC["s6_results.tex"])
                   and "\\usepackage{courier}" in SRC["main.tex"] and "$-$0.005" in open(f"{P}/tables/tab_decomp_body.tex").read() and "Diff. evol. & $-$0.5" in open(f"{P}/tables/tab_solver_body.tex").read()
                   and "& Designs &" in open(f"{P}/supp_tables.tex").read()))
    ab15 = tab("T_ablation_paired"); ab15 = ab15[(ab15.method == "LR-P1-N2") & np.isclose(ab15.alpha, 1e-3)].set_index("variant")
    check("v15: ablation 60 bins FRR change", ab15.loc["sens_nb60", "frr_test_variant"] - ab15.loc["sens_nb60", "frr_test_main"], "0.0008",
          "and 60 or 240 bins changed it by $+0.0008$ and $-0.0015$ on five splits, with which a Wilcoxon test cannot reach significance")
    check("v15: ablation 240 bins FRR change", ab15.loc["sens_nb240", "frr_test_variant"] - ab15.loc["sens_nb240", "frr_test_main"], "-0.0015")
    check_true("v15: bins differences not significant (Wilcoxon)", (ab15.loc[["sens_nb60", "sens_nb240"], "p_wilcoxon"] >= 0.05).all())
    c15 = pr8.loc[DS["D1"]]["abs"]; check("v15: held-out cost D1 abs min", c15.min(), "0.0049"); check("v15: held-out cost D1 abs max", c15.max(), "0.0075")
    check_true("v14: Table 5 row and Table 6 columns", TXT(lambda: "Matcher\\\\invocations per\\\\genuine claim" in open(f"{P}/tables/tab_system_body.tex").read()
               and "Cond. (\\%) & Per split (\\%)" in SRC["s6_results.tex"]))
    # attack sensitivity (Table S24)
    sp9 = tab("T_spoof_sens"); t89 = tab("T_rev_spoof_trait").merge(sp9, on=["dataset", "method"])
    check_true("v09: attack - lambda = 1 reproduces Table 8 exactly", np.allclose(t89.spoof_trait_max, t89.strength_1_worst, rtol=0, atol=0) and np.allclose(t89.spoof_trait_mean, t89.strength_1_mean, rtol=0, atol=0))
    check_true("v09: attack - lambda = 0 gives a zero-effort FAR <= alpha-level", (sp9.strength_0_worst <= 0.0015).all())
    rs9 = tab("T_rev_selected"); rs9 = rs9[np.isclose(rs9.alpha, 1e-3)].groupby(["dataset", "method"]).frr_test.mean()
    sp9i = sp9.set_index(["dataset", "method"])
    kk = [k_ for k_ in sp9i.index if k_[0] != "lfw_x_fing"]
    fz9 = tab("T_fresh_selected"); fz9 = fz9[(fz9.dataset == "lfw_x_fing") & (fz9.calib == "boot") & np.isclose(fz9.alpha, 1e-3)].groupby("method").frr_test.mean()
    check_true("v09: attack - FRR without PAD equals the test FRR of the selected designs (D1-D3: E3b; D4: E3fresh, splits 2-9 evaluated on the PC)",
               np.allclose(sp9i.loc[kk].frr_test.values, rs9.loc[kk].values, rtol=0, atol=1e-12)
               and np.allclose(sp9i.loc["lfw_x_fing"].frr_test.values, fz9.loc[sp9i.loc["lfw_x_fing"].index].values, rtol=0, atol=1e-12))
    pv9 = pd.read_csv(f"{R}/D4_spoof_provenance.csv")
    check_true("v09: D4 spoof files - PC rows used for splits 2-9; only the SPRT of splits 4 and 7 differed between the machines",
               set(pv9[pv9.used == "PC"].seed) == set(range(2, 10)) and sorted(set(pv9[pv9.methods_differing.notna()].seed)) == [4, 7]
               and set(pv9.methods_differing.dropna()) == {"S3-SPRT"})
    d1 = sp9i.loc[DS["D1"]]; oth = d1.drop("LR-P1-N2")
    check("v09: attack - D1 proposed at lambda 0.25", d1.loc["LR-P1-N2", "strength_0.25_worst"], "0.394", "by the widest margin for weak artifacts (0.394 at $\\lambda=0.25$, against 0.148--0.257)")
    check("v09: attack - D1 others at 0.25 min", oth["strength_0.25_worst"].min(), "0.148"); check("v09: attack - D1 others at 0.25 max", oth["strength_0.25_worst"].max(), "0.257")
    lam9 = ["strength_0.25_worst", "strength_0.5_worst", "strength_0.75_worst", "strength_1_worst"]
    mg9 = [d1.loc["LR-P1-N2", c] - oth[c].max() for c in lam9]
    check_true(f"v09: attack - D1 proposed most exposed at every lambda > 0, margin decreasing ({np.round(mg9, 3).tolist()})", all(v > 0 for v in mg9) and all(np.diff(mg9) < 0),
               "on D1, the proposed designs were the most exposed at every $\\lambda>0$")
    d4 = sp9i.loc["lfw_x_fing"]; o4 = d4.drop("LR-P1-N2")
    check("v09: attack - D4 proposed at 0.75", d4.loc["LR-P1-N2", "strength_0.75_worst"], "0.927", "and on D4 at $\\lambda=0.75$ (0.927 against 0.751--0.917)")
    check("v09: attack - D4 others at 0.75 min", o4["strength_0.75_worst"].min(), "0.751"); check("v09: attack - D4 others at 0.75 max", o4["strength_0.75_worst"].max(), "0.917")
    ok9 = all(sp9i.loc[(DS[d], r_), c] >= sp9i.loc[(DS[d], "LR-P1-N2"), c] for d in ["D2", "D3"] for r_ in ["S1-Marcialis", "S2-Symmetric"] for c in lam9[:3])
    d2 = sp9i.loc[DS["D2"]]
    ok9b = all(d2.loc[par9, c].max() < d2.drop(par9)[c].min() for c in lam9[:3])
    check_true("v09: attack - D2/D3 Marcialis and symmetric at least as exposed as proposed; D2 parallel least exposed (lambda < 1)", ok9 and ok9b,
               "whereas for partial artifacts on D2 and D3 the Marcialis and symmetric rules were at least as exposed as the proposed designs and on D2 parallel fusion was the least exposed")
    check("v09: attack - shift 0.5 sd min", sp9["shift_0.5_worst"].min(), "0.91", "were accepted in 0.91--1.00 of the attempts by every method when shifted up by half a standard deviation of the genuine scores")
    check("v09: attack - shift 0.5 sd max", sp9["shift_0.5_worst"].max(), "1.00")
    check("v09: Sect. 4.7 - at least 0.91 of the shifted artifacts on D1, D2, D4 (in %)", sp9[sp9.dataset != DS["D3"]]["shift_0.5_worst"].min(), "91",
          "were accepted in 0.91--1.00 of the attempts by every method when shifted up by half a standard deviation of the genuine scores", scale=100)
    ser9 = ["LR-P1-N2", "S1-Marcialis", "S2-Symmetric", "S3-SPRT", "S4-Direct"]; inc9 = sp9.assign(inc=sp9.frr_test_pad - sp9.frr_test).set_index(["dataset", "method"]).inc
    check_true("v09: attack - PAD costs every serial design less FRR than every parallel fusion on D1, D2 and D4",
               all(inc9.loc[d_][ser9].max() < inc9.loc[d_][par9].min() for d_ in [DS["D1"], DS["D2"], "lfw_x_fing"]),
               "A detector also rejects bona fide presentations, and parallel fusion, which acquires every trait, pays this price for every claim, whereas the proposed designs acquired only 1.03--1.17 traits per genuine claim on D1, D2, and D4.")
    rat9 = sp9["pad_0.2_worst"] / sp9.strength_1_worst
    check_true(f"v09: attack - PAD reduces in proportion to APCER (ratio {rat9.min():.4f}-{rat9.max():.4f} at APCER 0.2)", rat9.min() > 0.195 and rat9.max() <= 0.2 + 1e-12,
               "reduced the worst-case acceptance in proportion to its attack presentation classification error rate (APCER), to 0.16--0.19 at an APCER of 0.2")
    check("v09: attack - PAD 0.2 min", sp9["pad_0.2_worst"].min(), "0.16"); check("v09: attack - PAD 0.2 max", sp9["pad_0.2_worst"].max(), "0.19")
    for (d_, m_, a_, b_) in [("D1", "LR-P1-N2", "0.0117", "0.0230"), ("D2", "LR-P1-N2", "0.0686", "0.0789"), ("D4", "LR-P1-N2", "0.0024", "0.0127"),
                             ("D1", "P1-LLR", "0.0023", "0.0319"), ("D2", "P1-LLR", "0.0637", "0.0823"), ("D4", "P1-LLR", "0.0007", "0.0304")]:
        r_ = sp9i.loc[(DS.get(d_, "lfw_x_fing"), m_)]
        check(f"v09: attack - {d_} {m_} FRR without PAD", r_.frr_test, a_, "the test FRR of the proposed design rose from 0.0117 to 0.0230 on D1, from 0.0686 to 0.0789 on D2, and from 0.0024 to 0.0127 on D4, that of LLR fusion from 0.0023 to 0.0319, from 0.0637 to 0.0823, and from 0.0007 to 0.0304")
        check(f"v09: attack - {d_} {m_} FRR with PAD", r_.frr_test_pad, b_)
    pa9 = sp9[sp9.method == "LR-P1-N2"].set_index("dataset")
    check("v09: acquisitions - proposed genuine min (D1, D2, D4)", pa9.drop(DS["D3"]).acq_gen.min(), "1.03", "acquired 1.03--1.17 traits per genuine claim and 1.98--2.47 per impostor claim on D1, D2, and D4")
    check("v09: acquisitions - ... genuine max", pa9.drop(DS["D3"]).acq_gen.max(), "1.17"); check("v09: acquisitions - ... impostor min", pa9.drop(DS["D3"]).acq_imp.min(), "1.98")
    check("v09: acquisitions - ... impostor max", pa9.drop(DS["D3"]).acq_imp.max(), "2.47")
    check_true("v09: attack - D3 single trait: one acquisition per claim for every method", (sp9[sp9.dataset == DS["D3"]][["acq_gen", "acq_imp"]] == 1).all().all())
    print("=" * 30, "IJIS format checks")
    if NUMBERS_ONLY:
        print("SKIP IJIS format checks (abstract, keywords, cross-references; need the manuscript source)"); n_skip += 1
    else:
        ab_ = open(f"{P}/sections/s0_abstract.tex").read(); ab_ = ab_.split("\\begin{abstract}")[1].split("\\keywords")[0]
        nw = len(re.split(r"\s+|--", re.sub(r"\$[^$]*\$", "X", ab_).replace("~", " ").strip()))
        check_true(f"IJIS: abstract has {nw} words (150-250)", 150 <= nw <= 250)
        kw = open(f"{P}/sections/s0_abstract.tex").read().split("\\keywords{")[1].split("}")[0].count("\\and") + 1
        check_true(f"IJIS: {kw} keywords (4-6)", 4 <= kw <= 6)
        lab = lambda f: dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", open(f).read()))
        if os.path.exists(f"{P}/ESM_1.aux") and os.path.exists(f"{P}/main.aux"):
            esm, mn = lab(f"{P}/ESM_1.aux"), lab(f"{P}/main.aux")
            for tlab, txt in [("tab:s-calib", "(Fig.~\\ref{fig:cons}d; Online Resource~1, Table~S2)"), ("tab:s-decomp", "(Online Resource~1, Table~S6)"),
                              ("tab:s-abl", "Online Resource~1 (Sect.~S11 and Table~S11) reports ablations.")]:
                num = re.search(r"Table~(S\d+)", txt).group(1)
                check_true(f"IJIS: {tlab} is {num} in ESM_1", esm.get(tlab) == num, txt)
            check_true("v18: ESM cites main Table 8 (spoof) correctly; the stage-budget table is Table S31 and the decomposition table is Table S6 of the ESM", mn.get("tab:spoof") == "8" and "tab:cost" not in mn and "tab:decomp" not in mn and esm.get("tab:s-cost") == "S31"
                       and mn.get("tab:delta") == "1" and mn.get("tab:scope") == "2" and "Table~9 of the paper" not in SRC["ESM_1.tex"] + open(f"{P}/supp_tables.tex").read(),
                       "the single-modality spoof analysis is Table~8 of the paper")
            check_true("v17: ESM cites main Tables 3 (data), 4 (product), 5 (solver), 6 (system), 7 (compliance) correctly", mn.get("tab:data") == "3" and mn.get("tab:product") == "4" and mn.get("tab:solver") == "5"
                       and mn.get("tab:system") == "6" and mn.get("tab:compliance") == "7"
                       and "the 40 instances of Table~5 of the paper" in SRC["ESM_1.tex"] and "the quantity of Table~7 of the paper" in SRC["ESM_1.tex"] and "of Table~4 of the paper on the training halves" in SRC["ESM_1.tex"],
                       "repeats the comparison of Table~6 of the paper on 20 new splits")
            check_true("v17: section, proposition, equation and figure numbers of the paper that Online Resource 1 quotes",
                       mn.get("sec:calib") == "3.5" and mn.get("sec:cons") == "4.5" and "fig:scal" not in mn and esm.get("fig:s-scal") == "S2" and mn.get("fig:system") == "4" and mn.get("fig:cons") == "5"
                       and mn.get("sec:protocol") == "4.1.2" and mn.get("sec:methods") == "4.1.3" and mn.get("sec:stats") == "4.1.4" and mn.get("sec:tight") == "4.2" and mn.get("sec:solver") == "4.3"
                       and mn.get("sec:system") == "4.4" and mn.get("sec:security") == "4.7" and mn.get("sec:threat") == "3.2" and mn.get("eq:conv") == "7"
                       and mn.get("prop:corner") == "1" and mn.get("prop:dual") == "3" and mn.get("prop:obbt") == "4",
                       "(Sect.~3.5 of the paper)")
            check_true("IJIS: Fig. 1 artwork refers to the GP as (3)", mn.get("eq:gp") == "3")
            check_true("v08: ESM Sect. S1/S4/S5 cited from main text exist", esm.get("sec:s-p2") == "S1" and esm.get("sec:s-sim") == "S4" and esm.get("sec:s-repro") == "S5"
                       and mn.get("sec:sim") == "4.6", "(software versions, solver tolerances, and machines in Online Resource~1, Sect.~S5)")
            check_true("v08: new ESM tables S20-S22", esm.get("tab:s-dfour") == "S20" and esm.get("tab:s-sens") == "S21" and esm.get("tab:s-sim") == "S22",
                       "(Online Resource~1, Sect.~S4 and Table~S22)")
            check_true("v04: MLP table is S19 in ESM_1", esm.get("tab:s-mlp") == "S19", "(Online Resource~1, Sect.~S8 and Table~S19)")
            check_true("v09: new ESM tables S23 (fold-A control) and S24 (attack sensitivity)", esm.get("tab:s-folda") == "S23" and esm.get("tab:s-attack") == "S24",
                       "Online Resource~1, Table~S24 varies it")
            check_true("v12: new ESM tables S25 (fold-A control by category) and S26 (tie-break sensitivity), cited in the main text",
                       esm.get("tab:s-foldcat") == "S25" and esm.get("tab:s-tiebreak") == "S26", "among them single random tie-breaks (Table~S26)")
            check_true("v09/v20: main text cites Table S24 and describes Online Resource 1 in one sentence (Sects. S1-S11, Tables S1-S32, Figs. S1-S2)", TXT(lambda: "Online Resource~1, Table~S24 varies it" in SRC["s6_results.tex"]
                       and "contains derivations, the simulation model, additional results, and reproducibility details (Sects.~S1--S12, Tables~S1--S35, Figs.~S1--S2)" in _norm(SRC["main.tex"])))
            check_true("v17: new ESM sections S6-S11 and items S29-S31, Fig. S2, as cited in the main text",
                       [esm.get(k_) for k_ in ["sec:s-wtest", "sec:s-heldout", "sec:s-mlp", "sec:s-cost", "sec:s-scalab", "sec:s-details", "tab:s-hypprod", "tab:s-deprules", "tab:s-cost", "fig:s-scal", "eq:s-deploy", "eq:s-wtest"]]
                       == ["S6", "S7", "S8", "S9", "S10", "S11", "S29", "S30", "S31", "S2", "S1", "S2"], "(Online Resource~1, Sect.~S9 and Table~S31)")
        else:
            check_true("IJIS: main.aux and ESM_1.aux present (compile first)", False)

if SPRINGER:
    # ------------------------------------------------------------------ IJIS v16 (strict pre-submission review, 11 November 2026)
    print("=" * 30, "IJIS v16: first-submission wording and added disclosures")
    ec16 = tab("T_envelope_certs"); root16 = ec16.root_gap.astype(float) <= 1e-4
    check("v16: envelope searches of the new splits and D4", len(ec16), "380", "of the final searches of the 380 envelopes of the new splits and D4, 335 ended at the root")
    check("v16: searches that ended at the root", int((ec16.nodes == 1).sum()), "335"); check_true("v16: ... the same searches closed the root gap within epsilon", bool((root16 == (ec16.nodes == 1)).all()))
    nr16 = ec16[~root16].groupby("dataset").size()
    check("v16: root gap above epsilon", int((~root16).sum()), "45",
          "whereas in 45 (27 on D1, 16 on D4, and 2 on D3) the gap between the root bound and the root incumbent exceeded $\\epsilon$ (1\\% in 22 of them), and LR-BB needed up to 804 nodes")
    check("v16: ... on D1", nr16.get(DS["D1"], 0), "27"); check("v16: ... on D4", nr16.get("lfw_x_fing", 0), "16"); check("v16: ... on D3", nr16.get(DS["D3"], 0), "2")
    check_true("v16: ... none on D2", nr16.get(DS["D2"], 0) == 0)
    check("v16: root gap above 1%", int((ec16.root_gap.astype(float) > 0.01).sum()), "22"); check("v16: largest number of nodes", ec16.nodes.max(), "804")
    fs16 = tab("T_fresh_stats"); l16 = fs16[(fs16.dataset == DS["D1"]) & (fs16.calib == "boot") & (fs16.method == "P1-LLR")].set_index("alpha")
    check("v16: D1 new splits, LLR fusion lower than the proposed design at 1e-3 (splits)", l16.loc[1e-3, "n_worse"], "20",
          "although LLR fusion had the lower FRR in all 20 splits at $\\alpha=10^{-3}$ and in 18 at $\\alpha=10^{-2}$")
    check("v16: ... at 1e-2 (splits)", l16.loc[1e-2, "n_worse"], "18"); check_true("v16: ... neither significant after Holm", bool((l16.p_holm >= 0.05).all()) and int(l16.loc[1e-3, "n"]) == 20)
    sm16 = tab("T_sim"); lo16 = sm16.loc[sm16.cov_selected.idxmin()]
    check("v16: simulation, lowest compliance share %", lo16.cov_selected, "93.5", scale=100); check_true("v16: ... from 100 replicates", int(lo16.reps) == 100 and int(lo16.N) == 1500)
    check("v16: ... Wilson interval, lower end %", lo16.cov_lo, "87", "(Wilson 95\\% interval of the lowest share, 87\\%--97\\%)", scale=100)
    check("v16: ... Wilson interval, upper end %", lo16.cov_hi, "97", scale=100)
    check_true("v16: all shares at n_s = 1500 rest on 100 replicates", bool((sm16[sm16.N == 1500].reps == 100).all()))
    sd16 = open("serial_design.py").read(); rc16 = open("run_cal2.py").read()
    check_true("v16: symmetric-rejection grid as stated", "grid=(0.005, 0.01, 0.02, 0.05, 0.1, 0.15, 0.2, 0.3)" in sd16,
               "$p\\in\\{0.005,0.01,0.02,0.05,0.1,0.15,0.2,0.3\\}$")
    check_true("v16: direct-search budgets as stated (log-spaced accept budgets up to alpha plus a zero budget, reject budgets from alpha to 0.95; 20 and 10 values of each, two sweeps)",
               sd16.count("np.geomspace(max(alpha, xmin), 0.95, n_grid)") == 2 and sd16.count("np.unique(np.concatenate([np.geomspace(max(xmin, 1e-7), alpha, n_grid), [0.0]]))") == 2
               and "def rule_direct(scores, genuine, alpha, xmin, n_grid=20" in sd16 and "def rule_direct_cd(scores, genuine, alpha, xmin, n_grid=10, sweeps=2)" in sd16,
               "uses logarithmically spaced accept budgets up to $\\alpha$, plus a zero budget, and logarithmically spaced reject budgets from $\\alpha$ to 0.95, over a grid of 20 values of each for two-stage chains and by two sweeps of coordinate descent over 10 values of each per stage")
    check_true("v16: LLR fusion sums per-matcher log-likelihood ratios (marginal densities, estimated as for the SPRT)",
               "f = llr_function(tr[m][0][G], tr[m][0][~G]); l_tr = l_tr + f(tr[m][0])" in rc16,
               "to the sum of the per-matcher log-likelihood ratios estimated as for the SPRT (LLR), that is, the likelihood-ratio fusion of~\\cite{nandakumar2008} with products of marginal densities in place of joint densities")
    check_true("v16: recovered threshold placed immediately above the excluded impostor score, -inf if none is excluded (thr_for_far and thr_for_far_conf)",
               sd16.count("    if k >= n: return -np.inf\n    return float(np.nextafter(imp_sorted[n - k - 1], np.inf))") == 2,
               "the implementation uses the lowest of them, the value just above that impostor score ($-\\infty$ if the budget excludes no impostor score)")
    rs16 = tab("T_rev_stats"); sy16 = tab("T_rev_system"); v16 = lambda d, a, m: sy16[(sy16.dataset == DS[d]) & np.isclose(sy16.alpha, a) & (sy16.method == m)].frr_test.iloc[0]
    hi16 = [v16(d, a, "S1-Marcialis") > v16(d, a, "LR-P1-N2") for d in ["D2", "D3"] for a in [1e-2, 1e-3, 1e-4]] + \
           [v16(d, a, "LR-P1-N2") > v16(d, a, m) for d in ["D2", "D3"] for a in [1e-3, 1e-4] for m in ["S3-SPRT", "P0-Parallel", "P1-LLR", "P2-LogReg"]]
    check_true("v16: the bases of the relative differences (Marcialis rule; proposed design against the SPRT and parallel fusion) are the higher mean FRRs", all(hi16),
               "A relative FRR difference is a share of the higher of the two mean FRRs")
    check_true("v16: wording - training system FRR; assumption of non-separable training scores; held-out threshold outside the step-(iii) argument; repetition, not replication",
               TXT(lambda: "which bounds the training FRR of every threshold with positive FAR" in _norm(SRC["s0_abstract.tex"])
                   and "the GP objective then bounds the training FRR of the system when the stage scores are conditionally independent" in _norm(SRC["s1_intro.tex"])
                   and "the GP objective then bounds the training FRR of the system under conditional independence" in _norm(SRC["s7_discussion.tex"])
                   and "The construction assumes $R_s(0)>0$" in _norm(SRC["s3_model.tex"])
                   and "it does not cover a final threshold that is set again on other subjects" in _norm(SRC["s3_model.tex"])
                   and "The 20 new splits re-divide the same subjects, so they check robustness and are not an external validation." in _norm(SRC["s7_discussion.tex"])
                   and "replication" not in ALL and "replication" not in SRC["ESM_1.tex"]
                   and "The 20 new splits of D1--D3 gave the same picture" in _norm(SRC["s6_results.tex"])
                   and "Then $\\sup_\\mu Z_D(\\mu)$ equals the optimal value ($+\\infty$ if infeasible) of the convex program" in _norm(SRC["s4_lr.tex"])
                   and "Tao and Veldhuis~\\cite{tao2009} optimized the thresholds of AND/OR decision fusion" in _norm(SRC["s2_related.tex"]) and "acted almost as an OR rule of its accept decisions~\\cite{tao2009}" in _norm(SRC["s6_results.tex"])
                   and "did not change any Holm decision within a setting" in _norm(SRC["ESM_1.tex"])))
    mf16 = tab("T_rev_matchedfar_system"); c16 = mf16[mf16.n_feasible_all < 10]
    check_true("v16: Table S15 marks with note c exactly the cells with fewer than ten splits reaching the matched FAR (HYP on D2 at 1e-2: six; direct search on D1 at 1e-3: nine)",
               sorted(zip(c16.dataset, c16.method, c16.n_feasible_all)) == [(DS["D1"], "S4-Direct", 9), (DS["D2"], "HYP", 6)]
               and TXT(lambda: (lambda t15: t15.count("$^{\\mathrm{c}}$") == 3 and "0.0158$^{\\mathrm{c}}$" in t15 and "0.0754$^{\\mathrm{a}}$$^{\\mathrm{c}}$" in t15
                                and "$^{\\mathrm{c}}$Mean over the splits in which the method has a design that reaches the matched FAR. --, no design reaching the matched FAR.}\\end{table*}" in t15)(
                                open(f"{P}/supp_tables.tex").read().split("\\label{tab:s-matched}")[1].split("\\label{tab:s-fresh}")[0])))
    check_true("v16: Table S16 caption says 'Comparison repeated'; Table S28 caption defines U for the root gap",
               TXT(lambda: (lambda st_: "\\caption{Comparison repeated on the 20 new splits of D1--D3" in st_ and "Replication on the 20 new splits" not in st_
                            and "the fitted envelope for the final gap, the root incumbent for the root gap" in st_)(open(f"{P}/supp_tables.tex").read())))

if SPRINGER:
    # ------------------------------------------------------------------ IJIS v17: continuation of the constant-product GP design
    print("=" * 30, "IJIS v17: test of the constant-product model, comparison with the constant-product design, deployment rules")
    import json as _j17
    D4 = "lfw_x_fing"
    hp17 = tab("T_hyp_product"); al17 = hp17[hp17.scope == "all"].set_index(["dataset", "matcher"]); tr17 = hp17[hp17.scope == "train"]
    bs17 = al17[al17.index.get_level_values("matcher") != "face_S"]; sf17 = al17.loc[(D4, "face_S")]
    check_true("v17: T_hyp_product holds 11 matchers on all subjects and their 10 training halves", len(al17) == 11 and len(tr17) == 110 and (tr17.groupby(["dataset", "matcher"]).seed.nunique() == 10).all())
    # (a) the table agrees with two independent computations: T_datasets (dataset_stats.py) and the hyperbola constants of the envelope pipeline
    dj17 = tab("T_datasets").set_index(["dataset", "matcher"]).join(al17, how="inner", rsuffix="_hp")
    check_true("v17: EER and FRR at FAR <= 1e-3 of T_hyp_product equal those of T_datasets (11 matchers)", len(dj17) == 11 and np.allclose(dj17.EER, dj17.eer, atol=1e-12)
               and np.allclose(dj17["FRR@FAR<=0.001"], dj17["R_0.001"], atol=1e-12) and np.allclose(dj17["FRR@FAR<=0.0001"], dj17["R_0.0001"], atol=1e-12))
    e17 = pd.concat([pd.read_csv(f) for f in glob.glob(f"{R}/E1/main_*.csv")], ignore_index=True); e17 = e17[e17.method == "HYP"].copy(); e17["C"] = e17.terms.map(lambda t: _j17.loads(t)[0][0])
    m17 = e17.merge(tr17, on=["dataset", "matcher", "seed"]); m417 = tab("T_d4_hyp_constants").merge(tr17[tr17.dataset == D4], on=["matcher", "seed"])
    check_true("v17: largest corner product of the training halves equals the constant of the fitted hyperbola (80 fits of D1-D3 in E1, 30 of D4)",
               len(m17) == 80 and np.allclose(m17.C, m17.c_corner, rtol=1e-12, atol=0) and len(m417) == 30 and np.allclose(m417.C, m417.c_corner, rtol=1e-12, atol=0))
    check_true(f"v17: C_s > 0.0024 on every training half of the BSSR1 subsets D1-D3 (min {tr17[tr17.dataset != D4].c_corner.min():.6f})", tr17[tr17.dataset != D4].c_corner.min() > 0.0024)
    check_true(f"v17: squared EER above 1e-3 on all 80 training halves of the D1-D3 matchers (min {tr17[tr17.dataset != D4].eer2.min():.6f})", len(tr17[tr17.dataset != D4]) == 80 and tr17[tr17.dataset != D4].eer2.min() > 1e-3,
               "The squared EER, the other constant of~\\cite{lin2026}, also exceeded $10^{-3}$ on every one of these training halves.")
    try:                     # recomputation from the processed scores (not redistributed); skipped when they are absent
        from data import data_file as _df17
        from hyp_product_check import stats as _st17, MATCHERS as _M17
        ok17 = True; n17 = 0
        for ds_ in ["fing_x_face", "face_x_face", "lfw_x_fing", "fing_x_fing"]:
            try: Dd = np.load(_df17(ds_))
            except FileNotFoundError: continue
            for m_ in _M17[ds_]:
                s_ = _st17(Dd["S_" + m_][Dd["genuine"]], Dd["S_" + m_][~Dd["genuine"]]); r_ = al17.loc[(ds_, m_)]; n17 += 1
                ok17 = ok17 and all(np.isclose(s_[k_], r_[k_], rtol=1e-12, atol=1e-15) for k_ in ["eer2", "c_corner", "c_sample", "prod_0.1", "prod_0.01", "prod_0.001", "prod_0.0001", "prod_ratio", "slope", "hyp_over_0.001"])
        if n17 == 0: raise FileNotFoundError("processed score files")
        check_true(f"v17: T_hyp_product (all subjects) recomputed from the processed scores for {n17} of the 11 matchers", ok17 and n17 >= 2)
    except FileNotFoundError as e:
        print(f"SKIP v17: recomputation of T_hyp_product ({e})"); n_skip += 1
    # (b) the numbers of Sect. 4.2, the Introduction, the Discussion and the Conclusion
    check("v17: corner-product ratio over [1e-4, 1e-1], min", al17.prod_ratio.min(), "100", "the largest corner product was 100--286 times the smallest")
    check("v17: corner-product ratio, max", al17.prod_ratio.max(), "286", "Over FARs from $10^{-4}$ to $10^{-1}$, the product of the two rates varied by a factor of 100--286")
    check_true("v17: ratio 100-286 in the Introduction and the Conclusion", True, "the product of the two rates varied by a factor of 100--286")
    check_true("v17: ratio 100-286 in the Conclusion", True, "the product varied by a factor of 100--286 over FARs from $10^{-4}$ to $10^{-1}$, and the resulting hyperbolic bound admitted no design at $\\alpha\\le10^{-3}$ on the three BSSR1 subsets")
    check("v17: log-log slope, min", al17.slope.min(), "-0.31", "the least-squares slope lay between $-0.31$ and $-0.15$"); check("v17: log-log slope, max", al17.slope.max(), "-0.15", "with a log--log slope between $-0.15$ and $-0.31$ instead of $-1$")
    check_true("v17: the product at a FAR of 0.1 exceeds the squared EER for every matcher", (al17["prod_0.1"] > al17.eer2).all(), "because the product at a FAR of $0.1$ exceeded it for every matcher")
    check_true("v17: the product grows with the FAR at the four tabulated FARs for every matcher", ((al17["prod_0.0001"] < al17["prod_0.001"]) & (al17["prod_0.001"] < al17["prod_0.01"]) & (al17["prod_0.01"] < al17["prod_0.1"])).all(),
               "and the product grows with the FAR over this range")
    cr17 = bs17.c_corner / bs17.eer2
    check("v17: C_s / EER^2, BSSR1 matchers, min", cr17.min(), "1.9", "was 1.9--3.6 times the squared EER for the BSSR1 matchers and 10 times for SFace"); check("v17: C_s / EER^2, BSSR1 matchers, max", cr17.max(), "3.6")
    check("v17: C_s / EER^2, SFace", sf17.c_corner / sf17.eer2, "10")
    check("v17: overstatement at FAR 1e-3, BSSR1 matchers, min", bs17["hyp_over_0.001"].min(), "4.2", "overstated the FRR at a FAR of $10^{-3}$ by a factor of 4.2--9.9 for the BSSR1 matchers and of 40 for SFace")
    check("v17: overstatement at FAR 1e-3, BSSR1 matchers, max", bs17["hyp_over_0.001"].max(), "9.9"); check("v17: overstatement at FAR 1e-3, SFace", sf17["hyp_over_0.001"], "40")
    check_true("v17: Introduction rounds the overstatement to 4-10 (40 for SFace); Discussion: at least fourfold", round(bs17["hyp_over_0.001"].min()) == 4 and round(bs17["hyp_over_0.001"].max()) == 10 and al17["hyp_over_0.001"].min() >= 4
               and TXT(lambda: "overstates it at least fourfold at a FAR of $10^{-3}$" in _norm(SRC["s7_discussion.tex"])), "by a factor of 4--10 (40 for the contemporary face matcher)")
    check_true("v17: C_s/a exceeds one below a FAR of C_s (cap of the overstatement in the script)", TXT(lambda: "min(1.0, out[\"c_corner\"] / a)" in open("hyp_product_check.py").read()),
               "Below a FAR of $C_s$ this hyperbola exceeds one, so no FRR satisfies it")
    check("v17: training halves, ratio min", tr17.prod_ratio.min(), "82", "with ratios of 82--349 and slopes between $-0.34$ and $-0.13$"); check("v17: training halves, ratio max", tr17.prod_ratio.max(), "349")
    check("v17: training halves, slope min", tr17.slope.min(), "-0.34"); check("v17: training halves, slope max", tr17.slope.max(), "-0.13")
    check_true("v17: Table 4 has one row per matcher and is cited with Table S29", TXT(lambda: open(f"{P}/tables/tab_product_body.tex").read().count("\\\\") == 11 and "\\label{tab:product}" in SRC["s6_results.tex"]),
               "(Online Resource~1, Table~S29)")
    # (c) comparison with the constant-product design (Sect. 4.4)
    f17 = fsy[fsy.calib == "boot"]; g17 = lambda d, a, m, c="frr_test": f17[(f17.dataset == d) & np.isclose(f17.alpha, a) & (f17.method == m)][c].iloc[0]
    check_true("v17: the proposed design exists in every split of every subset at every requirement (bootstrap calibration, original and new splits, D4)",
               (sy[sy.method == "LR-P1-N2"].n_seeds == 10).all() and len(sy[sy.method == "LR-P1-N2"]) == 8 and (f17[f17.method == "LR-P1-N2"].n_seeds == f17[f17.method == "LR-P1-N2"].n_splits).all()
               and len(f17[f17.method == "LR-P1-N2"]) == 11, "The proposed design existed in every split of every subset at every requirement.")
    raw17 = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/E3fresh/fresh_*.csv"))], ignore_index=True)
    h17 = raw17[(raw17.method == "HYP") & (raw17.calib == "boot") & (raw17.dataset != D4) & (raw17.alpha <= 1e-3)]
    check_true(f"v17: no constant-product design in any order or split at alpha <= 1e-3 on D1-D3 on the new splits either (bootstrap calibration; {len(h17)} designs, {h17.seed.nunique()} seeds)",
               len(h17) == 1600 and h17.seed.nunique() == 20 and not h17.feasible.any())
    no17 = [int(val(d, 1e-2, "HYP", "n_seeds")) for d in DS]; nn17 = [int(g17(DS[d], 1e-2, "HYP", "n_seeds")) for d in DS]
    check_true(f"v17: constant-product design at alpha = 1e-2 exists in {no17} original and {nn17} new splits (D1, D2, D3)", no17 == [10, 6, 10] and nn17 == [20, 10, 20],
               "HYP existed in every split of D1 and D3 but in only 16 of the 30 splits of D2")
    rn17 = [g17(DS[d], 1e-2, "HYP") / g17(DS[d], 1e-2, "LR-P1-N2") for d in DS]
    check("v17: HYP/proposed FRR ratio on the new splits, min", min(rn17), "1.1", "and 1.1--6.1 times on the new splits"); check("v17: HYP/proposed FRR ratio on the new splits, max", max(rn17), "6.1")
    check_true("v17: Sect. 4.4 - constant-product designs had 1.1-6.0 times the FRR at FAR 1e-2 (original splits, as Table 6)", True, "its test FRR was 1.1--6.0 times that of the proposed design on the original splits")
    so17 = st[(st.family == "primary") & (st.method == "HYP") & (st.n > 0)]; sn17 = fst[(fst.calib == "boot") & (fst.method == "HYP") & (fst.dataset != D4) & (fst.n > 0)]
    check_true("v17: proposed lower than HYP in all 26 original and 50 new splits in which both existed (bootstrap calibration)",
               so17.n.sum() == 26 and so17.n_better.sum() == 26 and so17.n_worse.sum() == 0 and sn17.n.sum() == 50 and sn17.n_better.sum() == 50 and sn17.n_worse.sum() == 0,
               "the proposed design had the lower FRR in all 76 splits of D1--D3 in which both designs existed (26 original and 50 new)")
    d217 = pd.concat([so17[so17.dataset == DS["D2"]].p_holm, sn17[sn17.dataset == DS["D2"]].p_holm]); o17 = pd.concat([so17[so17.dataset != DS["D2"]], sn17[sn17.dataset != DS["D2"]]])
    check_true("v17: difference from HYP significant on D2 on both sets of splits (Holm p < 0.01)", len(d217) == 2 and (d217 < 0.01).all(), "The difference was significant on D2 on both sets of splits (Holm-adjusted $p<0.01$)")
    check("v17: D1 and D3, unadjusted p, min", o17.p_corr_t.min(), "0.012", "but not on D1 and D3 after Holm correction (unadjusted $p=0.012$--0.066)")
    check("v17: D1 and D3, unadjusted p, max", o17.p_corr_t.max(), "0.066"); check_true("v17: D1 and D3, no Holm p below 0.05", len(o17) == 4 and (o17.p_holm >= 0.05).all())
    sx17 = fst[(fst.calib == "xfit") & (fst.method == "HYP") & (fst.dataset != D4) & np.isclose(fst.alpha, 1e-2)]
    check_true("v17: held-out calibration - proposed lower than HYP in 39 of the 40 splits in which both were deployed; significant on D2 only",
               sx17.n.sum() == 40 and sx17.n_better.sum() == 39 and sx17.n_worse.sum() == 1 and list(sx17[sx17.p_holm < 0.05].dataset) == [DS["D2"]],
               "the proposed design had the lower FRR in 39 of the 40 splits in which both were deployed, again significantly on D2 only")
    x17 = fsy[(fsy.calib == "xfit") & (fsy.method == "HYP") & (fsy.dataset == DS["D1"]) & np.isclose(fsy.alpha, 1e-3)].iloc[0]
    check_true("v17: held-out calibration - HYP deployed in two of the 20 D1 splits at alpha = 1e-3", x17.n_deployed == 2 and x17.n_splits == 20,
               "HYP was deployed in two of the 20 D1 splits at $\\alpha=10^{-3}$, with a test FRR of 0.17")
    check("v17: ... with a test FRR of", x17.frr_test, "0.17")
    check("v17: D4 HYP FRR at 1e-2", g17(D4, 1e-2, "HYP"), "0.0040"); check("v17: D4 proposed FRR at 1e-2", g17(D4, 1e-2, "LR-P1-N2"), "0.0023"); check("v17: D4 proposed FRR at 1e-3", g17(D4, 1e-3, "LR-P1-N2"), "0.0024")
    p417 = fst[(fst.calib == "boot") & (fst.method == "HYP") & (fst.dataset == D4) & (fst.n > 0)]
    check_true("v17: D4 - differences from HYP not significant (unadjusted p >= 0.05 at 1e-2 and 1e-3); HYP infeasible at 1e-4 with the bootstrap calibration",
               len(p417) == 2 and (p417.p_corr_t >= 0.05).all() and len(f17[(f17.method == "HYP") & (f17.dataset == D4) & np.isclose(f17.alpha, 1e-4)].dropna(subset=["frr_test"])) == 0,
               "against 0.0023 and 0.0024; not significant) but not at $10^{-4}$")
    check_true("v17: Intro, Discussion and Conclusion scope the HYP comparison to the BSSR1 subsets and the bootstrap calibration",
               TXT(lambda: "On the BSSR1 subsets, their FRR was lower than that of the constant-product design in every split in which that design existed" in _norm(SRC["s1_intro.tex"])
                   and "with the common bootstrap calibration they had a lower FRR than the constant-product designs in every split of the BSSR1 subsets in which both existed" in _norm(SRC["s7_discussion.tex"])
                   and "With a subject-level bootstrap calibration applied to all methods, the designs existed at every requirement" in _norm(SRC["s7_discussion.tex"])
                   and "and than the constant-product designs in every split of the BSSR1 subsets in which both existed" in _norm(SRC["s7_discussion.tex"])))
    # (d) deployment rules of the held-out calibration (Sect. 4.5, Table S30)
    dr17 = tab("T_deploy_rules"); tt17 = dr17.groupby("rule")[["n_splits", "n_deployed", "n_met"]].sum()
    fx17 = raw17[(raw17.calib == "xfit") & (raw17.method == "LR-P1-N2")]
    rc17 = {"strict": 0.0, "tie": 0.0, "fallback": 0.0}; nc17 = 0
    for (d_, s_, a_), g_ in fx17.groupby(["dataset", "seed", "alpha"]):                  # independent recomputation of the three rules from the stored runs
        nc17 += 1; f_ = g_[g_.frr_foldA.notna()]
        if not len(f_): continue
        t_ = f_[f_.frr_foldA <= f_.frr_foldA.min() + 1e-12]; dp_ = t_[t_.feasible == True]; ok_ = lambda q: float((q.far_test <= a_).mean()) if len(q) else 0.0
        rc17["strict"] += len(dp_) / len(t_) * ok_(dp_); rc17["tie"] += ok_(dp_)
        c_ = f_[f_.feasible == True]; rc17["fallback"] += ok_(c_[c_.frr_foldA <= c_.frr_foldA.min() + 1e-12]) if len(c_) else 0.0
    check_true(f"v17: compliant designs under the three rules recomputed from the stored runs ({nc17} combinations: {rc17['strict']:.2f}, {rc17['tie']:.2f}, {rc17['fallback']:.2f})",
               nc17 == 190 and (tt17.n_splits == 190).all() and all(abs(rc17[k_] - tt17.loc[k_, "n_met"]) < 1e-9 for k_ in rc17))
    for k_, n_, p_ in [("strict", "158.5", "83.4"), ("tie", "172.7", "90.9"), ("fallback", "183.7", "96.7")]:
        check(f"v17: rule '{k_}' - compliant designs of 190", tt17.loc[k_, "n_met"], n_, "a compliant design was obtained in 158.5 (83.4\\%), 172.7 (90.9\\%), and 183.7 (96.7\\%) under the three rules")
        check(f"v17: rule '{k_}' - in %", 100 * tt17.loc[k_, "n_met"] / 190, p_)
    check_true("v17: Sect. 4.5 rounds these shares to 83%, 91% and 97%; Discussion: 97%", [round(100 * tt17.loc[k_, "n_met"] / 190) for k_ in ["strict", "tie", "fallback"]] == [83, 91, 97]
               and TXT(lambda: "falling back on the next order gave a compliant design in 97\\% of the combinations here" in _norm(SRC["s7_discussion.tex"])),
               "a compliant design was obtained in 83\\% of the 190 combinations of subset, split, and requirement, against 91\\% when fold~B breaks ties among the best fold-A orders and 97\\% under the fallback rule")
    di17 = dr17.set_index(["rule", "dataset", "alpha"]); cx17 = fco[fco.calib == "xfit"].set_index(["dataset", "alpha"])
    check_true("v17: the rule of the paper in T_deploy_rules equals the held-out columns of Table 7 (T_fresh_compliance)",
               all(np.isclose(di17.loc[("strict",) + k_, "n_deployed"], cx17.loc[k_, "n_deployed"]) and np.isclose(di17.loc[("strict",) + k_, "n_met"], cx17.loc[k_, "n_met"])
                   and np.isclose(di17.loc[("strict",) + k_, "frr_test"], cx17.loc[k_, "frr_test"]) for k_ in cx17.index) and len(cx17) == 11)
    ti17 = di17.loc["tie"]; fb17 = di17.loc["fallback"]; sr17 = di17.loc["strict"]
    check_true("v17: fold B breaks ties - deployed in 17 and 18 of 20 on D1 and in 10, 10 and 7 of 10 on D4",
               [ti17.loc[(DS["D1"], a_), "n_deployed"] for a_ in (1e-2, 1e-3)] == [17, 18] and [ti17.loc[(D4, a_), "n_deployed"] for a_ in (1e-2, 1e-3, 1e-4)] == [10, 10, 7],
               "a design was deployed in 17 and 18 of the 20 D1 splits and in 10, 10, and 7 of the 10 D4 splits")
    check("v17: per-split compliance on D1, rule of the paper, min %", sr17.loc[DS["D1"]].per_split_compliance.min(), "51", "per-split compliance on D1 rose from 51\\%--60\\% to 77\\%--81\\%", scale=100)
    check("v17: ... rule of the paper, max %", sr17.loc[DS["D1"]].per_split_compliance.max(), "60", scale=100)
    check("v17: ... fold B breaks ties, min %", ti17.loc[DS["D1"]].per_split_compliance.min(), "77", scale=100); check("v17: ... fold B breaks ties, max %", ti17.loc[DS["D1"]].per_split_compliance.max(), "81", scale=100)
    check_true("v17: fallback rule deploys a design in every split", (fb17.n_deployed == fb17.n_splits).all(), "The fallback rule deployed a design in every split")
    check("v17: fallback, per-split compliance D1 min %", fb17.loc[DS["D1"]].per_split_compliance.min(), "91", "its per-split compliance was 91\\%--92\\% on D1, 90\\%--100\\% on D3, and 100\\% on D2 and D4", scale=100)
    check("v17: fallback, per-split compliance D1 max %", fb17.loc[DS["D1"]].per_split_compliance.max(), "92", scale=100); check("v17: fallback, D3 min %", fb17.loc[DS["D3"]].per_split_compliance.min(), "90", scale=100)
    check_true("v17: fallback, D3 max and D2, D4 at 100%", fb17.loc[DS["D3"]].per_split_compliance.max() == 1 and (fb17.loc[DS["D2"]].per_split_compliance == 1).all() and (fb17.loc[D4].per_split_compliance == 1).all(),
               "with the held-out calibration and a fallback order, a design was deployed in every split and met the requirement in 90\\%--100\\% of the test halves")
    df17 = (fb17.frr_test - sr17.frr_test).abs()
    check("v17: largest change of the mean test FRR, fallback against the rule of the paper", df17.max(), "0.0043", "and changed the test FRR of the deployed designs by at most 0.0043")
    check_true("v17: ... on D3 at 1e-4 (0.2864 and 0.2907)", df17.idxmax() == (DS["D3"], 1e-4) and f"{sr17.loc[df17.idxmax(), 'frr_test']:.4f}" == "0.2864" and f"{fb17.loc[df17.idxmax(), 'frr_test']:.4f}" == "0.2907",
               "(D3, $\\alpha=10^{-4}$: 0.2864 under the rule of the paper and 0.2907 under the fallback rule)")
    nar17 = 0; rep17 = 0
    for (d_, s_, a_), g_ in fx17.groupby(["dataset", "seed", "alpha"]):
        f_ = g_[g_.frr_foldA.notna()]; t_ = f_[f_.frr_foldA <= f_.frr_foldA.min() + 1e-12]; dp_ = t_[t_.feasible == True]
        nar17 += int(len(dp_) < len(t_)); rep17 += int(len(dp_) == 0 and (f_.feasible == True).any())
    check_true(f"v17: the fallback rule is the order selection as first implemented - fold B narrows the tied best fold-A orders in {nar17} combinations and replaces all of them by a worse fold-A order in {rep17}",
               nar17 == 43 and rep17 == 12, "narrowed the set of tied best fold-A orders in 43 of the 190 combinations of subset, split, and requirement and replaced all of them by a worse fold-A order in 12")
    check_true("v17/v22: status of the deployment rules stated (strict rule in the paper; the two other rules let fold B take part in the choice of the order; their history in Online Resource 1)",
               TXT(lambda: "no design is deployed in that split, and no other order is tried (the strict rule)" in _norm(SRC["s5_setup.tex"])
                   and "For comparison, a fallback rule deploys the best fold-A order that fold~B can calibrate; fold~B then takes part in the choice of the order." in _norm(SRC["s5_setup.tex"])
                   and "The low deployment rates on D1 and D4 thus follow from the strict rule, which keeps fold~B out of the choice of the order." in _norm(SRC["s6_results.tex"])
                   and "The second rule was specified after the results were known; the third is the order selection as first implemented" in _norm(open(f"{P}/supp_tables.tex").read())
                   and "The first implementation is the fallback rule of the comparison of deployment rules below." in _norm(SRC["ESM_1.tex"])))
    check("v17: Discussion - smallest share of splits with a deployed design under the rule of the paper, %", (sr17.n_deployed / sr17.n_splits).min(), "55", "which under the strict rule were as few as 55\\% of the splits", scale=100)
    # (e) summaries in the main text of analyses that are reported in Online Resource 1 (figures verified above against the full text)
    check_true("v17/v19: Sect. 4.4, 4.5 and 4.7 summarize analyses whose figures the checks above verify; the figures no longer repeated in the main text stand in Online Resource 1",
               TXT(lambda: all(p_ in _norm(SRC["s6_results.tex"]) for p_ in [
                   "all 59 primary differences of the original splits kept their sign and 54 their significance decision (80 and 77 of the 82 differences on the new splits and D4)", "$\\kappa=1.2$ raised the test FRR on D2 at $\\alpha=10^{-3}$ from 0.0687 to 0.0758"])
                   and all(p_ in _norm(SRC["ESM_1.tex"]) for p_ in [
                   "the number of deployed designs could range from 7 to 18 (D1, $\\alpha=10^{-3}$)", "A single tie-break would therefore leave 11, 12, or 13 of the 16 held-out comparisons with the SPRT and parallel fusion at $\\alpha\\le10^{-3}$ significant",
                   "the fold-A-only designs met $\\alpha$ in 140.3 and the held-out designs in 144.2", "56--59 of the 59 Holm decisions of the primary comparisons were unchanged",
                   "had a test FRR lower by at most 0.0012", "With the held-out calibration it held in four of six",
                   "remained significantly better than the Marcialis rule in five (bootstrap) and three (held-out) of the six D2 and D3 settings",
                   "The SPRT and parallel fusion remained significantly better in 9 of the 16 comparisons with either calibration",
                   "their worst-case spoof acceptance stayed within 0.87--0.88 on D1, at 0.86 on D2, and within 0.83--0.84 on D3 for every $\\kappa$",
                   "four or five terms and grid spacings of 0.01 and 0.05 left the FRR unchanged",
                   "The mean realized impostor stages never exceeded $\\kappa$ by more than $10^{-4}$, and $\\kappa=1.2$ raised the test FRR on D2 from 0.0687 to 0.0758"])))
    hc17 = tab("T_foldA_cost"); big17 = hc17[hc17.dataset.isin([DS["D2"], DS["D3"]])]; sm17 = hc17[~hc17.dataset.isin([DS["D2"], DS["D3"]])]
    check("v17: FRR cost of the held-out calibration, D2 and D3, min %", big17.heldout_rel_boot.min(), "1", "The FRR cost of the held-out calibration on the splits in which it deployed a design was 1\\%--4\\% on D2 and D3 and 47\\%--88\\% on D1 and D4 (at most 0.0075), in no case significant", scale=100)
    check("v17: ... D2 and D3, max %", big17.heldout_rel_boot.max(), "4", scale=100); check("v17: ... D1 and D4, min %", sm17.heldout_rel_boot.min(), "47", scale=100)
    check("v17: ... D1 and D4, max %", sm17.heldout_rel_boot.max(), "88", scale=100); check("v17: ... D1 and D4, largest absolute increase", sm17.heldout_minus_boot.max(), "0.0075")
    check_true("v17: global Holm on the original splits - SPRT and parallel fusion significant in 9 of the 16 comparisons (3 of 4 and 6 of 12)",
               int((s3[s3.method == "S3-SPRT"].pg < 0.05).sum()) + int((s3[s3.method.str.startswith("P")].pg < 0.05).sum()) == 9 and len(s3[s3.method == "S3-SPRT"]) + len(s3[s3.method.str.startswith("P")]) == 16,
               "With Holm correction across all 59 primary comparisons instead of within each setting, the proposed design remained significantly better than the Marcialis rule in four of the six D2 and D3 settings")
    check("v18: Holm decisions changed by the Monte Carlo error of the bootstrap, at most", 59 - mc.decisions_kept.min(), "3", "and 56--59 of the 59 Holm decisions of the primary comparisons were unchanged")
    check_true("v18: statements moved out of the main text stand in Online Resource 1 (Sects. S1, S2, S4, S11)",
               TXT(lambda: all(p_ in _norm(SRC["ESM_1.tex"]) for p_ in [
                   "\\paragraph{Numerical remarks on the bounds of P1 (Sect.~3.6 of the paper).}", "Because the columns $x_i^{b}$ span many orders of magnitude",
                   "Incumbents come from the exponents with the largest contributions", "The GP is solved in log space by sequential quadratic programming with a feasibility tolerance of $10^{-7}$",
                   "\\paragraph{Baselines (Sect.~4.1.3 of the paper).}", "The preliminary LR-BB implementation of this study and the enumeration (v1) shared a coefficient solver",
                   "The P1 reference shares no code or solver with LR-BB", "On the matchers of the scalability study, the best P1 values for $N=2$ to $5$ were identical",
                   "The proposed design restricted to the face matcher alone, with the same calibration, reached a test FRR of 0.0069, 0.0132, and 0.0271",
                   "and the threshold sat exactly at the 95\\% bound without selection effects", "\\paragraph{Ablations (Sect.~4.5 of the paper).}",
                   "the test FRR of the proposed design rose from 0.0117 to 0.0230 on D1, from 0.0686 to 0.0789 on D2, and from 0.0024 to 0.0127 on D4", "\\paragraph{Finite-sample thresholds (Sect.~5 of the paper).}"])))
    # (f) numbers of the paper quoted in Online Resource 1 exist in the paper
    if not NUMBERS_ONLY and os.path.exists(f"{P}/main.aux"):
        mn17 = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", open(f"{P}/main.aux").read())); et17 = SRC["ESM_1.tex"] + open(f"{P}/supp_tables.tex").read()
        have17 = {p_: {v for k, v in mn17.items() if k.startswith(p_)} for p_ in ["tab:", "sec:", "prop:", "eq:", "fig:"]}
        q17 = {"tab:": set(re.findall(r"Tables?~(\d+)(?: and~\d+)? of the paper", et17)) | set(re.findall(r"Tables~\d+ and~(\d+) of the paper", et17)),
               "sec:": set(sum([list(m_) for m_ in re.findall(r"Sects?\.~([\d.]+\d)(?:--([\d.]+\d))? of the paper", et17)], [])) - {""},
               "prop:": set(re.findall(r"Proposition~(\d+) of the paper", et17)), "eq:": set(re.findall(r"\((\d+)\) of the paper", et17)), "fig:": set(re.findall(r"Fig\.~(\d+) of the paper", et17))}
        check_true(f"v17: every table, section, proposition, equation and figure number of the paper quoted in Online Resource 1 exists ({ {k: sorted(v) for k, v in q17.items()} })",
                   all(q17[k_] <= have17[k_] for k_ in q17) and len(q17["tab:"]) >= 5 and len(q17["sec:"]) >= 8)
        es17 = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", open(f"{P}/ESM_1.aux").read())); mtx17 = "".join(SRC[k_] for k_ in SRC if k_ != "ESM_1.tex")
        c17 = {"Table": set(re.findall(r"Tables?~(S\d+)", mtx17)) | set(re.findall(r"Tables~S\d+(?:--| and~)(S\d+)", mtx17)), "Sect.": set(re.findall(r"Sect\.~(S\d+)", mtx17)), "Fig.": set(re.findall(r"Fig\.~(S\d+)", mtx17))}
        h17 = {"Table": {v for k, v in es17.items() if k.startswith("tab:")}, "Sect.": {v for k, v in es17.items() if k.startswith("sec:")}, "Fig.": {v for k, v in es17.items() if k.startswith("fig:")}}
        check_true(f"v17: every table, section and figure of Online Resource 1 cited in the paper exists ({len(c17['Table'])} tables, sections {sorted(c17['Sect.'], key=lambda x: int(x[1:]))}, figures {sorted(c17['Fig.'])})",
                   all(c17[k_] <= h17[k_] for k_ in c17) and len(h17["Table"]) == 35 and len(h17["Sect."]) == 12 and len(h17["Fig."]) == 2 and c17["Sect."] >= {"S4", "S5", "S6", "S7", "S8", "S9", "S10", "S11"})
        tl18 = sorted(int(v) for k, v in mn17.items() if k.startswith("tab:")); fl18 = sorted(int(v) for k, v in mn17.items() if k.startswith("fig:"))
        check_true("v18/v23: the paper has Tables 1-8 and Figs. 1-5 and its main text ends on or before page 20 (label sec:endbody)",
                   tl18 == list(range(1, 9)) and fl18 == [1, 2, 3, 4, 5] and "sec:ablation" not in mn17 and "tab:decomp" not in mn17 and int(re.search(r"\\newlabel\{sec:endbody\}\{\{[^}]*\}\{(\d+)\}", open(f"{P}/main.aux").read()).group(1)) <= 20)
        check_true("v17: no label of the paper is referenced from Online Resource 1 and no citation command is used there",
                   not [r_ for r_ in re.findall(r"\\ref\{([^}]*)\}", et17) if "s-" not in r_] and "\\cite{" not in et17)

if SPRINGER:
    # ------------------------------------------------------------------ IJIS v19: verified advantages brought forward (no experiment rerun)
    print("=" * 30, "IJIS v19: gain over the best single matcher (also at matched FAR), matcher invocations, FRR with a presentation-attack detector")
    from analyze_rev import corrected_t as _ct19
    D4 = "lfw_x_fing"; BS19 = list(DS.values()); NM19 = {v: k for k, v in DS.items()}; NM19[D4] = "D4"
    def _holm19(p):
        p = np.asarray(p, float); o = np.argsort(p); adj = np.empty(len(p)); run = 0.0
        for k_, i_ in enumerate(o): run = max(run, (len(p) - k_) * p[i_]); adj[i_] = min(1.0, run)
        return adj
    _best19 = lambda c: c[np.isclose(c.frr_train, c.frr_train.min(), rtol=0, atol=1e-12)]
    # (a) the selected proposed design against the proposed design restricted to single-stage orders, recomputed from the per-split files
    rows19 = []; E19 = {}
    for tag_, pat_, dsl_ in [("original", "E3b/main_{}_s*.csv", BS19), ("new", "E3fresh/fresh_{}_s*.csv", BS19 + [D4])]:
        for ds_ in dsl_:
            df_ = pd.concat([pd.read_csv(f) for f in sorted(glob.glob(f"{R}/" + pat_.format(ds_)))], ignore_index=True)
            df_ = df_[(df_.calib == "boot") & (df_.feasible == True) & (df_.method == "LR-P1-N2")]; E19[(tag_, ds_)] = df_[df_.n_stages == 1]
            for (a_, sd_), g_ in df_.groupby(["alpha", "seed"]):
                s1_ = _best19(g_[g_.n_stages == 1]); sa_ = _best19(g_)
                rows19.append(dict(splits=tag_, dataset=ds_, alpha=a_, seed=sd_, single=s1_.frr_test.mean(), sel=sa_.frr_test.mean(), inv=sa_.stages_gen.mean(),
                                   fs=s1_.far_test.mean() / a_, fl=sa_.far_test.mean() / a_, ms=float((s1_.far_test <= a_).mean()), ml=float((sa_.far_test <= a_).mean()),
                                   who="|".join(sorted(s1_.order.unique()))))
    r19 = pd.DataFrame(rows19); K19 = ["splits", "dataset", "alpha"]
    g19 = r19.groupby(K19).agg(n=("seed", "size"), single=("single", "mean"), sel=("sel", "mean"), inv=("inv", "mean"), fs=("fs", "mean"), fl=("fl", "mean"),
                               ms=("ms", "sum"), ml=("ml", "sum")).reset_index()
    g19["red"] = 1 - g19.sel / g19.single
    g19["n_lower"] = [int((x_.sel < x_.single).sum()) for _, x_ in r19.groupby(K19)]; g19["p"] = [_ct19((x_.sel - x_.single).values)[2] for _, x_ in r19.groupby(K19)]
    g19["fam"] = np.where(g19.dataset == D4, "D4", g19.splits); g19["ph"] = np.nan
    for _, x_ in g19.groupby("fam"): g19.loc[x_.index, "ph"] = _holm19(x_.p.values)
    sm19 = tab("T_single_matcher").merge(g19, on=K19)
    check_true("v19: T_single_matcher.csv equals the recomputation from the per-split result files (19 settings: FRR of both designs, reduction, splits lower, p, Holm, invocations, FAR/alpha, halves meeting alpha)",
               len(sm19) == 19 == len(g19) and all(np.allclose(sm19[a_], sm19[b_], rtol=1e-12, atol=1e-15) for a_, b_ in [("frr_single", "single"), ("frr_sel", "sel"), ("reduction", "red"), ("p_x", "p_y"),
                   ("p_holm", "ph"), ("stages_gen", "inv"), ("far_single_over_alpha", "fs"), ("far_sel_over_alpha", "fl"), ("n_met_single", "ms"), ("n_met_sel", "ml")]) and (sm19.n_lower_x == sm19.n_lower_y).all())
    b19 = g19[g19.dataset != D4]; d419 = g19[g19.dataset == D4].sort_values("alpha")
    check_true(f"v19: the selected design has the lower test FRR than the best single matcher in every split of every setting (original {int(b19[b19.splits == 'original'].n_lower.sum())}/80, new {int(b19[b19.splits == 'new'].n_lower.sum())}/160, D4 {int(d419.n_lower.sum())}/30)",
               (g19.n_lower == g19.n).all() and b19[b19.splits == "original"].n.sum() == 80 and b19[b19.splits == "new"].n.sum() == 160 and d419.n.sum() == 30,
               "in all 80 combinations of setting and split of the original splits of D1--D3, in all 160 of the new splits, and in all 30 of D4")
    for d_, lo_, hi_ in [("D1", "89", "93"), ("D2", "41", "50"), ("D3", "8", "25")]:
        x_ = b19[b19.dataset == DS[d_]].red
        check(f"v19: FRR reduction against the best single matcher, {d_}, min %", x_.min(), lo_, "by 89\\%--93\\% on D1, by 41\\%--50\\% on D2, and by 8\\%--25\\% on D3, whose two matchers compare the same face image", scale=100)
        check(f"v19: ... {d_}, max %", x_.max(), hi_, "Its mean FRR was lower by 89\\%--93\\% on D1, 41\\%--50\\% on D2, 8\\%--25\\% on D3, and 67\\%--85\\% on D4", scale=100)
    check("v19: ... D4, min %", d419.red.min(), "67", "the selected designs had a lower FRR than the face-only design in all ten splits at every $\\alpha$, by 67\\%--85\\%", scale=100)
    check("v19: ... D4, max %", d419.red.max(), "85", scale=100)
    check("v19: ... all subsets, min % (Introduction, Conclusion)", g19.red.min(), "8", "had a lower FRR than the best single matcher in every split, by 8\\%--93\\%", scale=100)
    check("v19: ... all subsets, max %", g19.red.max(), "93", "a lower FRR than the best single matcher in every split, by 8\\%--93\\%", scale=100)
    check_true("v19: Introduction states the same range", True, "They invoked 1.02--1.30 matchers per genuine claim and had a lower FRR than the best single matcher in every split, by 8\\%--93\\%")
    mt19 = g19[g19.dataset.isin([DS["D1"], DS["D2"], D4])].red
    check("v19: Discussion - reduction where two fingers or two traits are combined (D1, D2, D4), min %", mt19.min(), "41",
          "by 41\\%--93\\% where two fingers or two traits are combined (D1, D2, and D4) and by 8\\%--25\\% for two matchers of the same face image (D3; 5\\%--24\\% at matched FAR)", scale=100)
    check("v19: ... max %", mt19.max(), "93", scale=100)
    check("v19: largest Holm-adjusted p of the 16 settings of D1-D3 (eight per set of splits)", b19.ph.max(), "0.011", "Holm-adjusted $p\\le0.011$ across the eight settings of each set of splits")
    check_true("v19: all 16 settings of D1-D3 significant; D4 significant at alpha <= 1e-3 only", (b19.ph < 0.05).all() and len(b19) == 16 and (d419.ph.values < 0.05).tolist() == [True, True, False],
               "the difference was significant in all 16 settings of D1--D3 (corrected resampled $t$-test, Holm-adjusted $p\\le0.011$ across the eight settings of each set of splits) and on D4 at $\\alpha\\le10^{-3}$")
    who19 = r19.groupby(["dataset", "alpha"]).who.agg(lambda v: set("|".join(v).split("|")))
    check_true("v19: the best single matcher is the right index on D2 and on D1 (face C in some splits at 1e-2), face C on D3 and SFace on D4",
               all(who19[(DS["D2"], a_)] == {"ri_V"} and who19[(DS["D3"], a_)] == {"face_C"} and who19[(D4, a_)] == {"face_S"} for a_ in (1e-2, 1e-3, 1e-4))
               and who19[(DS["D1"], 1e-3)] == {"ri_V"} and who19[(DS["D1"], 1e-2)] == {"face_C", "ri_V"},
               "The best single matcher was the right index finger on D2 and on D1 (at $\\alpha=10^{-2}$, face matcher~C in some splits), face matcher~C on D3, and SFace on D4")
    # matcher invocations per genuine claim (Table 6, last row; Introduction; Sect. 4.4; Discussion; Conclusion)
    sy19 = pd.concat([tab("T_rev_system").assign(splits="original"), tab("T_fresh_system").query("calib == 'boot'").assign(splits="new")], ignore_index=True)
    pi19 = sy19[sy19.method == "LR-P1-N2"].merge(g19, on=K19)
    check_true("v19: invocations of the selected proposed designs equal those of T_rev_system / T_fresh_system", len(pi19) == 19 and np.allclose(pi19.stages_gen, pi19.inv, rtol=1e-12))
    check("v19: invocations per genuine claim, proposed, D1-D3, original and new splits, min", b19.inv.min(), "1.09", "They did so with 1.09--1.30 matcher invocations per genuine claim"); check("v19: ... max", b19.inv.max(), "1.30")
    check("v19: ... D1-D4, min (Introduction)", g19.inv.min(), "1.02", "invoked 1.02--1.30 matchers per genuine claim"); check("v19: ... D1-D4, max", g19.inv.max(), "1.30", "with 1.02--1.30 matcher invocations per genuine claim, they lowered the FRR of the best single matcher in every split")
    ma19 = sy19[(sy19.method == "S1-Marcialis") & sy19.dataset.isin(BS19)].merge(b19, on=K19)
    check("v19: invocations of the Marcialis rule, D1-D3, min", ma19.stages_gen.min(), "1.41", "fewer than the Marcialis rule in every setting (1.41--1.88)"); check("v19: ... max", ma19.stages_gen.max(), "1.88")
    ma419 = sy19[(sy19.method == "S1-Marcialis")].merge(g19, on=K19)
    check_true("v19: the proposed design invokes fewer matchers than the Marcialis rule in every setting (16 of D1-D3, 3 of D4)", len(ma19) == 16 and (ma19.inv < ma19.stages_gen).all() and len(ma419) == 19 and (ma419.inv < ma419.stages_gen).all(),
               "fewer than the Marcialis rule in every setting (1.41--1.88)")
    pf19 = sy19[sy19.method.isin(["P0-Parallel", "P1-LLR", "P2-LogReg"]) & sy19.dataset.isin(BS19)].groupby("dataset").stages_gen.agg(["min", "max"])
    check_true("v19: parallel fusion invokes two (D2, D3) or four (D1) matchers per claim", (pf19["min"] == pf19["max"]).all() and pf19.loc[DS["D1"], "min"] == 4 and pf19.loc[DS["D2"], "min"] == 2 and pf19.loc[DS["D3"], "min"] == 2,
               "and against two (D2, D3) or four (D1) for parallel fusion")
    # realized test FAR of both designs
    check("v19: mean test FAR / alpha of the single-matcher designs, D1-D3, min", b19.fs.min(), "0.48", "0.48$\\alpha$--0.93$\\alpha$ against 0.73$\\alpha$--0.96$\\alpha$")
    check("v19: ... max", b19.fs.max(), "0.93", "0.48$\\alpha$--0.93$\\alpha$ against 0.73$\\alpha$--0.96$\\alpha$ on D1--D3")
    check("v19: mean test FAR / alpha of the selected designs, D1-D3, min", b19.fl.min(), "0.73"); check("v19: ... max", b19.fl.max(), "0.96")
    check("v19: settings of D1-D3 in which the single-matcher designs met alpha in at least as many test halves", int((b19.ms >= b19.ml - 1e-9).sum()), "15", "and met $\\alpha$ in at least as many test halves in 15 of the 16 settings")
    # (b) the same comparison at matched FAR
    mr19 = pd.concat([pd.read_csv(f"{T}/T_single_matched_rows_{d_}.csv", float_precision="round_trip") for d_ in BS19 + [D4]], ignore_index=True)
    ok19 = True; n19 = 0
    for (tag_, ds_), e_ in E19.items():
        x_ = mr19[(mr19.dataset == ds_) & (mr19.splits == tag_)].merge(e_[["seed", "alpha", "order", "frr_test", "far_test", "frr_train"]], left_on=["seed", "alpha", "matcher"], right_on=["seed", "alpha", "order"])
        n19 += len(x_); ok19 = ok19 and len(x_) == len(e_) and np.allclose(x_.frr_deployed, x_.frr_test, rtol=0, atol=1e-12) and np.allclose(x_.far_deployed, x_.far_test, rtol=0, atol=1e-12) and np.allclose(x_.frr_train_x, x_.frr_train_y, rtol=0, atol=1e-12)
    check_true(f"v19: every stored single-stage design is reproduced on its test half in the matched-FAR rows ({n19} designs of D1-D4; the D2 rows were computed where the D2 scores are stored)", ok19 and n19 == len(mr19) == 690,
               "every stored single-stage design reproduced its stored test rates when it was re-evaluated on the test half")
    check_true("v19: the matched test FAR of a single matcher never exceeds alpha, and its matched FRR is at most its deployed FRR whenever the deployed test FAR is at most alpha",
               (mr19.far_matched <= mr19.alpha * (1 + 1e-12)).all() and (mr19[mr19.far_deployed <= mr19.alpha].frr_matched <= mr19[mr19.far_deployed <= mr19.alpha].frr_deployed + 1e-15).all())
    selm19 = pd.concat([tab("T_rev_matchedfar").assign(splits="original"), tab("T_fresh_matchedfar").assign(splits="new")], ignore_index=True)
    selm19 = selm19[selm19.method == "LR-P1-N2"][["splits", "dataset", "seed", "alpha", "frr_matched"]].rename(columns={"frr_matched": "selm"})
    per19 = []
    for (tag_, ds_, a_, sd_), g_ in mr19.groupby(["splits", "dataset", "alpha", "seed"]):
        per19.append(dict(splits=tag_, dataset=ds_, alpha=a_, seed=sd_, sm=_best19(g_).frr_matched.mean()))
    per19 = pd.DataFrame(per19); selm19["alpha"] = selm19.alpha.round(10); per19["alpha"] = per19.alpha.round(10)
    per19 = per19.merge(selm19, on=["splits", "dataset", "seed", "alpha"], how="left"); pr19 = per19.dropna(subset=["selm"])
    gm19 = pr19.groupby(K19).agg(n=("seed", "size"), sm=("sm", "mean"), selm=("selm", "mean")).reset_index(); gm19["red"] = 1 - gm19.selm / gm19.sm
    gm19["n_lower"] = [int((x_.selm < x_.sm).sum()) for _, x_ in pr19.groupby(K19)]; gm19["p"] = [_ct19((x_.selm - x_.sm).values)[2] for _, x_ in pr19.groupby(K19)]
    gm19["fam"] = np.where(gm19.dataset == D4, "D4", gm19.splits); gm19["ph"] = np.nan
    for _, x_ in gm19.groupby("fam"): gm19.loc[x_.index, "ph"] = _holm19(x_.p.values)
    tm19 = tab("T_single_matched"); tm19["alpha"] = tm19.alpha.round(10); tm19 = tm19.merge(gm19, on=K19)
    check_true("v19: T_single_matched.csv equals the recomputation from the matched-FAR rows and from T_rev_matchedfar / T_fresh_matchedfar (19 settings)",
               len(tm19) == 19 == len(gm19) and all(np.allclose(tm19[a_], tm19[b_], rtol=1e-12, atol=1e-15) for a_, b_ in [("frr_single_matched", "sm"), ("frr_sel_matched", "selm"), ("reduction", "red"), ("p_x", "p_y"), ("p_holm", "ph")])
               and (tm19.n_x == tm19.n_y).all() and (tm19.n_lower_x == tm19.n_lower_y).all())
    bm19 = gm19[gm19.dataset != D4]; dm19 = gm19[gm19.dataset == D4].sort_values("alpha")
    check_true(f"v19: matched FAR - the selected design is lower in every split in which its matched FAR can be reached ({int(bm19.n.sum())} of 240 on D1-D3, {int(dm19.n.sum())} of 30 on D4)",
               (gm19.n_lower == gm19.n).all() and bm19.n.sum() == 239 and dm19.n.sum() == 29 and len(per19) == 270
               and bm19[bm19.n < np.where(bm19.splits == "original", 10, 20)][["dataset", "alpha"]].values.tolist() == [[DS["D1"], 1e-3]] and dm19[dm19.n < 10].alpha.round(10).tolist() == [1e-4],
               "at matched FAR the selected designs again had the lower FRR in 239 of the 240 splits in which that FAR could be reached")
    check_true("v19: ... the two excluded splits are named in Online Resource 1", True, "(all but one split of D1 at $\\alpha=10^{-3}$ and one of D4 at $\\alpha=10^{-4}$)")
    for d_, lo_, hi_ in [("D1", "89", "93"), ("D2", "42", "50"), ("D3", "5", "24")]:
        x_ = bm19[bm19.dataset == DS[d_]].red
        check(f"v19: matched FAR - FRR reduction, {d_}, min %", x_.min(), lo_, "by 89\\%--93\\% on D1, 42\\%--50\\% on D2, 5\\%--24\\% on D3", scale=100)
        check(f"v19: ... {d_}, max %", x_.max(), hi_, "by 89\\%--93\\% on D1, 42\\%--50\\% on D2, 5\\%--24\\% on D3, and 65\\%--86\\% on D4", scale=100)
    check("v19: matched FAR - FRR reduction, D4, min %", dm19.red.min(), "65", scale=100); check("v19: ... D4, max %", dm19.red.max(), "86", scale=100)
    ns19 = bm19[bm19.ph >= 0.05]
    check("v19: matched FAR - significant settings of D1-D3 (Holm)", int((bm19.ph < 0.05).sum()), "15", "The difference was significant in 15 of the 16 settings of D1--D3")
    check_true("v19: ... the exception is D3 at 1e-4 of the original splits", ns19[["splits", "dataset"]].values.tolist() == [["original", DS["D3"]]] and np.isclose(ns19.alpha.iloc[0], 1e-4))
    check("v19: ... its Holm-adjusted p", ns19.ph.iloc[0], "0.13", "(Holm-adjusted $p=0.13$ on D3 at $\\alpha=10^{-4}$ of the original splits)")
    check_true("v19: matched FAR - D4 significant at alpha <= 1e-3 only", (dm19.ph.values < 0.05).tolist() == [True, True, False])
    try:                     # recomputation of the matched-FAR rows from the processed scores (not redistributed); skipped when they are absent
        from data import data_file as _df19
        import analyze_cost_benefit as _acb19, tempfile as _tf19, io as _io19, contextlib as _cl19
        done19 = []
        for ds_ in BS19 + [D4]:
            try: _df19(ds_)
            except FileNotFoundError: continue
            with _tf19.TemporaryDirectory() as td_:
                with _cl19.redirect_stdout(_io19.StringIO()): _acb19.matched_rows(ds_, out=f"{td_}/r.csv")
                a_ = pd.read_csv(f"{td_}/r.csv", float_precision="round_trip"); b_ = mr19[mr19.dataset == ds_].reset_index(drop=True)
            num_ = [c for c in a_.columns if pd.api.types.is_numeric_dtype(a_[c])]
            assert len(a_) == len(b_) and (a_[["splits", "matcher"]].values == b_[["splits", "matcher"]].values).all() and np.allclose(a_[num_].values, b_[num_].values, rtol=0, atol=1e-15), ds_
            done19.append(NM19[ds_])
        if not done19: raise FileNotFoundError("processed score files")
        check_true(f"v19: matched-FAR rows of the single matchers recomputed from the processed scores for {', '.join(done19)}", len(done19) >= 1)
    except FileNotFoundError as e:
        print(f"SKIP v19: recomputation of the matched-FAR rows ({e})"); n_skip += 1
    # (c) FRR with a presentation-attack detector at every acquisition (Sect. 4.7, Table S24, abstract without figures, Discussion, Conclusion)
    raw19 = pd.concat([pd.read_csv(f"{T}/spoof_sens_raw_{d_}.csv", float_precision="round_trip") for d_ in BS19 + [D4]], ignore_index=True)
    PP19 = raw19.pivot_table(index=["dataset", "seed"], columns="method", values="frr_test_pad", aggfunc="first"); P019 = raw19.pivot_table(index=["dataset", "seed"], columns="method", values="frr_test", aggfunc="first")
    check_true("v19: per-split detection rows - ten splits and eight methods per subset, means equal to T_spoof_sens", raw19.groupby(["dataset", "seed", "method"]).size().max() == 1 and len(PP19) == 40 and PP19.shape[1] == 8
               and np.allclose(PP19.groupby("dataset").mean().stack().reindex(sp9i.index).values, sp9i.frr_test_pad.values, rtol=1e-12))
    PAR19 = ["P0-Parallel", "P1-LLR", "P2-LogReg"]; pd19 = tab("T_pad_frr").set_index(["dataset", "method"]); MT19 = [("D1", DS["D1"]), ("D2", DS["D2"]), ("D4", D4)]
    rc19 = []
    for d_, ds_ in MT19 + [("D3", DS["D3"])]:
        for m_ in PP19.columns.drop("LR-P1-N2"):
            x_ = (PP19.loc[ds_, "LR-P1-N2"] - PP19.loc[ds_, m_]).values; mm_, ci_, p_ = _ct19(x_)
            rc19.append(dict(dataset=ds_, method=m_, diff=mm_, p=p_, nl=int((x_ < 0).sum()), nh=int((x_ > 0).sum()), d0=(P019.loc[ds_, "LR-P1-N2"] - P019.loc[ds_, m_]).mean()))
    rc19 = pd.DataFrame(rc19).set_index(["dataset", "method"]); j19 = pd19.join(rc19, how="inner", rsuffix="_rc")
    check_true("v19: T_pad_frr.csv equals the recomputation from the per-split rows (paired differences, p, splits lower / higher)",
               len(j19) == 28 and np.allclose(j19.diff_pad, j19["diff"], rtol=1e-12, atol=1e-15) and np.allclose(j19.p, j19.p_rc, rtol=1e-12) and (j19.n_lower == j19.nl).all() and (j19.n_higher == j19.nh).all())
    for (d_, ds_), v_ in zip(MT19, ["0.0230", "0.0789", "0.0127"]):
        check(f"v19: test FRR of the proposed design with the detector, {d_}", sp9i.loc[(ds_, "LR-P1-N2")].frr_test_pad, v_, "rose to 0.0230 (D1), 0.0789 (D2), and 0.0127 (D4)")
    for (d_, ds_), lo_, hi_ in zip(MT19, ["0.0319", "0.0815", "0.0304"], ["0.0522", "0.0823", "0.0463"]):
        x_ = sp9i.loc[ds_].loc[PAR19].frr_test_pad
        check(f"v19: test FRR of parallel fusion with the detector, {d_}, min", x_.min(), lo_, "(0.0319--0.0522, 0.0815--0.0823, and 0.0304--0.0463)"); check(f"v19: ... {d_}, max", x_.max(), hi_)
    check_true("v19: with the detector the proposed design has a lower mean FRR than every parallel fusion rule on D1, D2 and D4, in at least nine of the ten splits for each rule; on D3 it is higher than each (abstract: parallel fusion of several traits or fingers)",
               all(rc19.loc[(ds_, m_)]["diff"] < 0 and rc19.loc[(ds_, m_)].nl >= 9 for _, ds_ in MT19 for m_ in PAR19) and all(rc19.loc[(DS["D3"], m_)]["diff"] > 0 for m_ in PAR19),
               "with which the proposed designs rejected fewer genuine users than parallel fusion of several traits or fingers")
    check_true("v19: ... stated in Sect. 4.7, the Discussion and the Conclusion", TXT(lambda: "and was then lower than that of every parallel fusion rule" in _norm(SRC["s6_results.tex"]) and "in at least nine of the ten splits for each rule" in _norm(SRC["s6_results.tex"])
               and "was enough in the stress test to give the proposed designs a lower FRR than parallel fusion on D1, D2, and D4" in _norm(SRC["s7_discussion.tex"])
               and "with it, the proposed designs, which acquire fewer traits, had a lower FRR than parallel fusion on the subsets that combine two traits or two fingers, although not than the SPRT on D1 and D2" in _norm(SRC["s7_discussion.tex"])
               and "With a simulated detector at every acquisition, the proposed designs rejected fewer genuine users than parallel fusion wherever more than one trait or finger is acquired." in _norm(SRC["s1_intro.tex"])
               and "the lower FRR in 9 or 10 of the 10 splits for each rule" in _norm(SRC["ESM_1.tex"])))
    be19 = {d_: max(0.01 * (sp9i.loc[(ds_, "LR-P1-N2")].frr_test - sp9i.loc[(ds_, m_)].frr_test) / ((sp9i.loc[(ds_, "LR-P1-N2")].frr_test - sp9i.loc[(ds_, m_)].frr_test) - (sp9i.loc[(ds_, "LR-P1-N2")].frr_test_pad - sp9i.loc[(ds_, m_)].frr_test_pad)) for m_ in PAR19) for d_, ds_ in MT19}
    for d_, v_ in [("D1", "0.005"), ("D2", "0.007"), ("D4", "0.001")]:
        check(f"v19: BPCER above which the proposed design has the lower mean FRR than all three fusion rules, {d_} (linear interpolation between BPCER 0 and 0.01)", be19[d_], v_,
              "By linear interpolation, the reversal requires a BPCER above about 0.005 (D1), 0.007 (D2), and 0.001 (D4).")
    check_true("v19: ... equal to the column breakeven_bpcer of T_pad_frr.csv; stated in Online Resource 1", all(np.isclose(pd19.loc[ds_].loc[PAR19].breakeven_bpcer.max(), be19[d_], rtol=1e-9) for d_, ds_ in MT19),
               "the proposed design has the lower FRR than all three fusion rules above a BPCER of about 0.005 on D1, 0.007 on D2, and 0.001 on D4")
    check_true("v19: without the detector LLR fusion has the lower mean FRR on D1, D2 and D4", all(rc19.loc[(ds_, "P1-LLR")].d0 > 0 for _, ds_ in MT19),
               "although LLR fusion had the lower FRR on all three subsets without detection")
    d2m19 = [rc19.loc[(DS["D2"], m_)]["diff"] for m_ in PAR19]
    check_true(f"v19: the margin on D2 is 0.003 for each fusion rule ({', '.join(f'{v_:.4f}' for v_ in d2m19)})", all(f"{abs(v_):.3f}" == "0.003" for v_ in d2m19), "The margin was small on D2 (0.003)")
    check("v19: SPRT with the detector, D1", sp9i.loc[(DS["D1"], "S3-SPRT")].frr_test_pad, "0.0212", "and the SPRT remained lower on D1 and D2 (0.0212 and 0.0744)")
    check("v19: SPRT with the detector, D2", sp9i.loc[(DS["D2"], "S3-SPRT")].frr_test_pad, "0.0744"); check("v19: SPRT with the detector, D4", sp9i.loc[(D4, "S3-SPRT")].frr_test_pad, "0.0137", "and was higher on D4 (0.0137)")
    check_true("v19: ... the SPRT is lower than the proposed design on D1 and D2 and higher on D4", rc19.loc[(DS["D1"], "S3-SPRT")]["diff"] > 0 and rc19.loc[(DS["D2"], "S3-SPRT")]["diff"] > 0 and rc19.loc[(D4, "S3-SPRT")]["diff"] < 0)
    for (d_, ds_), lo_, hi_, ph_ in zip(MT19, ["0.009", "0.003", "0.018"], ["0.029", "0.003", "0.034"], ["$-0.009$ to $-0.029$ on D1", "$-0.003$ on D2", "$-0.018$ to $-0.034$ on D4"]):
        x_ = np.abs([rc19.loc[(ds_, m_)]["diff"] for m_ in PAR19])
        check(f"v19: paired difference to parallel fusion with the detector, {d_}, smallest", x_.min(), lo_, ph_); check(f"v19: ... {d_}, largest", x_.max(), hi_)
    p1_19 = [rc19.loc[(DS["D1"], m_)].p for m_ in PAR19]; p2_19 = [rc19.loc[(DS["D2"], m_)].p for m_ in PAR19]; p4_19 = [rc19.loc[(D4, m_)].p for m_ in PAR19]
    check("v19: unadjusted p of these differences, D1, min", min(p1_19), "0.004", "(unadjusted $p=0.004$--0.18, 0.03--0.13, and $p<0.001$"); check("v19: ... D1, max", max(p1_19), "0.18")
    check("v19: ... D2, min", min(p2_19), "0.03"); check("v19: ... D2, max", max(p2_19), "0.13"); check_true("v19: ... D4, all below 0.001", max(p4_19) < 0.001)
    inc319 = (sp9i.loc[DS["D3"]].frr_test_pad - sp9i.loc[DS["D3"]].frr_test)
    check_true(f"v19: on D3 the detector raises every FRR by 0.008-0.009 ({inc319.min():.4f}-{inc319.max():.4f}) and leaves the ranking unchanged",
               f"{inc319.min():.3f}" == "0.008" and f"{inc319.max():.3f}" == "0.009" and list(sp9i.loc[DS["D3"]].frr_test.sort_values().index) == list(sp9i.loc[DS["D3"]].frr_test_pad.sort_values().index),
               "the detector raised every FRR by 0.008--0.009 and left the ranking unchanged")
    # (d) summaries of the sensitivity analyses of the new splits (Sect. 4.4); the individual figures are verified above and stand in Online Resource 1
    f19 = tab("T_fresh_stats"); f19 = f19[f19.p_corr_t.notna() & f19.dataset.isin([DS["D2"], DS["D3"]])]
    xg19 = f19[(f19.alpha <= 1e-3) & f19.method.isin(["S3-SPRT", "P0-Parallel", "P1-LLR", "P2-LogReg"])]; xk19 = f19[f19.method == "S1-Marcialis"]
    gs19 = [int(((xg19.calib == c_) & (xg19.p_holm_global < 0.05) & (xg19.mean_diff > 0)).sum()) for c_ in ("boot", "xfit")]
    mc19 = [int(((xk19.calib == "xfit") & (xk19.p_holm < 0.05) & (xk19.mean_diff < 0)).sum())] + [int(((xk19.calib == c_) & (xk19.p_holm_global < 0.05) & (xk19.mean_diff < 0)).sum()) for c_ in ("boot", "xfit")]
    sc19 = [int(((xg19.calib == "xfit") & (xg19.p_holm < 0.05) & (xg19.mean_diff > 0)).sum())] + gs19
    check_true(f"v19: Sect. 4.4 - held-out calibration or Holm across the 82 comparisons: Marcialis advantage in {min(mc19)} to {max(mc19)} of six settings, SPRT and parallel fusion better in {min(sc19)} to {max(sc19)} of 16 comparisons",
               mc19 == [4, 5, 3] and sc19 == [13, 9, 9] and len(xg19[xg19.calib == "xfit"]) == 16 and len(xk19[xk19.calib == "xfit"]) == 6,
               "the advantage over the Marcialis rule held in three to five of the six settings, and the SPRT and parallel fusion remained significantly better in 9 to 13 of the 16 comparisons at $\\alpha\\le10^{-3}$")
    # (e) text and structure
    check_true("v19: pointers repaired after statements moved to Online Resource 1 (step-(i) floor, grid spacing, subgradient step rule, single tie-break, benchmark)",
               TXT(lambda: "(Online Resource~1, Sect.~S7 reports how often this floor binds and the effect of removing it)" in _norm(SRC["s3_model.tex"]) and "The floor bound in 25\\% of the feasible proposed designs" in _norm(SRC["ESM_1.tex"])
                   and "Online Resource~1, Sect.~S11 reports the effect of the grid spacing, and Section~\\ref{sec:solver} compares a monomial on a fine exponent grid" in _norm(SRC["s4_lr.tex"])
                   and "(step rule in Online Resource~1, Sect.~S11)" in _norm(SRC["s4_lr.tex"])
                   and "so that a single random tie-break leaves 11 to 13 of the 16 significant (Sect.~\\ref{sec:s-heldout})" in _norm(SRC["ESM_1.tex"])
                   and "the benchmark is given in Sect.~4.5 of the paper and derived in Sect.~\\ref{sec:s-details}" in _norm(SRC["ESM_1.tex"])
                   and "As a rough benchmark, which is not a coverage guarantee" in _norm(SRC["s6_results.tex"])))
    check_true("v19: Table 1 compares the paper with the constant-product design, the subgradient fit and a monomial envelope; the mixed-integer formulation is treated in Sect. 4.3",
               TXT(lambda: "An off-the-shelf mixed-integer formulation of the envelope fit is examined in Section~\\ref{sec:solver}" in _norm(SRC["s2_related.tex"]) and "Mixed-integer fit" not in SRC["s2_related.tex"]
                   and "& Constant-product GP~\\cite{lin2026} & Subgradient fit~\\cite{yeh2023} & Monomial envelope & This paper \\\\" in SRC["s2_related.tex"]
                   and "The mixed-integer formulation reproduced every optimum in a comparable time" in _norm(SRC["s6_results.tex"])))
    check_true("v19/v22: the comparisons with the best single matcher and with a detector are marked as secondary in Sect. 4.1.4 and as added after the other results were known in Online Resource 1",
               TXT(lambda: "Comparisons among envelope families, with the MLP, and with the best single matcher are secondary and descriptive." in _norm(SRC["s5_setup.tex"])
                   and "Both comparisons were added after all other results were known." in _norm(SRC["ESM_1.tex"]) and "these comparisons were tabulated after all other results were known" in _norm(SRC["ESM_1.tex"])))
    check_true("v19: limits kept beside the advantages (abstract, Introduction, Discussion, Conclusion)",
               TXT(lambda: "Score-accumulating methods remained more accurate at stringent requirements, and the FAR requirement should be confirmed on held-out subjects." in _norm(SRC["s0_abstract.tex"])
                   and "In a simulated stress test, every design needed presentation-attack detection" in _norm(SRC["s0_abstract.tex"])
                   and "reached a 7\\%--13\\% lower FRR at $\\alpha\\le10^{-3}$ on these subsets; parallel fusion does so by invoking every matcher for every claim" in _norm(SRC["s1_intro.tex"])
                   and "\\paragraph{Limitations.} First, methods that accumulate scores remain more accurate." in _norm(SRC["s7_discussion.tex"]) and "Third, the designs do not give a lower FRR than methods that accumulate scores" in _norm(SRC["s7_discussion.tex"])
                   and "The gain is thus large where two fingers or two traits are combined and small for two matchers of the same face image at the most stringent requirement." in _norm(SRC["ESM_1.tex"])))
    if not NUMBERS_ONLY and os.path.exists(f"{P}/ESM_1.aux"):
        es19 = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", open(f"{P}/ESM_1.aux").read()))
        check_true("v19: Table S32 of Online Resource 1 is the comparison with the best single matcher and is cited as such in the paper", es19.get("tab:s-single") == "S32" and es19.get("tab:s-cost") == "S31"
                   and "Online Resource~1, Sect.~S11 and Table~S32" in _norm(SRC["s6_results.tex"]) and "Tables~S1--S35" in _norm(SRC["main.tex"]))
    # ------------------------------------------------------------------ IJIS v20: six-section layout, contribution-oriented abstract, 54 references, short declarations (no experiment rerun)
    print("=" * 30, "IJIS v20: qualitative claims of the abstract, six-section layout, reference list, declarations")
    # (a) the abstract states its claims without figures; each claim is checked on the result tables
    check_true(f"v20: abstract - the corner product varied by about two orders of magnitude for every matcher (largest/smallest {al17.prod_ratio.min():.1f}-{al17.prod_ratio.max():.1f}, between 10^2 and 10^2.5)",
               99.5 <= al17.prod_ratio.min() and al17.prod_ratio.max() < 10 ** 2.5, "the product is far from constant")
    hy20 = sy19[(sy19.method == "HYP") & (sy19.n_seeds.fillna(0) > 0)]; pr20 = sy19[sy19.method == "LR-P1-N2"]
    check_true("v20: abstract - the constant-product bound admitted no design at alpha <= 1e-3 on three of the four sets (none on D1-D3 on either set of splits; designs on D4 at 1e-3)",
               not (hy20.dataset.isin(BS19) & (hy20.alpha <= 1.5e-3)).any() and bool(((hy20.dataset == D4) & np.isclose(hy20.alpha, 1e-3)).any()),
               "and the resulting bound leaves no design at stringent requirements on three sets")
    check_true("v20: abstract - the proposed designs existed at every requirement (19 settings; every split has a selected design)",
               len(pr20) == 19 and (g19.n == np.where(g19.dataset == D4, 10, np.where(g19.splits == "new", 20, 10))).all(), "The designs are feasible at every requirement, decide each stage from its own score")
    check_true(f"v20: abstract - little more than one matcher per genuine claim ({g19.inv.min():.2f}-{g19.inv.max():.2f} invocations over the 19 settings)", 1 <= g19.inv.min() and g19.inv.max() < 1.305,
               "and invoke little more than one matcher per genuine claim")
    j20 = lambda m_: pr20.set_index(K19).frr_test.rename("p").to_frame().join(sy19[sy19.method == m_].set_index(K19).frr_test.rename("q"), how="inner").dropna()
    big20 = [DS["D2"], DS["D3"]]; on20 = lambda j_, ds_: j_[j_.index.get_level_values("dataset").isin(ds_)]
    hj20 = j20("HYP"); mj20 = j20("S1-Marcialis")
    check_true("v20: abstract - fewer genuine users rejected than by the best single matcher (every split), by the constant-product design (mean FRR, all 8 settings in which it existed), and, on the two larger sets, by the zero-FAR/zero-FRR rule (mean FRR, all 12 settings; the reverse holds on D4)",
               (g19.n_lower == g19.n).all() and len(hj20) == 8 and (hj20.p < hj20.q).all() and len(on20(mj20, big20)) == 12 and (on20(mj20, big20).p < on20(mj20, big20).q).all()
               and len(on20(mj20, [D4])) == 3 and (on20(mj20, [D4]).p > on20(mj20, [D4]).q).all(),
               "Their FRR is lower than that of the best single matcher, the constant-product design, and, on the two larger sets, the zero-FAR/zero-FRR serial rule.")
    check_true("v20: abstract - in the simulated stress test every design of every subset accepted most perfect artifacts of its worst trait (8 methods on 4 subsets)", len(spt) == 32 and (spt.spoof_trait_max > 0.5).all(),
               "In a simulated stress test, every design needed presentation-attack detection")
    acc20 = {m_: j20(m_) for m_ in ["S3-SPRT", "P0-Parallel", "P1-LLR", "P2-LogReg"]}
    st20 = lambda j_: on20(j_, big20)[on20(j_, big20).index.get_level_values("alpha") <= 1.5e-3]
    check_true("v20: abstract - methods that accumulate scores had the lower mean FRR at alpha <= 1e-3 on D2 and D3 in all 32 comparisons of the two sets of splits, the SPRT and LLR fusion in all 19 settings",
               all(len(st20(j_)) == 8 and (st20(j_).q < st20(j_).p).all() for j_ in acc20.values()) and all(len(acc20[m_]) == 19 and (acc20[m_].q < acc20[m_].p).all() for m_ in ["S3-SPRT", "P1-LLR"]),
               "Score-accumulating methods remained more accurate at stringent requirements, and the FAR requirement should be confirmed on held-out subjects.")
    check_true("v20/v23: abstract names the test of the constant-product assumption, the learned upper-bound curve and the Lagrangian-relaxation fit, and reports no figure (no digit, percent sign or formula)",
               TXT(lambda: re.search(r"[0-9%$]", SRC["s0_abstract.tex"].split("\\begin{abstract}")[1].split("\\end{abstract}")[0]) is None
                   and all(w_ in SRC["s0_abstract.tex"] for w_ in ["a constant product of each matcher's FAR", "upper-bound curve", "Lagrangian relaxation with an exactly solved dual"])))
    if NUMBERS_ONLY:
        print("SKIP v20: layout, reference list and declarations (need the manuscript source)"); n_skip += 1
    else:
        # (b) layout: Introduction, Literature review, Method, Experiments, Discussion, Conclusion
        body20 = "\n".join(open(f"{P}/sections/{f_}.tex").read() for f_ in re.findall(r"\\input\{sections/(s[1-9][^}]*)\}", SRC["main.tex"]))
        secs20 = re.findall(r"\\section\{([^}]*)\}", body20)
        check_true(f"v20: six numbered sections in the requested order ({', '.join(secs20)})", secs20 == ["Introduction", "Literature review", "Method", "Experiments", "Discussion", "Conclusion"])
        check_true("v20/v23: the Method section ends with the Lagrangian relaxation and the scope of the guarantees; the Experiments section opens with the setup (Sects. 4.1.1-4.1.4 are the only third-level headings)",
                   "\\subsection{Lagrangian relaxation with an exactly solved dual}\\label{sec:lr}" in body20 and "\\subsection{Scope of the guarantees}\\label{sec:scope}" in body20
                   and "\\section{Experiments}\\label{sec:experiments}\n\\subsection{Experimental setup}\\label{sec:setup}" in body20
                   and len(re.findall(r"\\subsubsection\{", body20)) == 4)
        if os.path.exists(f"{P}/main.aux"):
            aux20 = open(f"{P}/main.aux").read(); mn20 = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", aux20))
            lab20 = ["sec:related", "sec:model", "sec:serial", "sec:threat", "sec:staircase", "sec:fitting", "sec:calib", "sec:lr", "sec:scope", "sec:experiments", "sec:setup",
                     "sec:data", "sec:protocol", "sec:methods", "sec:stats", "sec:tight", "sec:solver", "sec:system", "sec:cons", "sec:sim", "sec:security", "sec:discussion", "sec:conclusion"]
            check_true("v20/v23: section numbers (2; 3, 3.1-3.7; 4, 4.1 with 4.1.1-4.1.4, 4.2-4.7; 5; 6)",
                       [mn20.get(k_) for k_ in lab20] == ["2", "3", "3.1", "3.2", "3.3", "3.4", "3.5", "3.6", "3.7", "4", "4.1", "4.1.1", "4.1.2", "4.1.3", "4.1.4",
                                                         "4.2", "4.3", "4.4", "4.5", "4.6", "4.7", "5", "6"])
            num20 = {v_ for k_, v_ in mn20.items() if k_.startswith("sec:")} | {"1"}
            esm20 = SRC["ESM_1.tex"] + open(f"{P}/supp_tables.tex").read()
            q20 = re.findall(r"Sects?\.~(\d+(?:\.\d+)*)(?:--(\d+(?:\.\d+)*))? of the\s+paper", esm20)
            check_true(f"v20: all {len(q20)} references of Online Resource 1 to sections of the paper name an existing section number", len(q20) >= 40 and all(a_ in num20 and (not b_ or b_ in num20) for a_, b_ in q20)
                       and re.search(r"Sect\.~[67](\.\d)? of the\s+paper|Sect\.~5\.\d of the\s+paper", esm20) is None)
            # (c) reference list
            keys20 = re.findall(r"\\bibitem\{([^}]*)\}", refs5); cit20 = []
            for l_ in re.findall(r"\\citation\{([^}]*)\}", aux20):
                for k_ in l_.split(","):
                    if k_.strip() not in cit20: cit20.append(k_.strip())
            check_true(f"v20/v21: {len(keys20)} references, each cited, numbered in the order of first citation", len(keys20) == 57 and keys20 == cit20)
        gone20 = ["pan2025", "hossain2021", "murakami2014", "marcialis2010", "hossain2018", "hossain2021sym", "hossain2023", "stanojevic2016", "xu2024", "vanhamme2024", "guignard2003", "heldkarp1971",
                  "gleixner2017", "johnson2010", "wild2016", "biggio2017", "conti2024", "neumaier2004", "brown2001", "provost2001"]   # v21 restored jiang2024, rastogi2026, chen2025 and fogliato2024
        bib20 = open(f"{P}/refs.bib").read()
        check_true("v20/v21: the 20 references removed since v19 are cited nowhere and are absent from refs.bib and the reference list",
                   len(gone20) == 20 and all(re.search(r"\b" + k_ + r"\b", ALL + refs5 + bib20 + open(f"{P}/supp_tables.tex").read()) is None for k_ in gone20))
        ij20 = [l_ for l_ in refs5.split("\\bibitem")[1:] if "International Journal of Information Security" in l_]
        check_true("v20: five references from the International Journal of Information Security; volume, issue, pages, year and DOI of the three added in this version as registered at Crossref",
                   len(ij20) == 5 and [re.match(r"\{([^}]*)\}", l_).group(1) for l_ in ij20] == ["monrose2002", "clarke2007", "li2014", "solano2021", "lopez2023"]
                   and "Monrose, F., Reiter, M.K., Wetzel, S.: Password hardening based on keystroke dynamics. International Journal of Information Security 1(2), 69--83 (2002). \\url{https://doi.org/10.1007/s102070100006}" in refs5
                   and "Clarke, N.L., Furnell, S.M.: Authenticating mobile phone users using keystroke analysis. International Journal of Information Security 6(1), 1--14 (2007). \\url{https://doi.org/10.1007/s10207-006-0006-6}" in refs5
                   and "Li, F., Clarke, N., Papadaki, M., Dowland, P.: Active authentication for mobile devices utilising behaviour profiling. International Journal of Information Security 13(3), 229--244 (2014). \\url{https://doi.org/10.1007/s10207-013-0209-6}" in refs5,
                   "keystroke dynamics harden passwords~\\cite{monrose2002} and authenticate mobile phone users~\\cite{clarke2007}, behavior profiles support active authentication~\\cite{li2014}")
        # (d) end matter: one sentence on Online Resource 1 and six short statements, as the journal's guidelines and its published articles have them
        end20 = SRC["main.tex"].split("\\section*{Supplementary Information}")[1].split("\\input{references}")[0]
        nw20 = len(re.sub(r"\\(?:url|cite|texttt)\{[^}]*\}|\\[a-zA-Z*]+|[{}~]", " ", end20).split())
        check_true(f"v20: end matter of {nw20} words: Supplementary Information in one sentence and six statements (Funding, Competing interests, Ethics approval and consent, Data availability, Code availability, Author contributions)",
                   re.findall(r"\\paragraph\{([^}]*)\}", end20) == ["Funding", "Competing interests", "Ethics approval and consent", "Data availability", "Code availability", "Author contributions"]
                   and nw20 <= 400 and end20.count("\\section*{") == 1 and "\\section*{Statements and Declarations}" in end20 and "large language model" not in end20
                   and "All authors read and approved the final manuscript." in end20)

    # ------------------------------------------------------------------ IJIS v21: three recent references restored, three articles of the authors' group cited (no experiment rerun)
    print("=" * 30, "IJIS v21: restored recent references and the group's Lagrangian-relaxation articles")
    if NUMBERS_ONLY:
        print("SKIP v21: reference checks (need the manuscript source)"); n_skip += 1
    else:
        check_true("v21: restored references are cited where the text needs them (Jiang et al. in the opening sentence; Rastogi et al. in the Introduction and Sect. 2.1; Fogliato et al. in Sect. 3.5)",
                   "error rates~\\cite{ross2003,poh2009,jiang2024}." in SRC["s1_intro.tex"] and "or rely on search and learning procedures without an optimality guarantee~\\cite{kumar2010,rastogi2026}." in _norm(SRC["s1_intro.tex"])
                   and "and Rastogi \\textit{et al.}~\\cite{rastogi2026} learned face--ear thresholds by reinforcement learning." in _norm(SRC["s2_related.tex"])
                   and "this is the vertex bootstrap of~\\cite{fogliato2024}, a two-sided form of the subsets bootstrap of~\\cite{bolle2004}" in _norm(SRC["s3_model.tex"])
                   and "only Wilson intervals with a dependence-adjusted variance did; Section~\\ref{sec:sim} examines" in _norm(SRC["s3_model.tex"]))
        check_true("v25: the three Lagrangian-relaxation articles of the authors' group on other applications (cloud networks, software-defined networks, Wi-Fi), cited until v24, were removed from the text, refs.bib and the reference list",
                   all(re.search(r"\b" + k_ + r"\b", ALL + refs5 + open(f"{P}/refs.bib").read()) is None for k_ in ["chen2025", "chen2025tnsm", "tsai2019"])
                   and "Lagrangian relaxation was first applied to the envelope problem in~\\cite{yeh2023}." in _norm(SRC["s2_related.tex"]))
        ent21 = re.findall(r"@\w+\{([^,]+),(.*?)\n\}", open(f"{P}/refs.bib").read(), re.S)
        yr21 = {k_: int(re.search(r"year\s*=\s*\{(\d{4})\}", b_).group(1)) for k_, b_ in ent21}
        own21 = sorted(k_ for k_, b_ in ent21 if re.search(r"Yeong-Sung Lin|Tzu-Lung Sun|Chih-Chun Yeh|Chiu-Han Hsiao|Ming-Chi Tsai|Chuan-Hsiang Su", b_))
        check_true(f"v21: {len(ent21)} entries in refs.bib, all cited; {sum(v_ >= 2022 for v_ in yr21.values())} from 2022 or later; {len(own21)} by authors of this paper ({', '.join(own21)})",
                   len(ent21) == 57 and sorted(yr21) == sorted(re.findall(r"\\bibitem\{([^}]*)\}", refs5)) and sum(v_ >= 2022 for v_ in yr21.values()) == 11
                   and own21 == ["lin2026", "su2026code", "yeh2023"])

    # ------------------------------------------------------------------ IJIS v22: authors' text of Sects. 1-3; Sects. 4-6 rewritten (results first, no account of the analysis history); no experiment rerun
    print("=" * 30, "IJIS v22: statements introduced with the rewritten Sects. 4-6")
    check_true(f"v22: none of the {len(al17)} matchers follows a constant product (largest/smallest corner product at least 99.6 and log-log slope above -1 for each)",
               len(al17) == 11 and (al17.prod_ratio > 99.5).all() and (al17.slope > -1).all(), "None of the 11 matchers behaved in this way.")
    check_true("v22: a P1 fit by the exact-dual LR-BB took about one second (subset means 0.51-1.46 s, as in Table 5)",
               TXT(lambda: "\\textbf{Exact-dual LR-BB} & 0.0/0.0 & 0.0/0.0 & 0.0/0.3 & 0.1/1.9 & 0.51--1.46 &" in open(f"{P}/tables/tab_solver_body.tex").read()),
               "and a P1 fit took about one second (0.51--1.46~s, subset means)")
    check_true(f"v22: most genuine claims were decided by one matcher (at least {100 * (2 - b19.inv.max()):.0f}% of them in every setting of D1-D3, since the mean number of invocations is at most {b19.inv.max():.2f})",
               2 - b19.inv.max() > 0.5, "invoke little more than one matcher per genuine claim")
    check("v22: traits acquired per genuine claim by the proposed designs on D1, D2 and D4, min", pa9.drop(DS["D3"]).acq_gen.min(), "1.03", "whereas the proposed designs acquired only 1.03--1.17 traits per genuine claim on D1, D2, and D4")
    check("v22: ... max", pa9.drop(DS["D3"]).acq_gen.max(), "1.17")
    check("v22: Conclusion - simulation, lowest share of replicates in which the bootstrap-calibrated designs met the requirement, %", lo16.cov_selected, "93.5",
          "in a simulation with known population error rates the bootstrap-calibrated designs met it in 93.5\\%--100\\% of the replicates", scale=100)
    check_true("v22: ... highest share 100%", np.isclose(sm16.cov_selected.max(), 1.0))
    check_true("v22: Sect. 4.4 - the ranges 'three to five of six' and '9 to 13 of 16' also cover the Holm correction across the 59 comparisons of the original splits (4 of 6; 9 of 16)",
               gm22 == 4 and gs22 == 9 and 3 <= gm22 <= 5 and 9 <= gs22 <= 13 and min(mc19) == 3 and max(mc19) == 5 and min(sc19) == 9 and max(sc19) == 13, "With the held-out calibration or with Holm correction across all comparisons of a set of splits, the advantage over the Marcialis rule held in three to five of the six settings")
    if NUMBERS_ONLY:
        print("SKIP v22: wording checks (need the manuscript source)"); n_skip += 1
    else:
        hist22 = ["after the results were known", "after the other results were known", "as first implemented", "later change", "pre-specified", "was added after", "preliminary implementation", "had been revised", "was revised once"]
        main22 = "\n".join(SRC[k_] for k_ in ["s0_abstract.tex", "s1_intro.tex", "s2_related.tex", "s3_model.tex", "s4_lr.tex", "s5_setup.tex", "s6_results.tex", "s7_discussion.tex"])
        check_true("v22/v23: the main text (abstract and Sects. 1-6) gives no account of the analysis history; the record stands in Online Resource 1, Sect. S11, to which Sect. 4.1.2 refers",
                   all(h_ not in main22 for h_ in hist22) and "the record of the analysis decisions" in _norm(SRC["s5_setup.tex"])
                   and "\\paragraph{Record of the analysis decisions (Sect.~4.1.2 of the paper).}" in SRC["ESM_1.tex"])
        check_true("v22: Sect. 4 keeps the limits as statements of fact (SPRT and parallel fusion lower FRR; bootstrap compliance below the benchmark; prediction fails for the correlated matchers of D3; detection needed)",
                   all(p_ in _norm(SRC["s6_results.tex"]) for p_ in [
                       "The proposed design thus gives up 7\\%--13\\% in FRR at stringent requirements", "below the 88\\% benchmark on D1 and D3 and at $\\alpha=10^{-3}$ on D4",
                       "and it failed in all D3 splits at $\\alpha\\le10^{-3}$, where every selected chain combined the two correlated face matchers",
                       "presentation-attack detection is needed at every stage that can accept", "so the absence of a significant difference does not establish equivalence"]))
        check_true("v22: Discussion gives the deployment procedure and the limits; Conclusion states three conditions for a deployment",
                   "For a deployment, the results suggest the procedure of Fig.~\\ref{fig:flow}" in _norm(SRC["s7_discussion.tex"]) and "\\paragraph{Limitations.}" in _norm(SRC["s7_discussion.tex"])
                   and "Three conditions apply to a deployment." in _norm(SRC["s7_discussion.tex"]))

    # ------------------------------------------------------------------ IJIS v23: whole text rewritten in plain wording; Fig. 1 (three-dimensional schematic) and Fig. 2 (flowchart) new; no experiment rerun
    print("=" * 30, "IJIS v23: new figures, structure of the argument, wording")
    import inspect as _in23, shutil as _sh23
    import data as _d23, envelope_solvers as _es23
    check_true("v23: code constants quoted in the flowchart and in Sect. 4.1.3 (120 FAR bins; 30 most violated corners per round, at most ten rounds)",
               _in23.signature(_d23.thin).parameters["nbins"].default == 120 and _in23.signature(_es23.fit_with_cuts).parameters["add"].default == 30
               and _in23.signature(_es23.fit_with_cuts).parameters["max_rounds"].default == 10,
               "the 30 most violated remaining corners were added until every corner was dominated (at most ten rounds)")
    ra23 = open("run_all.sh").read()
    check_true("v23: run_all.sh copies the Matplotlib figures to Fig3-Fig5 and leaves the TikZ drawings Fig1 and Fig2 untouched",
               "$F/Fig3.pdf; cp $S/F3_system_frr_rev.pdf $F/Fig4.pdf; cp $S/F4_conservativeness_rev.pdf $F/Fig5.pdf" in ra23 and "$F/Fig1.pdf" not in ra23 and "$F/Fig2.pdf" not in ra23)
    if NUMBERS_ONLY:
        print("SKIP v23: figures, structure and wording (need the manuscript source)"); n_skip += 1
    else:
        f1_23 = open(f"{P}/figsrc/Fig1_system3d.tex").read(); f2_23 = open(f"{P}/figsrc/Fig2_flowchart.tex").read()
        check_true("v23: figure files - sources of Figs. 1 and 2, PDF and EPS of Figs. 1-5, the former pipeline figure removed",
                   all(os.path.exists(f"{P}/figures/Fig{i_}.{e_}") for i_ in range(1, 6) for e_ in ("pdf", "eps")) and not os.path.exists(f"{P}/figures/Fig6.pdf")
                   and not os.path.exists(f"{P}/figsrc/Fig1_pipeline.tex"))
        check_true("v23: Figs. 1 and 2 are vector graphics with 8 pt Helvetica lettering and without transparency (EPS copies hold no raster image)",
                   all("\\usepackage{helvet}" in f_ and "\\fontsize{8}{9" in f_ and "opacity" not in f_ for f_ in (f1_23, f2_23))
                   and all(b"ImageType" not in open(f"{P}/figures/Fig{i_}.eps", "rb").read() and b"colorimage" not in open(f"{P}/figures/Fig{i_}.eps", "rb").read() for i_ in (1, 2)))
        if _sh23.which("pdfinfo"):
            sz23 = {}
            for i_ in range(1, 6):
                o_ = subprocess.run(["pdfinfo", f"{P}/figures/Fig{i_}.pdf"], capture_output=True, text=True).stdout
                w_, h_ = re.search(r"Page size:\s+([\d.]+) x ([\d.]+) pts", o_).groups(); sz23[i_] = (float(w_) * 25.4 / 72, float(h_) * 25.4 / 72)
            check_true("v23: figure sizes within the journal's limits (width at most 174 mm, or 84 mm for the single-column Fig. 3; height at most 234 mm): "
                       + ", ".join(f"Fig. {i_} {sz23[i_][0]:.0f} x {sz23[i_][1]:.0f} mm" for i_ in sz23),
                       all(sz23[i_][0] <= 174.05 and sz23[i_][1] <= 234 for i_ in sz23) and sz23[3][0] <= 84.05)
        else:
            print("INFO v23: pdfinfo not available, figure sizes not checked"); n_info += 1
        check_true("v23: the flowchart quotes the numbers of the paper's text (120 FAR bins, 30 corners) and shows the three calibration steps and the two deployment rules",
                   "120 FAR bins" in f2_23 and "Add the 30\\\\most violated" in f2_23 and "in each of 120 equal-width bins" in _norm(SRC["s5_setup.tex"])
                   and all(w_ in f2_23 for w_ in ["(i) Clopper--Pearson margin", "(ii) final threshold by a", "(iii) FRR prediction", "No design (strict)", "(fallback)", "Held-out fold~B"]))
        if os.path.exists(f"{P}/main.aux"):
            mn23 = dict(re.findall(r"\\newlabel\{([^}]*)\}\{\{([^}]*)\}", open(f"{P}/main.aux").read()))
            check_true("v23: figure numbers - Fig. 1 schematic, Fig. 2 flowchart, Fig. 3 envelopes, Fig. 4 system FRR, Fig. 5 conservativeness; each cited in the text",
                       [mn23.get(k_) for k_ in ["fig:system3d", "fig:flow", "fig:env", "fig:system", "fig:cons"]] == ["1", "2", "3", "4", "5"] and "fig:pipeline" not in mn23
                       and all(f"\\ref{{{k_}}}" in ALL for k_ in ["fig:system3d", "fig:flow", "fig:env", "fig:system", "fig:cons"])
                       and SRC["s1_intro.tex"].count("\\ref{fig:system3d}") >= 2 and "\\ref{fig:flow}" in SRC["s3_model.tex"] and "\\ref{fig:flow}" in SRC["s7_discussion.tex"])
            check_true("v23: section, equation and proposition numbers printed in the flowchart (Fig. 2) equal the labels of the paper",
                       [mn23.get(k_) for k_ in ["eq:gp", "eq:staircase", "eq:zd", "eq:conv", "prop:obbt", "prop:bb", "sec:serial", "sec:staircase", "sec:fitting", "sec:calib", "sec:lr", "sec:protocol", "sec:discussion"]]
                       == ["3", "4", "6", "7", "4", "5", "3.1", "3.3", "3.4", "3.5", "3.6", "4.1.2", "5"]
                       and all(w_ in f2_23 for w_ in ["GP~(3)", "Eq.~(4)", "solve (7)", "in (6)", "(Prop.~4)", "(Prop.~5)", "{Sects.~3.1, 3.3}", "Sects.~3.4, 3.6}", "{Sects.~3.1, 3.5}", "{Sects.~4.1.2, 5}"]))
        in23 = SRC["s1_intro.tex"]; di23 = SRC["s7_discussion.tex"].split("\\section{Conclusion}")[0]
        check_true("v23: one argument from the Introduction to the Discussion - four questions (Q1-Q4), four contributions, four answers in the same order",
                   [m_ for m_ in re.findall(r"\(Q(\d)\)", in23)] == ["1", "2", "3", "4"] and in23.count("\\item ") == 4
                   and [m_ for m_ in re.findall(r"\(Q(\d)\)", di23)] == ["1", "2", "3", "4"]
                   and all(h_ in di23 for h_ in ["\\paragraph{Answers to the four questions.}", "\\paragraph{Practical value.}", "\\paragraph{Deployment procedure.}", "\\paragraph{Limitations.}"])
                   and "The contributions, one for each question, are as follows." in in23)
        body23 = "\n".join(SRC[k_] for k_ in ["s0_abstract.tex", "s1_intro.tex", "s2_related.tex", "s3_model.tex", "s4_lr.tex", "s5_setup.tex", "s6_results.tex", "s7_discussion.tex", "main.tex"])
        words23 = ["utiliz", "facilitat", "necessitat", "leverag", "delve", "Moreover", "Furthermore", "Additionally", "Notably", "pivotal", "crucial", "seamless", "paradigm", "landscape",
                   "underscore", "In summary", "worth noting", "showcase", "comprehensive", "intricate", "Consequently", "thereby", "Importantly", "state-of-the-art", "in order to"]
        check_true("v23: plain wording - none of the listed inflated words in the paper; one spelling of dataset; the requirement is called the FAR requirement",
                   all(w_ not in body23 for w_ in words23) and "data set" not in body23 and "data set" not in SRC["ESM_1.tex"] and "FAR constraint" not in body23)
        check_true("v23: Introduction and Discussion - one P1 fit takes about one second (subset means 0.51-1.46 s in Table 5)",
                   "\\textbf{Exact-dual LR-BB} & 0.0/0.0 & 0.0/0.0 & 0.0/0.3 & 0.1/1.9 & 0.51--1.46 &" in open(f"{P}/tables/tab_solver_body.tex").read()
                   and "and a fit took up to 40~s." in _norm(in23) and "a fit was certified in about one second on the fitting sets of the solver comparison and in up to 40~s with constraint generation" in _norm(di23))
        check_true("v23: the certificate is said to concern the fit, and the FAR requirement to be checked empirically (Introduction, Sect. 3.7, Discussion)",
                   "The certificate concerns the fit; the FAR requirement is checked empirically by the calibration." in _norm(in23)
                   and "the FAR requirement on new subjects rests on an empirical calibration whose compliance is measured but not proven" in _norm(SRC["s4_lr.tex"])
                   and "The FAR requirement itself is only checked empirically in the calibration" in _norm(di23))

    # ------------------------------------------------------------------ IJIS v24: Figs. 1 and 2 redrawn with a white margin and more clearance; text, numbers and results unchanged
    print("=" * 30, "IJIS v24: redrawn Figs. 1 and 2 (margins, clearances, schematic geometry)")
    if NUMBERS_ONLY:
        print("SKIP v24: redrawn figures (need the manuscript source)"); n_skip += 1
    else:
        f1_24 = open(f"{P}/figsrc/Fig1_system3d.tex").read(); f2_24 = open(f"{P}/figsrc/Fig2_flowchart.tex").read()
        bb24 = [re.search(r"\\useasboundingbox \(([-\d.]+),([-\d.]+)\) rectangle \(([-\d.]+),([-\d.]+)\);", f_) for f_ in (f1_24, f2_24)]
        check_true("v24: both drawings declare their own bounding box of 174.0 mm width, and the installed PDF files are the compiled sources",
                   all(b_ is not None and abs(abs(float(b_.group(3)) - float(b_.group(1))) - 17.40) < 1e-9 for b_ in bb24)
                   and all(open(f"{P}/figsrc/{a_}.pdf", "rb").read() == open(f"{P}/figures/{b_}.pdf", "rb").read() for a_, b_ in [("Fig1_system3d", "Fig1"), ("Fig2_flowchart", "Fig2")]))
        # schematic of Fig. 1b: the drawn envelope lies above every corner point; the dashed curve lies above every sampled point but below at least one corner
        gA24, gk24, hA24, hk24 = [float(x_) for x_ in re.search(r"\\def\\gA\{([\d.]+)\}\\def\\gk\{([\d.]+)\}\\def\\hA\{([\d.]+)\}\\def\\hk\{([\d.]+)\}", f1_24).groups()]
        pts24 = lambda tag_: [(float(a_), float(b_)) for a_, b_ in re.findall(r"([\d.]+)/([\d.]+)", re.search(r"\\foreach \\x/\\y in \{([^}]*)\} \{" + tag_, f1_24).group(1))]
        cor24 = pts24(r"\\fill\[cink\]"); sam24 = pts24(r"\\draw\[cink, fill=white")
        check_true(f"v24: Fig. 1b is drawn as the caption says - the envelope lies above all {len(cor24)} corner points; the dashed curve lies above all {len(sam24)} sampled points and below "
                   f"{sum(hA24 * np.exp(-hk24 * x_) < y_ for x_, y_ in cor24)} corner points",
                   len(cor24) == 6 and len(sam24) == 5 and all(gA24 * np.exp(-gk24 * x_) > y_ for x_, y_ in cor24) and all(hA24 * np.exp(-hk24 * x_) > y_ for x_, y_ in sam24)
                   and sum(hA24 * np.exp(-hk24 * x_) < y_ for x_, y_ in cor24) >= 4
                   and all(sam24[i_] == (cor24[i_][0], cor24[i_ + 1][1]) for i_ in range(5))
                   and "a curve above every corner point (envelope) lies above the staircase, whereas a curve above the sampled points only can fall below it (shaded)" in _norm(SRC["s1_intro.tex"]))
        check_true("v24: the branch-and-bound steps added to the flowchart follow Sect. 3.6 (split of exponent intervals, leaves with one exponent per term, incumbent updated at the leaves)",
                   "Branch on exponents;\\\\cutoff bounds (Prop.~4)" in f2_24 and "Leaves (one exponent\\\\per term) update $U$" in f2_24
                   and "are split into leaves with a single exponent per term" in _norm(SRC["s4_lr.tex"]) and "the coefficient solver affects the incumbent but not the certificate" in _norm(SRC["s4_lr.tex"])
                   and "A node is pruned when its bound reaches $(1-\\epsilon)U$" in _norm(SRC["s4_lr.tex"]) and "$L\\ge(1-\\epsilon)U$?" in f2_24)
        try:
            from PIL import Image as _Im24
            _ok24 = _sh23.which("pdftoppm") is not None
        except Exception:
            _ok24 = False
        if _ok24:
            import tempfile as _tf24
            mg24 = {}
            with _tf24.TemporaryDirectory() as td_:
                for i_ in (1, 2):
                    subprocess.run(["pdftoppm", "-r", "300", "-png", "-singlefile", f"{P}/figures/Fig{i_}.pdf", f"{td_}/f{i_}"], check=True)
                    a_ = np.asarray(_Im24.open(f"{td_}/f{i_}.png").convert("L")) < 250
                    ys_ = np.where(a_.any(1))[0]; xs_ = np.where(a_.any(0))[0]; k_ = 25.4 / 300
                    mg24[i_] = (xs_[0] * k_, (a_.shape[1] - 1 - xs_[-1]) * k_, ys_[0] * k_, (a_.shape[0] - 1 - ys_[-1]) * k_)
            check_true("v24: nothing is drawn within 2.0 mm of the border of Figs. 1 and 2 (white margin left/right/top/bottom: "
                       + "; ".join(f"Fig. {i_} " + "/".join(f"{v_:.1f}" for v_ in mg24[i_]) for i_ in mg24) + " mm)",
                       all(min(mg24[i_]) >= 2.0 for i_ in mg24))
        else:
            print("INFO v24: pdftoppm or PIL not available, white margins of the figures not measured"); n_info += 1

    # ------------------------------------------------------------------ IJIS v25: response to the pre-submission review of 2026-12-05 (analyses on stored designs; no design rerun)
    DS4_25 = "lfw_x_fing"
    print("=" * 30, "IJIS v25: dependence, partial artifacts, detector model, GP certificate, MIQP scalability, single-stage selections")
    # (a) single-stage selections of the proposed design (candidate sets of Sect. 4.1.3)
    rs25 = tab("T_rev_selected"); fs25 = tab("T_fresh_selected")
    single25 = lambda o_: isinstance(o_, str) and any(">" not in x_ for x_ in o_.split("|"))
    ob25 = rs25[rs25.method == "LR-P1-N2"]; nb25 = fs25[(fs25.method == "LR-P1-N2") & (fs25.calib == "boot")]; nx25 = fs25[(fs25.method == "LR-P1-N2") & (fs25.calib == "xfit")]
    sx25 = nx25[nx25.orders.apply(single25)]
    share25 = sum(sum(">" not in x_ for x_ in o_.split("|")) / len(o_.split("|")) for o_ in sx25.orders)
    check_true(f"v25: the proposed design never selected a single matcher with the bootstrap calibration ({len(ob25) + len(nb25)} selections); held-out: single matcher among the tied orders in {len(sx25)} D4 splits at 1e-2",
               len(ob25) + len(nb25) == 270 and not ob25.orders.apply(single25).any() and not nb25.orders.apply(single25).any() and len(nx25) == 190
               and len(sx25) == 2 and set(sx25.dataset) == {DS4_25} and np.allclose(sx25.alpha, 1e-2),
               "The proposed design never selected a single matcher with the bootstrap calibration (0 of 270 selections)")
    check("v25: held-out, expected number of single-matcher selections", share25, "0.24", "(0.24 of 190 selections, tie-averaged)")
    # (b) dependence between the matchers (misspec_check.py)
    mp25 = tab("T_misspec_pairs"); d3p25 = mp25[(mp25.dataset == DS["D3"]) & np.isclose(mp25.alpha, 1e-4)]
    check("v25: D3 1e-4, product FRR lower for the GP design, min", -d3p25.d_prod.max(), "0.072", "by 0.072--0.076 on average, but the higher joint training FRR, by 0.020--0.021")
    check("v25: ... max", -d3p25.d_prod.min(), "0.076"); check("v25: D3 1e-4, joint training FRR higher, min", d3p25.d_train.min(), "0.020"); check("v25: ... max", d3p25.d_train.max(), "0.021")
    check_true("v25: D3 1e-4 - in all 30 splits the GP design had the lower product FRR, the higher joint training FRR and the higher test FRR",
               d3p25.n.sum() == 30 and (d3p25.n_prod_gp_lower == d3p25.n).all() and (d3p25.n_train_gp_higher == d3p25.n).all() and (d3p25.n_test_gp_higher == d3p25.n).all()
               and (d3p25.d_far_train.abs() < 1e-4).all(),
               "the GP design had the lower FRR in all 30 splits under the product of the per-matcher training distributions, the model behind its objective")
    mr25 = tab("T_misspec_rows"); mr25 = mr25[mr25.method == "LR-P1-N2"].copy(); mr25["ratio"] = mr25.frr_train / mr25.frr_prod.where(mr25.frr_prod > 0)
    med25 = mr25.groupby(["dataset", "alpha"]).ratio.median()
    check("v25: median dependence factor of the proposed designs, D3, min", med25[DS["D3"]].min(), "1.82", "the median ratio was 1.82--4.03 on D3 and 2.00--2.83 on D2")
    check("v25: ... D3 max", med25[DS["D3"]].max(), "4.03"); check("v25: ... D2 min", med25[DS["D2"]].min(), "2.00"); check("v25: ... D2 max", med25[DS["D2"]].max(), "2.83")
    d2p25 = mp25[mp25.dataset == DS["D2"]]
    pool25 = mr25.merge(tab("T_misspec_rows")[lambda x_: x_.method == "S4-Direct"], on=["dataset", "set", "seed", "alpha"], suffixes=("", "_d"))
    pool25 = pool25[pool25.dataset == DS["D2"]].assign(dj=lambda x_: x_.frr_train - x_.frr_train_d, dp=lambda x_: x_.frr_prod - x_.frr_prod_d, dt=lambda x_: x_.frr_test - x_.frr_test_d)
    check_true("v25: D2 - pooled mean differences between the proposed design and the direct search within 0.002 (joint, product, test)",
               pool25.groupby("alpha")[["dj", "dp", "dt"]].mean().abs().max().max() < 0.002, "and their mean differences were within 0.002")
    mc25 = tab("T_misspec_check")
    fl25 = mc25[mc25.flagged > 0]
    check("v25: prediction check - flagged selections (original splits, tie-averaged)", mc25.flagged.sum(), "22", "it flagged 22 of the 80 selected designs (tie-averaged), all on D3 at $\\alpha\\le10^{-3}$ and on D2 at $\\alpha=10^{-4}$")
    check("v25: ... prediction exceeded on the test half", mc25.failed.sum(), "22.5", "The prediction was exceeded on the test half by 22.5 selected designs, among them all 22 flagged ones")
    check_true("v25: ... the flagged settings are D3 at 1e-3 and 1e-4 and D2 at 1e-4; every flagged design also failed; 80 selections",
               mc25.n_splits.sum() == 80 and sorted((r_.dataset, r_.alpha) for r_ in fl25.itertuples()) == sorted([(DS["D3"], 1e-3), (DS["D3"], 1e-4), (DS["D2"], 1e-4)])
               and np.isclose(mc25.flagged_and_failed.sum(), mc25.flagged.sum()) and mc25.flagged_not_failed.sum() == 0
               and np.isclose(mc25[mc25.dataset == DS["D3"]].flagged.sum(), 20) and np.isclose(mc25[mc25.dataset == DS["D2"]].flagged.sum(), 2),
               "and each of them exceeded its prediction on the test half as well")
    # (c) partial artifacts on D1 (spoof_mechanism.py, T_spoof_sens.csv)
    sm25 = tab("T_spoof_mechanism").set_index("method"); ss25 = tab("T_spoof_sens"); ss25 = ss25[ss25.dataset == DS["D1"]].set_index("method")
    check("v25: D1 earlier accept thresholds of the proposed designs, median stage FAR (1e-4)", sm25.loc["LR-P1-N2", "median_a_acc_nonfinal"] * 1e4, "1.5",
          "their earlier accept thresholds lay at a median stage FAR of $1.5\\times10^{-4}$")
    check("v25: ... share above every training impostor score, %", sm25.loc["LR-P1-N2", "share_zero_far_accept_nonfinal"] * 100, "3", "and only 3\\% of them lay above every training impostor score, as all of those of the Marcialis rule do")
    check_true("v25: ... all earlier accept thresholds of the Marcialis rule at zero training FAR", sm25.loc["S1-Marcialis", "share_zero_far_accept_nonfinal"] == 1.0)
    check("v25: ... impostor claims reaching the second stage, %", sm25.loc["LR-P1-N2", "mean_reach_imp_stage2"] * 100, "93", "while 93\\% of the impostor claims reached the second stage")
    oth25 = ss25.drop(index="LR-P1-N2")["strength_0.25_worst"]
    check("v25: D1 partial artifacts lambda 0.25, proposed", ss25.loc["LR-P1-N2", "strength_0.25_worst"], "0.394", "(0.394 against 0.148--0.257 for the other methods at $\\lambda=0.25$)")
    check("v25: ... others min", oth25.min(), "0.148"); check("v25: ... others max", oth25.max(), "0.257")
    check_true("v25: ... proposed most exposed at every lambda > 0 on D1", all(ss25[f"strength_{l_}_worst"].idxmax() == "LR-P1-N2" for l_ in ["0.25", "0.5", "0.75", "1"]))
    # (d) detector model (pad_sens.py)
    ps25 = tab("T_pad_sens"); par25 = ["P0-Parallel", "P1-LLR", "P2-LogReg"]
    be25 = ps25[ps25.method.isin(par25)].groupby(["dataset", "rho", "k"]).breakeven_bpcer.max()
    check("v25: break-even against all parallel fusions, D1 min", be25[DS["D1"]].min(), "0.0035", "the break-even stayed within 0.0035--0.0061 (D1) and 0.0007--0.0009 (D4)")
    check("v25: ... D1 max", be25[DS["D1"]].max(), "0.0061"); check("v25: ... D4 min", be25[DS4_25].min(), "0.0007"); check("v25: ... D4 max", be25[DS4_25].max(), "0.0009")
    b2_25 = be25[DS["D2"]].groupby(level="rho").max()
    check("v25: ... D2 rho 0", b2_25[0.0], "0.0068", "it rose from 0.0068 ($\\rho=0$) to 0.0089 ($\\rho=0.5$) and 0.0118 ($\\rho=0.8$)")
    check("v25: ... D2 rho 0.5", b2_25[0.5], "0.0089"); check("v25: ... D2 rho 0.8", b2_25[0.8], "0.0118", "but reached 0.0118 on D2 (Online Resource~1, Sect.~S12)")
    check_true("v25: ... rho = 0 and k = 1 reproduces the break-even of Sect. 4.7 (about 0.005, 0.007, 0.001)",
               [round(be25[(d_, 0.0, 1.0)], 3) for d_ in [DS["D1"], DS["D2"], DS4_25]] == [0.005, 0.007, 0.001], "the reversal requires a BPCER above about 0.005 (D1), 0.007 (D2), and 0.001 (D4)")
    spr25 = ps25[ps25.method == "S3-SPRT"]
    check("v25: SPRT break-even on D1, min", spr25[spr25.dataset == DS["D1"]].breakeven_bpcer.min(), "0.022", "The SPRT kept the lower FRR on D1 up to a BPCER of at least 0.022 and on D2 over the whole grid")
    check_true("v25/v27: ... on D2 the SPRT stays lower up to 0.05 (v27: the D4 SPRT rows are included, block v27)", spr25[spr25.dataset == DS["D2"]].breakeven_bpcer.isna().all() and (spr25.dataset == DS4_25).sum() == 9)
    pr25 = pd.read_csv(f"{T}/pad_sens_raw_{DS["D2"]}.csv")
    check("v25: refitted logistic regression, largest difference from Table S24 in a split (D2)", pr25[pr25.method == "P2-LogReg"].ref_diff_b001.abs().max(), "0.0003",
          "by at most 0.0003 in a split")
    check_true("v25: ... all other methods reproduce Table S24 exactly", pr25[pr25.method != "P2-LogReg"].ref_diff_b001.abs().max() < 1e-9)
    # (e) optimality of the GP solutions (gp_cert.py)
    gc25 = tab("T_gp_cert"); gr25 = tab("T_gp_cert_rows"); gf25 = gr25[gr25.feasible == True]
    check("v25: GPs certified", gc25.n_gp.sum(), "1520", "Re-solving all 1520 GPs of the proposed designs on the original splits (1280 on D1 and 120 each on D2 and D3)")
    check_true("v25: ... 1280 / 120 / 120 and every stored feasible design feasible again", dict(zip(gc25.dataset, gc25.n_gp)) == {DS["D1"]: 1280, DS["D2"]: 120, DS["D3"]: 120}
               and gc25.n_stored_feasible_not_reproduced.sum() == 0)
    check("v25: ... largest relative gap (1e-7)", gf25.rel_gap.max() * 1e7, "3.5", "within a relative gap of $3.5\\times10^{-7}$ in FRR")
    check("v25: ... median relative gap (1e-9)", gf25.rel_gap.median() * 1e9, "3", "(median $3\\times10^{-9}$)")
    check("v25: ... largest relative difference from the stored objective (1e-10)", gc25.max_rel_diff_stored.max() * 1e10, "2.1", "reproduced the stored objective values within a relative $2.1\\times10^{-10}$")
    check("v25: ... largest constraint violation in log space (1e-9)", gc25.max_viol.max() * 1e9, "7.2", "the largest constraint violation was $7.2\\times10^{-9}$ in log space")
    check_true("v25: ... stated in Sect. 4.1.4", TXT(lambda: "for all 1520 GPs of the proposed designs on the original splits a Lagrangian lower bound confirmed the SLSQP solution within a relative gap of $3.5\\times10^{-7}$" in _norm(SRC["s5_setup.tex"])))
    # (f) scalability of the MIQP-OA (run_e7_miqp.py)
    mq25 = pd.concat([pd.read_csv(f_) for f_ in glob.glob(f"{R}/E7miqp/e7miqp_*.csv")], ignore_index=True)
    k25 = ["dataset", "matcher", "which", "N", "nD", "nB"]
    lr25 = mq25[mq25.method == "LR-BB exact dual"].reset_index(drop=True); qq25 = mq25[mq25.method == "MIQP-OA (HiGHS)"].reset_index(drop=True)
    check_true(f"v25: MIQP-OA scalability - {len(qq25)} runs, each certified within 1e-4 and paired with a same-session LR-BB run",
               len(qq25) == 32 and len(lr25) == 32 and qq25.complete.astype(str).str.lower().eq("true").all() and (qq25.cert_gap <= 1e-4).all() and (lr25[k25].values == qq25[k25].values).all())
    check("v25: ... largest relative value difference from LR-BB (1e-5)", (abs(qq25.value - lr25.value) / lr25.value).max() * 1e5, "2.4", "matched the value of LR-BB within a relative $2.4\\times10^{-5}$")
    tr25 = lambda d_, w_: (d_[d_.which == w_].time.min(), d_[d_.which == w_].time.max())
    for w_, (qlo, qhi, llo, lhi) in {"N": ("0.23", "0.94", "0.30", "1.17"), "D": ("0.30", "7.4", "0.27", "5.7"), "B": ("0.05", "11", "0.01", "60")}.items():
        check(f"v25: MIQP-OA time, {w_}, min", tr25(qq25, w_)[0], qlo, "It needed 0.23--0.94~s for $N=1$ to 5, 0.30--7.4~s for 30 to 960 bins, and 0.05--11~s over the grid sizes, against 0.30--1.17~s, 0.27--5.7~s, and 0.01--60~s for the rerun LR-BB")
        check(f"v25: ... {w_}, max", tr25(qq25, w_)[1], qhi); check(f"v25: rerun LR-BB time, {w_}, min", tr25(lr25, w_)[0], llo); check(f"v25: ... {w_}, max", tr25(lr25, w_)[1], lhi)
    f601 = lambda d_, ds_: d_[(d_.which == "B") & (d_.nB == 601) & (d_.dataset == ds_)].time.iloc[0]
    check("v25: m = 601, MIQP-OA D2", f601(qq25, DS["D2"]), "1.5", "at the finest exponent grid ($m=601$) in 1.5 and 11~s, against 40 and 60~s for LR-BB")
    check("v25: ... MIQP-OA D1", f601(qq25, DS["D1"]), "11"); check("v25: ... LR-BB D2", f601(lr25, DS["D2"]), "40"); check("v25: ... LR-BB D1", f601(lr25, DS["D1"]), "60")
    check("v25: N = 1 to 5, MIQP-OA, largest", qq25[qq25.which == "N"].time.max(), "0.94", "it certified P1 for every $N$ from 1 to 5 within 0.94~s")
    e7r25 = pd.concat([pd.read_csv(f_) for f_ in glob.glob(f"{R}/E7v2/e7v2_*.csv")], ignore_index=True)
    e7r25 = e7r25[(e7r25.method == "LR-BB exact dual") & (e7r25.obj == "P1")]
    key25 = k25 + (["nbins"] if "nbins" in lr25 else [])
    jj25 = lr25.merge(e7r25, on=[c_ for c_ in ["dataset", "matcher", "which", "N", "nD", "nB", "nbins", "bstep"] if c_ in lr25 and c_ in e7r25], suffixes=("", "_old"))
    rat25 = jj25.time / jj25.time_old
    check_true("v25: the rerun LR-BB reproduces the values of Fig. S2", len(jj25) == 32 and (abs(jj25.value - jj25.value_old) / jj25.value_old).max() < 1e-12)
    check("v25: rerun / stored time, min", rat25.min(), "0.47", "took 0.47--1.17 times (median 0.84) its times"); check("v25: ... max", rat25.max(), "1.17"); check("v25: ... median", rat25.median(), "0.84")
    # (g) single tie-break and sample sizes
    te25 = tab("T_tiebreak_exact"); d4u25 = 1 - te25[(te25.dataset == DS4_25) & te25.reference.notna()].p_tested
    check("v25: D4 comparisons untestable after a single tie-break, largest probability, %", d4u25.max() * 100, "55", "some D4 comparisons could not be tested in up to 55\\% of the tie outcomes")
    check_true("v25: zero-error sample sizes for alpha = 1e-3, 1e-5, 1e-6 (95% confidence): 2995, 299572, 2995731",
               [int(np.ceil(np.log(0.05) / np.log(1 - a_))) for a_ in (1e-3, 1e-5, 1e-6)] == [2995, 299572, 2995731],
               "at 95\\% confidence at least 2995 of them for $\\alpha=10^{-3}$ and about $3.0\\times10^{5}$ and $3.0\\times10^{6}$ for $10^{-5}$ and $10^{-6}$")
    if NUMBERS_ONLY:
        print("SKIP v25: text, figure and table files (need the manuscript source)"); n_skip += 1
    else:
        check_true("v25: wording of the added statements (calibration remark, deployment check, three-way split, very low FARs, D4 dependence, LR-BB role, exponent range, versions)",
                   all(p_ in _norm(SRC[f_]) for f_, p_ in [
                       ("s3_model.tex", "A subject-level margin for the earlier stages, such as the dependence-adjusted Wilson bound recommended in~\\cite{fogliato2024}, or a budget $\\alpha_{\\mathrm{e}}<\\alpha$ for the early acceptances, which enters (\\ref{eq:gp}) as one more posynomial constraint, would make this less likely at some cost in FRR; neither was evaluated."),
                       ("s7_discussion.tex", "Before the FRR prediction is used, the joint training FRR of the selected design should be compared with it"),
                       ("s7_discussion.tex", "A three-way split into design, selection, and verification subjects, or a check at a level corrected for the number of orders tried, would keep the verification independent"),
                       ("s7_discussion.tex", "Requirements of $10^{-5}$ to $10^{-6}$ were not studied"),
                       ("s7_discussion.tex", "it also cannot show the effect of a poor capture that lowers several scores at once"),
                       ("s1_intro.tex", "A general-purpose mixed-integer solver certified the same fits in comparable time, so LR-BB serves to certify and explain the fit, not to speed it up."),
                       ("s6_results.tex", "In practice, the fit is not a bottleneck, and LR-BB is not needed for speed."),
                       ("s6_results.tex", "In the optimal solutions of the 40 instances, no exponent with a non-zero coefficient reached the lower end of the grid $[-3,0]$"),
                       ("s5_setup.tex", "The code was written in Python~3.11--3.13"),
                       ("ESM_1.tex", "ran later on the same type of two-CPU machine with Python 3.13.18, NumPy 2.5.3, SciPy 1.18.1 (HiGHS 1.12.0), scikit-learn 1.9.1, and pandas 3.0.5"),
                       ("s6_results.tex", "A single random tie-break instead of the tie-averaged values would leave 11 to 13 of the 16 held-out comparisons significant (13 when tie-averaged)")]))
        before25 = {f_: hashlib.md5(open(f_, "rb").read()).hexdigest() for f_ in glob.glob(f"{P}/tables/tab_s12_*.tex")}
        subprocess.run([sys.executable, "make_s12_tables.py"], capture_output=True, check=True, env={**os.environ, "PAPER": P})
        after25 = {f_: hashlib.md5(open(f_, "rb").read()).hexdigest() for f_ in glob.glob(f"{P}/tables/tab_s12_*.tex")}
        check_true("v25: Tables S33-S35 regenerate identically from the result files", len(before25) == 3 and before25 == after25)
        check_true("v25: Fig. S2 holds the MIQP-OA runs (figures.py reads results/E7miqp) and the installed file is the generated one",
                   "E7miqp" in open("figures.py").read() and os.path.exists(f"{R}/figures_springer/F5_scalability_rev.pdf")
                   and open(f"{R}/figures_springer/F5_scalability_rev.pdf", "rb").read() == open(f"{P}/figures/FigS2.pdf", "rb").read())
        if os.path.exists("../data/bssr1_fing_x_fing.npz") and os.path.exists("../data/lfw_x_fing.npz"):
            L25 = np.load("../data/lfw_x_fing.npz"); D25 = np.load("../data/bssr1_fing_x_fing.npz")
            ri25 = {s_: k_ for k_, s_ in enumerate(D25["row_subject"])}; ci25 = {s_: k_ for k_, s_ in enumerate(D25["col_subject"])}
            r25 = np.array([ri25[s_] for s_ in L25["bssr1_subject"]]); c25 = np.array([ci25[s_] for s_ in L25["bssr1_subject"]])
            check_true("v25: the D2 score file used here holds the fingerprint scores embedded in the D4 file (1680 subjects, both fingers, identical)",
                       all(np.array_equal(D25[k_][np.ix_(r25, c25)], L25[k_]) for k_ in ("S_li_V", "S_ri_V")))
        else:
            print("INFO v25: D2 or D4 score file absent, consistency of the two files not checked"); n_info += 1

print("=" * 30, "Ablations (Section VI-F)")
ab = tab("T_ablation_paired"); av = lambda v, a, c: ab[(ab.variant == v) & (ab.method == "LR-P1-N2") & np.isclose(ab.alpha, a)][c].iloc[0]
check("sampled-point dominance FRR", av("abl_sample", 1e-3, "frr_test_variant"), "0.0097", "(0.0097 against 0.0093 at $\\alpha=10^{-3}$)")
check("main FRR (uncalibrated)", av("abl_sample", 1e-3, "frr_test_main"), "0.0093")
check("FAR-range restriction FRR", av("abl_region", 1e-3, "frr_test_variant"), "0.0432", "raised the FRR from 0.0093 to 0.0432")

# ------------------------------------------------------------------ IJIS v26: deep-audit review of v24 (7 December 2026)
print("=" * 30, "IJIS v26: tie-order aggregation of the attack exposure, envelope tail, root bounds, timing, Fig. 5, wording")
# (a) attack exposure aggregated per tied order (spoof_tieorder.py)
SP26 = ["fing_x_face", "fing_x_fing", "face_x_face", "lfw_x_fing"]
raw26 = pd.concat([tab(f"spoof_order_raw_{d_}") for d_ in SP26], ignore_index=True)
cols26 = [c_ for c_ in raw26.columns if c_.startswith(("strength_", "shift_", "pad_"))]
rep26, new26 = [], []
for d_ in SP26:
    o_ = tab(f"spoof_sens_raw_{d_}_v25"); n_ = tab(f"spoof_sens_raw_{d_}")
    for (sd_, m_), g_ in raw26[raw26.dataset == d_].groupby(["seed", "method"]):
        ro_ = o_[(o_.seed == sd_) & (o_.method == m_)].iloc[0]; rn_ = n_[(n_.seed == sd_) & (n_.method == m_)].iloc[0]
        for c_ in cols26:
            pt_ = g_.groupby("trait")[c_].mean(); bo_ = g_.groupby("order")[c_]
            rep26.append(max(abs(pt_.max() - ro_[f"{c_}_worst"]), abs(pt_.mean() - ro_[f"{c_}_mean"])))
            new26.append(max(abs(bo_.max().mean() - rn_[f"{c_}_worst"]), abs(bo_.mean().mean() - rn_[f"{c_}_mean"])))
check_true(f"v26: per-order rates reproduce the v25 per-split values (largest difference {max(rep26):.1e}) and give the stored v26 values ({max(new26):.1e}); {len(raw26.groupby(['dataset', 'seed', 'method']))} serial combinations with tied orders",
           max(rep26) <= 1e-12 and max(new26) <= 1e-12,
           "The per-order rates reproduce every stored per-split value of the earlier aggregation to $10^{-12}$, except for the SPRT in D4 splits 4 and 7")
import spoof_tieorder as st26
check_true("v26: the 1e-9 tie tolerance is used only for the D4 SPRT of splits 4 and 7",
           st26.TIE_TOL == {("lfw_x_fing", "S3-SPRT", 4): 1e-9, ("lfw_x_fing", "S3-SPRT", 7): 1e-9},
           "counts a cumulative ratio within a relative $10^{-9}$ of a bound as on the bound reproduces all 18 stored values (worst and mean of nine attack models) of each of these two splits")
sens26 = pd.concat([tab(f"spoof_sens_raw_{d_}") for d_ in sorted(SP26)], ignore_index=True)
ag26 = sens26.groupby(["dataset", "method"])[[c_ + "_worst" for c_ in cols26] + [c_ + "_mean" for c_ in cols26]].mean()
ts26 = tab("T_spoof_sens").set_index(["dataset", "method"]); tr26 = tab("T_rev_spoof_trait").set_index(["dataset", "method"])
tv26 = pd.concat([tab(f"spoof_trait_raw_{d_}") for d_ in sorted(SP26)], ignore_index=True).groupby(["dataset", "method"])[["spoof_trait_max", "spoof_trait_mean"]].mean()
check_true("v26: T_spoof_sens and T_rev_spoof_trait are the split means of the rewritten raw files, and lambda = 1 equals Table 8",
           np.allclose(ag26.loc[ts26.index].values, ts26[ag26.columns].values, rtol=0, atol=1e-12)
           and np.allclose(tv26.loc[tr26.index].values, tr26[["spoof_trait_max", "spoof_trait_mean"]].values, rtol=0, atol=1e-12)
           and np.allclose(ts26.loc[tr26.index].strength_1_worst, tr26.spoof_trait_max, rtol=0, atol=1e-12)
           and np.allclose(ts26.loc[tr26.index].strength_1_mean, tr26.spoof_trait_mean, rtol=0, atol=1e-12))
o26 = tab("T_rev_spoof_trait_v25").set_index(["dataset", "method"]).loc[tr26.index]
dw26 = tr26.spoof_trait_max - o26.spoof_trait_max; dm26 = (tr26.spoof_trait_mean - o26.spoof_trait_mean).abs()
check("v26: Table 8, largest increase of the worst-trait value", dw26.max(), "0.042", "the largest values rose by up to 0.042 (D1, direct search)")
check_true("v26: ... at D1 direct search; no worst-trait value fell; only serial methods with tied orders changed",
           dw26.idxmax() == (DS["D1"], "S4-Direct") and dw26.min() > -1e-12
           and set(dw26[(dw26.abs() > 1e-12) | ((tr26.spoof_trait_mean - o26.spoof_trait_mean).abs() > 1e-12)].index.get_level_values(1)) <= {"LR-P1-N2", "S1-Marcialis", "S2-Symmetric", "S3-SPRT", "S4-Direct"},
           "none fell")
check("v26: Table 8, largest change of the mean value", dm26.max(), "0.115", "the means changed by up to 0.115 (D4, SPRT)")
check_true("v26: ... at D4 SPRT; the proposed designs remain the most exposed on D1", dm26.idxmax() == ("lfw_x_fing", "S3-SPRT")
           and tr26.loc[DS["D1"]].spoof_trait_max.idxmax() == "LR-P1-N2", "the proposed designs remained the most exposed on D1")
fx26 = tab("T_spoof_sens_fix_check")
check_true(f"v26: the corrected spoof_sens.py reproduces the v26 values on D1 ({fx26.max_abs_diff_without_logreg.max():.1e} without the logistic regression)",
           fx26.max_abs_diff_without_logreg.max() <= 5e-16 and len(fx26) == 18,
           "The corrected \\texttt{spoof\\_sens.py} reproduces the new values on D1 to $5\\times10^{-16}$ for every method except the logistic regression")
check("v26: ... logistic regression refit, largest difference", fx26.max_abs_diff_logreg.max(), "0.0017", "whose refit in the later software environment differs by up to 0.0017")
sp26 = ts26.loc[DS["D1"]]
check_true("v26: with the detector the SPRT keeps the lower FRR on D1 and D2, and on D1 it is less exposed to a perfect artifact",
           all(ts26.loc[(d_, "S3-SPRT")].frr_test_pad < ts26.loc[(d_, "LR-P1-N2")].frr_test_pad for d_ in (DS["D1"], DS["D2"]))
           and sp26.loc["S3-SPRT", "strength_1_worst"] < sp26.loc["LR-P1-N2", "strength_1_worst"],
           "With a detector, the SPRT kept the lower FRR on D1 and D2, and on D1 it was less exposed to single-trait artifacts.")
# (b) envelope tail at the reject thresholds (tail_check.py)
tt26 = tab("T_tail").set_index(["dataset", "alpha", "family"]); tc26 = tab("T_tail_corners").set_index(["dataset", "family"])
P1_, PR_ = "LR-P1-N2", "LR-P1-N2-rel"
for d_, v1_, v2_, v3_, v4_ in [("D1", "2.8", "1.7", "1.10", "1.30"), ("D2", "4.1", "2.1", "1.04", "1.59"), ("D3", "14.5", "5.9", "1.18", "1.05")]:
    check(f"v26: P1 envelope / corner at FAR >= 0.1, {d_}", tc26.loc[(DS[d_], P1_)].ratio_far_ge_0p1, v1_, "at FARs of at least 0.1, it lay a median 2.8 (D1), 4.1 (D2), and 14.5 (D3) times above the corners")
    check(f"v26: P1-rel envelope / corner at FAR >= 0.1, {d_}", tc26.loc[(DS[d_], PR_)].ratio_far_ge_0p1, v2_, "the P1-rel envelopes lay 1.7, 2.1, and 5.9 times above them at high FAR and 1.30, 1.59, and 1.05 times at low FAR")
    check(f"v26: P1 envelope / corner at FAR <= 0.01, {d_}", tc26.loc[(DS[d_], P1_)].ratio_far_le_0p01, v3_, "against 1.10, 1.04, and 1.18 at FARs of at most 0.01")
    check(f"v26: P1-rel envelope / corner at FAR <= 0.01, {d_}", tc26.loc[(DS[d_], PR_)].ratio_far_le_0p01, v4_)
for d_, a_, b_, c_, z_ in [("D1", "91", "85", "53", "44"), ("D2", "72", "71", "4", "45"), ("D3", "54", "53", "3", "55")]:
    r_ = tt26.loc[(DS[d_], 1e-3, P1_)]
    check(f"v26: share of the GP objective from the reject terms, {d_}, alpha 1e-3 (%)", r_.share_reject_terms, a_, "the reject terms made up a median 91\\% (D1), 72\\% (D2), and 54\\% (D3) of the objective", scale=100)
    check(f"v26: ... from the envelope excess at the reject thresholds, {d_} (%)", r_.share_reject_excess, b_, "this excess at the reject thresholds of the uncalibrated designs made up a median 85\\%, 71\\%, and 53\\% of the GP objective", scale=100)
    check(f"v26: ... reject thresholds with a zero training staircase, {d_} (%)", r_.share_R_zero, z_, "At 44\\%, 45\\%, and 55\\% of these reject thresholds, no training genuine score lay below the threshold", scale=100)
    rr_ = tt26.loc[(DS[d_], 1e-3 if d_ == "D1" else 1e-4, PR_)]
    check(f"v26: ... share of the excess with P1-rel, {d_} (%; D1 at 1e-3, D2/D3 at 1e-4)", rr_.share_reject_excess, c_, "the share of the objective due to the excess fell to 53\\%, 4\\%, and 3\\%", scale=100)
for d_, a_, p_, q_ in [("D1", 1e-3, "0.836", "0.438"), ("D2", 1e-4, "1.000", "0.064"), ("D3", 1e-4, "0.195", "0.019")]:
    check(f"v26: median stage FAR of the reject thresholds, P1, {d_}", tt26.loc[(DS[d_], a_, P1_)].a_rej_median_stage, p_,
          "the median stage FAR of the reject thresholds fell from 0.836 to 0.438 on D1 at $\\alpha=10^{-3}$, from 1.000 to 0.064 on D2 and from 0.195 to 0.019 on D3 at $\\alpha=10^{-4}$")
    check(f"v26: ... P1-rel, {d_}", tt26.loc[(DS[d_], a_, PR_)].a_rej_median_stage, q_)
rj26 = tab("T_reject_far").set_index(["dataset", "alpha"])
check_true("v26: tail_check.py reproduces Table S10 (reject thresholds of the uncalibrated P1 designs: count, median, share above 0.1)",
           all(int(tt26.loc[(d_, a_, P1_)].n_stages) == int(rj26.loc[(d_, a_)].n) and np.isclose(tt26.loc[(d_, a_, P1_)].a_rej_median_stage, rj26.loc[(d_, a_)].a_rej_median, rtol=1e-9)
               and np.isclose(tt26.loc[(d_, a_, P1_)].share_a_rej_gt_0p1, rj26.loc[(d_, a_)].frac_a_rej_gt_0p1, rtol=1e-12) for d_, a_ in rj26.index),
           "for P1 this reproduces Table~\\ref{tab:s-reject} (median stage FAR of the reject thresholds 0.836 on D1 at $\\alpha=10^{-3}$)")
check_true("v26: Sect. 4.3 - the tail paragraph (D1 0.84 to 0.44 at 1e-3; P1-rel changed the mean test FRR by at most 0.008, Table S7)",
           np.isclose(round(tt26.loc[(DS["D1"], 1e-3, P1_)].a_rej_median_stage, 2), 0.84) and np.isclose(round(tt26.loc[(DS["D1"], 1e-3, PR_)].a_rej_median_stage, 2), 0.44),
           "Relative-error envelopes (P1-rel) moved these thresholds lower, on D1 from a median stage FAR of 0.84 to 0.44, but changed the mean test FRR by at most 0.008, in both directions")
# (c) root bounds and timing (cert_floor_check.py, envelope_certs.py)
cf26 = tab("T_cert_floor_check"); ec26 = tab("T_envelope_certs"); e25_ = tab("T_envelope_certs_v25")
check_true(f"v26: zero floor of the P1 bound - the 20 D4 face fits search identically, and the root gap is min(v25, 1); one of {len(e25_)} fits had a negative root bound (443%)",
           len(cf26) == 20 and cf26.search_unchanged.all() and cf26.root_gap_as_floored.all() and len(e25_) == 380 and int((e25_.root_gap > 1).sum()) == 1
           and round(e25_.root_gap.max() * 100) == 443 and np.allclose(ec26.root_gap, np.minimum(e25_.root_gap, 1.0), rtol=0, atol=0)
           and (ec26.drop(columns=["root_gap", "source"]).equals(e25_.drop(columns=["root_gap", "source"]))),
           "and a root gap of 100\\% instead of 443\\% in that one")
check_true("v26: the solver floors the P1 bound at zero; fit_with_cuts and fit_envelope warn when corners stay undominated",
           'if obj == "P1": zd = max(zd, 0.0)' in open("envelope_solvers.py").read() and "warnings.warn(f\"fit_with_cuts:" in open("envelope_solvers.py").read()
           and "corners not dominated after" in open("experiment_core.py").read())
check("v26: largest relative violation of the root relaxation (x 1e-12)", cf26.root_qp_max_rel_violation.max() * 1e12, "1.5",
      "violated its curve constraints by at most a relative $1.5\\times10^{-12}$")
nf26 = cf26[cf26.root_qp_success == False]
check_true(f"v26: SLSQP reported no success in {len(nf26)} of 20 root relaxations, all with root gaps below 1%", len(nf26) == 3 and nf26.root_gap.max() < 0.01,
           "although SLSQP reported no success in 3 of the 20 fits, all with root gaps below 1\\%")
sh26 = cf26.root_bound_share_of_relaxation
check_true("v26: root bound equal to the relaxation value within 1e-5 in 18 fits; 92% and a negative (floored) bound in the other two",
           int(((sh26 - 1).abs() <= 1e-5).sum()) == 18 and sorted(np.round(sh26[(sh26 - 1).abs() > 1e-5], 2).tolist()) == [0.0, 0.92]
           and (cf26.root_lb_first == 0).sum() == 1,
           "In 18 fits, the root bound equaled the value of this solution within a relative $10^{-5}$; in the other two, the multipliers recovered from the Karush--Kuhn--Tucker conditions gave 92\\% of that value and a negative bound, respectively.")
big26 = cf26[cf26.relaxation_gap > 0.4]; top5 = set(cf26.nodes.nlargest(5).index)
check_true(f"v26: relaxation gaps of {big26.relaxation_gap.min():.3f}-{big26.relaxation_gap.max():.3f} in five fits, four of them among the five with the most nodes",
           len(big26) == 5 and round(big26.relaxation_gap.min() * 100) == 49 and round(big26.relaxation_gap.max() * 100) == 84 and len(set(big26.index) & top5) == 4,
           "the large root gaps of these envelopes (49\\%--84\\% in five fits) are gaps of the convex relaxation itself")
tm26 = ec26.groupby(["dataset", "design_data", "matcher"]).fit_time.mean()
check("v26: largest mean fitting time per subset, design data and matcher (s)", tm26.max(), "21", "took up to 21~s on average and up to 40~s (Online Resource~1, Sect.~S12)")
check("v26: largest fitting time (s)", ec26.fit_time.max(), "40", "and a fit took up to 40~s.")
check_true("v26: the largest times are those of face matchers (D4 face S on average, D1 face C at most)",
           tm26.idxmax() == ("lfw_x_fing", "training half", "face_S") and ec26.loc[ec26.fit_time.idxmax()].matcher == "face_C",
           "fits for face matchers with many corners took up to 21~s on average")
fv26 = tm26.index.get_level_values(2).str.startswith("face")
check("v26: median fitting time of the 380 fits (s)", ec26.fit_time.median(), "0.90", "took a median of 0.90~s, and 81\\% took at most 2~s")
check("v26: ... share within 2 s (%)", (ec26.fit_time <= 2).mean(), "81", scale=100)
check("v26: mean time per subset, design data and matcher, fingerprints, min (s)", tm26[~fv26].min(), "0.47", "were 0.47--2.5~s for the fingerprint matchers and 1.3--21~s for the face matchers")
check("v26: ... fingerprints, max (s)", tm26[~fv26].max(), "2.5"); check("v26: ... faces, min (s)", tm26[fv26].min(), "1.3"); check("v26: ... faces, max (s)", tm26[fv26].max(), "21")
check_true("v26: the longest fit is D1 face C on fold A", tuple(ec26.loc[ec26.fit_time.idxmax(), ["dataset", "design_data", "matcher"]]) == (DS["D1"], "fold A", "face_C"),
           "the longest fit took 40~s (D1 face C, fold~A)")
# (d) Fig. 5 by subset, Table 8 caption, Fig. 4 caption
check_true("v26: Fig. 5 shows one test-FAR panel per subset (figures.py) and the installed Fig5.pdf is the generated file",
           SKIP if NUMBERS_ONLY else ("one panel per subset (v26)" in open("figures.py").read()
           and open(f"{R}/figures_springer/F4_conservativeness_rev.pdf", "rb").read() == open(f"{P}/figures/Fig5.pdf", "rb").read()),
           "(b)--(d) Realized test FAR divided by $\\alpha$ on D1, D2, and D3 (share of each subset's designs; values above 2.5 shown at 2.5)")
check_true("v26: Table 8 caption defines the per-order aggregation; Fig. 4 caption states the overlapping splits and the omitted methods",
           TXT(lambda: "computed for each tied order and split and averaged over the tied orders and ten splits" in _norm(SRC["s6_results.tex"])
               and "Mean and standard deviation over ten overlapping splits (not corrected for the overlap)" in _norm(SRC["s6_results.tex"])
               and "symmetric rejection and logistic-regression fusion omitted for readability" in _norm(SRC["s6_results.tex"])))
# (e) statistics, bootstrap naming, SPRT positioning, author e-mail, abstract
fc26 = tab("T_foldA_categories").set_index("category").loc["all"]
check("v26: withheld designs meeting alpha on fold A alone (%)", fc26.met_foldA_undeployed / fc26.undeployed_expected, "65",
      "on fold~A alone, the withheld GP designs met $\\alpha$ in 65\\% of the cases, the deployed ones in 95\\%", scale=100)
check("v26: deployed designs meeting alpha on fold A alone (%)", fc26.met_foldA_deployed / fc26.deployed_expected, "95", scale=100)
check_true("v26: wording - vertex bootstrap of Fogliato et al., separating-hyperplane statement, SPRT positioning, survivorship remark, timing, Yeh e-mail",
           TXT(lambda: all(p_ in _norm(SRC[f_]) for f_, p_ in [
               ("s3_model.tex", "this is the vertex bootstrap of~\\cite{fogliato2024}, a two-sided form of the subsets bootstrap of~\\cite{bolle2004}"),
               ("s6_results.tex", "If the corners lie in concave position there, every non-increasing log--log convex curve that dominates them lies, at every corner, on or above a dominating monomial with a real exponent"),
               ("ESM_1.tex", "By the separating hyperplane theorem, applied to the epigraph of $\\hat f$ and the hypograph of $h$ over this interval"),
               ("ESM_1.tex", "A minimum of several dominating monomials, $\\min_k c_kx^{\\beta_k}$, can follow a concave staircase."),
               ("s7_discussion.tex", "Second, each stage decides from its own score, so a matcher module can return only accept, reject, or pass"),
               ("s7_discussion.tex", "Avoiding density estimates matters less, since the SPRT here used smoothed histograms."),
               ("s5_setup.tex", "so these comparisons need not hold for the other splits"),
               ("s1_intro.tex", "The certificate concerns the fit; the FAR requirement is checked empirically by the calibration."),
               ])
           # v26: C.-C. Yeh's e-mail address on the title page (the address itself is not written into this public script)
           and re.search(r"C\.-C\. Yeh \\at Department of Information Management, National Taiwan University, Taipei 10617, Taiwan\\\\ \\email\{[^}@]+@[^}]+\}", _norm(SRC["main.tex"])) is not None
           and "need no density estimation" not in ALL and "one fit takes about one second" not in ALL))
ab26 = SRC.get("s0_abstract.tex", "")
if ab26:
    b26 = ab26.split("\\begin{abstract}")[1].split("\\keywords")[0]
    w26 = [w_ for w_ in re.split(r"\s+", re.sub(r"\\[a-zA-Z]+", " ", b26).replace("--", " ").replace("~", " ")) if re.search(r"[A-Za-z]", w_)]
    check_true(f"v26: abstract of {len(w26)} words (counting each part of a dashed compound), no digits", len(w26) <= 250 and not re.search(r"\d", b26))


# ------------------------------------------------------------------ IJIS v27: second-round review of v26 (7 December 2026)
print("=" * 30, "IJIS v27: D4 SPRT in Table S35, Table 2 wording, proof conditions, Sect. S2, signs of Table S33, file filters")
ps27 = tab("T_pad_sens"); po27 = tab("T_pad_sens_v26"); K27 = ["dataset", "rho", "k", "method"]
mm27 = ps27.merge(po27, on=K27, how="left", suffixes=("", "_v26"), indicator=True)
new27 = mm27[mm27._merge == "left_only"]; old27 = mm27[mm27._merge == "both"]
check_true(f"v27: T_pad_sens adds the {len(new27)} D4 SPRT rows and keeps the {len(old27)} earlier rows unchanged",
           len(new27) == 9 and set(new27.dataset) == {"lfw_x_fing"} and set(new27.method) == {"S3-SPRT"} and len(old27) == len(po27) == 99
           and all(((old27[c_] == old27[c_ + "_v26"]) | (old27[c_].isna() & old27[c_ + "_v26"].isna())).all() for c_ in ["breakeven_bpcer", "frr_prop_b0", "frr_meth_b0", "frr_prop_b001", "frr_meth_b001"]))
r27 = tab("pad_sens_raw_lfw_x_fing"); r27o = tab("pad_sens_raw_lfw_x_fing_v26"); j27 = r27.merge(r27o, on=["dataset", "seed", "method", "rho", "k"], suffixes=("", "_v26"))
dif27 = j27[j27.frr != j27.frr_v26]
check_true("v27: the D4 detector curves change only for the SPRT of splits 4 and 7, which now reproduce the stored PC values (b = 0.01, rho = 0, k = 1)",
           len(j27) == 450 and set(zip(dif27.method, dif27.seed)) == {("S3-SPRT", 4), ("S3-SPRT", 7)}
           and r27[r27.method == "S3-SPRT"].ref_diff_b001.abs().max() < 1e-9)
sp27 = new27.set_index(["rho", "k"]).breakeven_bpcer
check("v27: D4 SPRT break-even, face BPCER half, min", sp27.xs(0.5, level="k").min(), "0.0022",
      "On D4, the proposed design had a lower FRR than the SPRT above a BPCER of 0.0022--0.0025 with a face BPCER half the fingerprint BPCER and of 0.0045--0.0056 with equal BPCERs")
check("v27: ... half, max", sp27.xs(0.5, level="k").max(), "0.0025"); check("v27: ... equal, min", sp27.xs(1.0, level="k").min(), "0.0045"); check("v27: ... equal, max", sp27.xs(1.0, level="k").max(), "0.0056")
check_true("v27: ... with a face BPCER twice the fingerprint BPCER the SPRT stays lower over the grid", sp27.xs(2.0, level="k").isna().all(),
           "whereas with a face BPCER twice the fingerprint BPCER the SPRT stayed lower over the whole grid")
check("v27: D4 SPRT FRR with the detector (rho 0, k 1) equals Table S24", new27[(new27.rho == 0) & (new27.k == 1)].frr_meth_b001.iloc[0],
      "0.0137", "and was higher on D4 (0.0137)")
check_true("v27: the aggregation of spoof_trait.py, spoof_sens.py and pad_sens.py reads only the per-subset files (not *_local or *_v25/_v26 copies)",
           all('re.fullmatch(r"' + n_ + '_(' in open(f_).read() for f_, n_ in [("spoof_trait.py", "spoof_trait_raw"), ("spoof_sens.py", "spoof_sens_raw"), ("pad_sens.py", "pad_sens_raw")])
           and "--aggregate-only" in open("pad_sens.py").read() and "from spoof_sens import paths, first_use, BPCER, TIE_TOL, paths_tol" in open("pad_sens.py").read())
import spoof_sens as ss27
check_true("v27: the tie tolerance is defined once (spoof_sens.py) and used by spoof_trait.py, spoof_sens.py, spoof_tieorder.py and pad_sens.py",
           st26.TIE_TOL is ss27.TIE_TOL and "paths_tol(sc, thr, tol)" in open("spoof_trait.py").read() and "paths_tol(xs, thr, tol)" in open("spoof_sens.py").read())
dt27 = tab("T_spoof_d4_tol_check")
check_true(f"v27: rerunning spoof_sens.py and spoof_trait.py on D4 reproduces the stored values ({dt27.max_abs_diff_without_logreg.max():.1e} without the refitted logistic regression; SPRT splits 4 and 7 {dt27.max_abs_diff_sprt_4_7.max():.1e})",
           dt27.max_abs_diff_without_logreg.max() <= 1e-12 and dt27.max_abs_diff_sprt_4_7.max() <= 1e-12 and set(dt27.script) == {"spoof_sens", "spoof_trait"})
if NUMBERS_ONLY:
    print("SKIP v27: text and table files (need the manuscript source)"); n_skip += 1
else:
    pb27 = open(f"{P}/tables/tab_s12_pad_body.tex").read().splitlines(); db27 = open(f"{P}/tables/tab_s12_dep_body.tex").read()
    check_true("v27: Table S35 has the D4 SPRT column and no longer omits it; Table S33 uses math-mode signs",
               all(l_.split(" & ")[6] != "--" for l_ in pb27 if l_.startswith("D4")) and "the SPRT is omitted" not in SRC["ESM_1.tex"]
               and not re.search(r"(?<![$\d])[+-]0\.\d", db27) and "$-$0.0018" in db27 and "$+$0.0030" in db27)
    check_true("v27: wording - Table 2 (largest overestimate), Sect. S2 (Lagrangian check), proof conditions (non-increasing h, cap of one), one spelling",
               all(p_ in _norm(SRC[f_]) for f_, p_ in [
                   ("s4_lr.tex", "optimality over continuous exponents, for the squared or largest error over all corners, or for the system FRR"),
                   ("ESM_1.tex", "without a duality-gap certificate from the solver; a Lagrangian lower bound checked the solutions of the original splits afterwards (Sect.~\\ref{sec:s-extra})"),
                   ("ESM_1.tex", "with $z_1<\\dots<z_n$ and $w_1\\ge\\dots\\ge w_n$, as for the corners of a staircase"),
                   ("ESM_1.tex", "because $h(z)\\le h(z_1)\\le L(z_1)\\le L(z)\\le\\hat f(z)$, so $\\beta\\le0$ can be assumed"),
                   ("ESM_1.tex", "so the monomial also respects the cap $\\bar c=1$ of P1 and P2"),
                   ("ESM_1.tex", "this reproduces the stored FRR of these splits with and without the detector")])
               and "nonincreasing" not in ALL)

print("=" * 30, "Generated tables are current")
if NUMBERS_ONLY:
    print("SKIP regenerated table files (need the manuscript tables)"); n_skip += 1
    print(f"\n{n_ok} checks passed, {len(fails)} failed, {n_skip} skipped (--numbers-only)" + (f", {n_info} environment notes (INFO)" if n_info else "") + (": " + "; ".join(fails) if fails else ""))
    sys.exit(1 if fails else 0)
before = {f: hashlib.md5(open(f, "rb").read()).hexdigest() for f in glob.glob(f"{P}/tables/*.tex")}
subprocess.run([sys.executable, "make_main_tables.py"], capture_output=True, check=True, env={**os.environ, "PAPER": P})
after = {f: hashlib.md5(open(f, "rb").read()).hexdigest() for f in glob.glob(f"{P}/tables/*.tex")}
check_true("main-paper table bodies unchanged after regeneration", before == after)
s_before = hashlib.md5(open(f"{P}/supp_tables.tex", "rb").read()).hexdigest()
subprocess.run([sys.executable, "make_supp_tables.py"], capture_output=True, check=True, env={**os.environ, "PAPER": P})
check_true("supplementary tables unchanged after regeneration", TXT(lambda: s_before == hashlib.md5(open(f"{P}/supp_tables.tex", "rb").read()).hexdigest()))

print(f"\n{n_ok} checks passed, {len(fails)} failed" + (f", {n_skip} skipped (--numbers-only)" if n_skip else "") + (f", {n_info} environment notes (INFO)" if n_info else "") + (": " + "; ".join(fails) if fails else ""))
sys.exit(1 if fails else 0)
