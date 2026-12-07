# Code package: Lagrangian relaxation for the FAR–FRR upper-bound curve in serial multimodal biometric authentication

Reproduces every number, table and figure of the manuscript "Lagrangian Relaxation for Optimizing the FAR–FRR Upper-Bound Curve in
Serial Multimodal Biometric Authentication" (titled "Grid-Certified Corner-Dominating FAR–FRR Envelopes for Serial Multibiometric
Threshold Design via Lagrangian Relaxation-Based Branch-and-Bound" up to release v1.3.1 and "Grid-Certified Posynomial …" up to v1.1.0;
the repository keeps its name) (Springer version for the International
Journal of Information Security, `../paper_ijis`, main text `main.tex`, Online Resource 1 `ESM_1.tex`) and of its
supplementary material, and of an earlier IEEE-format draft of the same work (`../paper`). All reported values come from CSV files written by these scripts; every table CSV carries a
`source` column naming its inputs, and `verify_numbers.py` recomputes the numbers quoted in the text.

The manuscript has not been submitted to a journal before. The labels v02-v17 in this file and in code comments are internal
drafts of the manuscript; "review", "revision" and "round" refer to the authors' own pre-submission checks of these drafts,
not to journal peer review.

## Environment
- Python 3.11 (tested 3.11.15), numpy 2.4.4, scipy 1.17.1, pandas 3.0.2, scikit-learn 1.8.0, matplotlib 3.10.9.
- No commercial solver: quadratic programs and GPs (log space) by SciPy SLSQP, linear and mixed-integer linear programs by
  HiGHS through `scipy.optimize.linprog` / `scipy.optimize.milp`, non-negative least squares by `scipy.optimize.nnls`.
- Hardware used: 2 vCPU, 7.8 GB RAM (Linux). Timing experiments (E2, E2v2, E2miqp, E7, E7v2) ran on one core with no other job.
- IJIS v02: splits 12–29 of D2/D3 and splits 2–9 of D4 ran on a 24-core PC (Windows, Python 3.12.5, same numpy/scipy/
  scikit-learn versions, pandas 2.3.3) with `run_local2.py`; see `results/E3fresh_provenance.csv`.

## Data
NIST Biometric Scores Set Release 1 (BSSR1), free download from NIST
(https://www.nist.gov/itl/iad/btg/nist-biometric-scores-set-bssr1). The raw score files are not redistributed.
```
python prepare_bssr1.py <bssr1_root> ../data/processed chunk <subset> <matcher> <row_start> <row_stop>   # repeat per chunk
python prepare_bssr1.py <bssr1_root> ../data/processed combine <subset>
```
Subsets: `fing_x_face` (D1: 517 subjects, face C/G + left/right index), `fing_x_fing` (D2: 6000 subjects, two index
fingers), `face_x_face` (D3: 6000 probes x 3000 enrollees, two face matchers). Scores are similarities (accept iff s >= t);
BSSR1 failure scores (-1) are kept as the lowest score. The scripts look for `bssr1_<subset>.npz` in `$BSSR1_DIR`, else
`../data`, else `../data/processed`. SHA-256 of the processed files used for the paper:
```
25d2b08f196301fd9d9584012838a5b4da9d228e2f74631edf4ecb1c4ed50fe9  bssr1_fing_x_face.npz
27936c42f43f9b012922d2f3e8f846b741b902844aedaa831c78a02824dea928  bssr1_fing_x_fing.npz
42bd6ca98015fd9e831e26469317be82b16e00156be00e7c6e56695b43919817  bssr1_face_x_face.npz
```

## One-command reproduction
```
bash run_all.sh [NPROC]     # default NPROC=2; resumable (finished outputs are skipped)
```
Order: E1+E3 (`jobs_main.txt`), E3-cal (`jobs_cal.txt`), ablations/sensitivity/SPRT (`jobs_abl.txt`), E3b
(`jobs_cal2.txt`), timing E2+E7 (`jobs_time.txt`) and E2v2+E7v2 (`jobs_time2.txt`) on one core, then the analysis,
table, figure and verification scripts listed in `run_all.sh`. Outputs: `../results/<experiment>/*.csv`,
`../results/tables/*.csv`, `../results/figures/*.pdf`, `../paper/tables/*.tex`, `../paper/supp_tables.tex`.
Wall-clock on the hardware above: roughly one day in total (E3b and the 600-s-limit timing runs dominate).

## Experiments and where they appear (numbering of the IJIS manuscript and Online Resource 1)
Section numbers in this table follow the six-section layout of v20 (see "IJIS v20" below for the mapping from the earlier
numbering, which the version notes of v02-v19 further down still use).
| Experiment | Script | Output | Paper |
|---|---|---|---|
| Test of the constant-product model FAR x FRR = C (all subjects and training halves) | `hyp_product_check.py` | `T_hyp_product.csv` | Sect. 4.2, Table 4, Table S29 |
| E1 envelope fitting, E3 uncalibrated designs | `run_main.py` | `results/E1`, `results/E3` | Sect. 4.2, Tables S3, S6, S8 |
| E3-cal pair-level Clopper–Pearson calibration | `run_cal.py` | `results/E3cal` | Fig. 4, Table S4 |
| E3b subject-bootstrap calibration, all baselines | `run_cal2.py` | `results/E3b` | Table 6, Figs. 3–4, Sects. 4.4–4.7 |
| E2 solver comparison (subgradient LR, enumeration, DE) | `run_e2.py` | `results/E2` | Table 5 |
| E2v2 exact-dual LR-BB and MILP on the same fitting sets | `run_e2v2.py` | `results/E2v2` | Table 5, Sect. 4.3, Table S1 |
| E7 scalability (subgradient LR-BB, enumeration) | `run_e7.py` | `results/E7` | Fig. S2, Table S9 |
| E7v2 scalability (exact-dual LR-BB, MILP) | `run_e7v2.py` | `results/E7v2` | Fig. S2, Sect. S10 |
| Ablations, sensitivity, SPRT (preliminary implementation) | `run_main.py` options, `run_sprt.py` | `results/E3`, `results/S3` | Sect. 4.5, Sect. S11, Table S11 |
| Independent exact reference (all exponent pairs, N = 2) | `reference_exact.py` | `results/E2ref` | Table 5, Sect. 4.3 |
| Refit of the system envelopes by the exact-dual LR-BB | `refit_check.py` | `results/E1xd` | Sect. 4.1.3, Table S14 |
| E3b LR-BB rows with the refitted envelopes | `run_cal2_xd.py` | `results/E3b` (earlier rows kept in `results/E3b_round1`) | Table 6, Figs. 3–4 |
| E8 stage-budget designs (GP vs. SPRT) | `run_cost.py` | `results/E8` | Sect. 4.7, Sect. S9, Table S31 |
| Spoof analysis per matcher | `spoof_rev.py` | `T_rev_spoof.csv` | Sect. 4.7 (per-algorithm values) |
| Spoof analysis per trait | `spoof_trait.py` | `T_rev_spoof_trait.csv`, `T_rev_cost_spoof_trait.csv` | Tables 8 and S31 |
| Held-out calibration under three deployment rules | `deploy_rules.py` | `T_deploy_rules.csv` | Sect. 4.5, Sect. S7, Table S30 |
| Calibration diagnostic | `calib_diag.py` | `T_rev_calib_diag.csv` | Sect. 4.5, Table S2 |
| Continuous monomial / convexified support | `check_monoc_weights.py` | `T_rev_monoc.csv` | Sect. 4.3 |

Solver corrections made during development: the coefficient subproblem (`solve_alpha`) now works on columns
scaled to a maximum of one, the exact-dual LR-BB bounds every leaf by the exact dual with singleton exponent sets, ranks
incumbent candidates by their contribution, and prunes a P2 node whose linear program is infeasible under the cutoff bounds.
The results of the preliminary implementation in E2/E7 (subgradient LR-BB, enumeration) are kept unchanged and compared
with the independent reference. `rerun_milp_e7.py` belongs to an earlier fix and is not needed for a fresh run;
`envelope_solvers.py` before these corrections is kept in `dev/envelope_solvers_before_round2.py`. `dev/` holds
diagnostics used during development (not needed for the paper) and `dev/verify_numbers_v1.py`, the number check of an
earlier manuscript version.

## Modules
| File | Content |
|---|---|
| `data.py` | data location, subject-disjoint splits, empirical ROC, operating staircase, corner points, log-FAR thinning |
| `reference_exact.py` | independent exact solution of every exponent pair (2-D QP in closed form, scaled LP) |
| `envelope_solvers.py` | coefficient QP/LP, subgradient LR and LR-BB of the earlier work, **exact (convexified) Lagrangian dual**, **exact-dual LR-BB** (`fit_exact_dual`), P2 MILP (`fit_milp_p2`), baselines (hyperbola, monomial, enumeration, NLS, differential evolution, max-monomial) |
| `serial_design.py` | GP serial dual-threshold model, threshold recovery, joint simulation, calibration (Clopper–Pearson stage margins, subject-level bootstrap of the joint FAR), serial rules (Marcialis, symmetric rejection, direct search incl. coordinate descent, SPRT) and parallel fusion (sum, LLR, logistic regression) |
| `experiment_core.py` | constraint-generation fitting, design/evaluation helpers |
| `analyze_rev.py` | order selection by training FRR with tie averaging, corrected resampled t-test (Nadeau–Bengio), Holm within the primary family |
| `conservativeness_rev.py`, `decomposition_rev.py`, `reject_far_check.py` | FAR compliance / prediction coverage, per-design error decomposition, reject-threshold location |
| `analyze.py`, `analyze_all.py`, `dataset_stats.py`, `prop1_check.py`, `ablation_compare.py` | first-version tables still used by the paper |
| `make_main_tables.py`, `make_supp_tables.py` | LaTeX table bodies generated directly from the CSV files |
| `figures.py` | all figures (`python figures.py all`), vector PDF, fonts >= 8 pt |
| `verify_numbers.py` | recomputes every number quoted in the manuscript and checks that generated tables are current |
| `analyze_cost_benefit.py` | selected designs against the best single matcher (same calibration and at matched FAR) and paired FRR differences with a presentation-attack detector, from stored results (IJIS v19) |
| `prepare_bssr1.py` | BSSR1 parser |
| `launch.sh`, `run_all.sh`, `jobs_*.txt` | job runner and job lists |

## Seeds
Subject splits use `numpy.random.default_rng(seed)`, seeds 0–9 (E2/E2v2: 0–4; E7/E7v2: 0; sensitivity, training fraction
and N-ablation: 0–4). Differential evolution and NLS multistart use the split seed; the subject bootstrap uses seed
1000 + split seed with B = 300 replicates; the spoof analysis draws genuine scores with seed 7 + split seed.

## License and archiving
MIT license. Public repository: https://github.com/EdSun3941/grid-certified-serial-biometrics (the manuscript
sources `../paper` and `../paper_ijis` are not part of the public repository).

## Springer (IJIS) version
The IJIS manuscript uses the same experiments. Additional or format-specific steps (all in `run_all.sh`):
- `spoof_trait.py`: presentation-attack exposure per trait (a face artifact replaces both face scores, because face
  matchers C and G compare the same image); writes `T_rev_spoof_trait.csv` (Table 8) and `T_rev_cost_spoof_trait.csv`
  (spoof column of Table S31).
- `PAPER=../paper_ijis python3 make_main_tables.py` / `make_supp_tables.py`: table bodies with superscript-letter
  footnotes, the spoof table in the main text (the stage-cap table is Table S31 of Online Resource 1), and Online Resource
  tables S1-S30 in the order of `supp_tables.tex`.
- `FIGSTYLE=springer python3 figures.py all`: figures at 84 mm / 174 mm width with sans-serif lettering, copied to
  `../paper_ijis/figures/Fig3-Fig5`, `FigS1` and `FigS2` (Figs. 1 and 2 are the TikZ drawings `../paper_ijis/figsrc/Fig1_system3d.tex` and `Fig2_flowchart.tex`, compiled with pdflatex; until v22 the Matplotlib figures were Figs. 2-4);
  EPS versions are produced with `pdftops -eps -level3`.
- `make_springer_refs.py`: `../paper_ijis/references.tex` (numbered in order of first citation, full journal titles,
  DOI links) from `../paper_ijis/refs.bib`.
- `PAPER=../paper_ijis python3 verify_numbers.py`: the same number checks against the IJIS text, plus checks of the
  claims added in the IJIS revision, the abstract length and keyword count, and the cross-references into Online Resource 1.

## IJIS v02 (retitled revision): additional analyses
| Analysis | Script | Output | Paper |
|---|---|---|---|
| MIQP reference for P1 by outer approximation (HiGHS), N = 2 and 3; exact-dual LR-BB with N = 3 | `miqp_oa.py`, `run_e2v2.py` (`jobs_miqp.txt`) | `results/E2miqp`, `results/E2v2/*_N3.csv` | Table 4, Sect. 6.2 |
| Matched-FAR comparison (final threshold re-set on the test half; oracle) | `matched_far.py` | `T_rev_matchedfar*.csv` | Sect. 6.3, Table S15 |
| Matched FAR on the new splits and D4 (each split on the machine that computed it) | `matched_far.py --fresh --part cloud/local/combine` (`--part all` on one machine) | `T_fresh_matchedfar*.csv` | Sect. 6.3, Table S18 |
| D4: LFW faces (YuNet + SFace, OpenCV 4.13) paired with BSSR1 D2 fingers (chimeric, 1680 subjects) | `build_lfw_chimeric.py` | `data/lfw_x_fing.npz`, `data/lfw_x_fing_build.json` | Sect. 5.1, Table 3 |
| New splits 10–29 of D1–D3 and splits 0–9 of D4, bootstrap and held-out calibration (`calib` = `boot` / `xfit`) | `run_fresh.py` (`jobs_fresh.txt`, `jobs_d4.txt`) | `results/E3fresh` | Sects. 6.3–6.4, Tables 5–6, S16–S17, Fig. 4(d) |
| Analysis of the new splits and D4 | `analyze_fresh.py` | `T_fresh_selected/system/stats/compliance.csv` | Tables 5–6, S16–S17 |
| Hyperbola constants of the D4 matchers | `d4_hyp_constants.py` | `T_d4_hyp_constants.csv` | Sect. 6.3 |
| Runs on a second machine; comparison of overlapping splits | `run_local2.py`, `merge_local.py`, `compare_runs.py` | `results/E3fresh_provenance.csv` | Sect. 5.4 |

D4 inputs (not redistributed): `lfw.tgz` (SHA-256 055f7d9c632d7370e6fb4afc7468d40f970c34a80d4c6f50ffec63f5a8d536c0, as
published with scikit-learn), `face_detection_yunet_2023mar.onnx` and `face_recognition_sface_2021dec.onnx` from the
OpenCV model zoo (their SHA-256 values are logged in `data/lfw_x_fing_build.json`). Extract LFW to `../data/lfw_src/lfw`,
put the two model files in `../data/lfw_src`, and run `python build_lfw_chimeric.py ../data/lfw_src`.

Additional seeds: the held-out calibration splits the training subjects with seed 5000 + split; the fold-A bootstrap uses seed
3000 + split and the fold-B bootstrap 4000 + split; D4 pairs LFW identities with D2 subjects using seeds 20260930 (subject
choice) and 20260931 (pairing); the per-trait spoof analysis draws genuine comparisons with seed 2026 + split.

Cross-platform note: of the seven splits computed on both machines, six agreed exactly in all error rates; in one D1 split
3 of 1484 designs differed in training FRR and impostor stages (a first-stage reject threshold at a GP reject rate of
numerically one fell just above the lowest score on one machine and just below it on the other), with identical test
FRR and FAR. The cloud results are used for the overlapping splits (rule fixed before the comparison). For the same reason the
matched-FAR analysis of the new splits is run per split on the machine that computed the designs: the SPRT thresholds are
cumulative log-likelihood-ratio values, and last-bit differences flip exact ties of the integer fingerprint scores.

## IJIS v04: MLP fusion baseline (secondary comparison)
| Analysis | Script | Output | Paper |
|---|---|---|---|
| Parallel fusion by a multilayer perceptron (2 x 16 ReLU units, Adam, L2 1e-4, at most 300 epochs; logit as fused score; same bootstrap threshold as all methods) | `run_mlp.py` (`jobs_mlp.txt`; on a multi-core PC `run_local_mlp.py`) | `results/E3mlp` | Sects. 5.3, 6.3, Table S19 |
| Comparison with the proposed design, logistic-regression and LLR fusion (corrected resampled t-test, unadjusted; outside the primary Holm family) | `analyze_mlp.py` | `T_mlp_system.csv`, `T_mlp_stats.csv` | Sect. 6.3, Table S19 |

The MLP uses the split seed as `random_state` and for the impostor subsample (at most 200000 impostor comparisons with all
genuine comparisons, class-balanced sample weights, as for logistic regression). Calibrations: `boot` for all splits,
`xfit` (held-out, fold split seed 5000 + split, fold-B bootstrap seed 4000 + split) for the new splits and D4.
All 100 MLP jobs ran on the 24-core PC.

## IJIS v05 corrections (mathematical and data review)
- `envelope_solvers.py`: when the search is interrupted, the reported lower bound is the minimum of (1 - eps) U and the
  bounds of the open nodes and leaves (Prop. 5); complete runs are unchanged. No reported result was affected (no
  interrupted run had a bound between (1 - eps) U and U).
- `run_fresh.py` / `analyze_fresh.py`: parallel fusion acquires every modality, so its stages per claim equal the number
  of matchers; files written before this fix record one stage, which `analyze_fresh.py` corrects on loading (only the
  stage columns of `T_fresh_selected.csv` and `T_fresh_system.csv` change; Table 3).
- `figures.py`: the training staircase in Fig. 2 and Fig. S1 is drawn with level y_k ending at its corner x_(k+1)
  (`where="pre"`); the envelopes and all numbers are unchanged.
- `make_supp_tables.py`, `make_springer_refs.py`: Table S7 confidence limits to four decimals, Table S3 column "Sum",
  Springer basic reference style (no final period, no "?." , dated online document).
- `results/E3fresh_pc_overlap/`: the PC copies of the seven splits computed on both machines (the cloud copies in
  `results/E3fresh` are used; comparison in `results/E3fresh_provenance.csv`).

## IJIS v08: changes after the review of 2026-10-09 (release v1.1.0)
Table and section numbers in this file follow the v08 manuscript (new Tables 1 and 2; Sect. 6.5 is the controlled
simulation; Online Resource 1 Sect. S4 describes the simulation and Sect. S5 the reproducibility details).

| Change or analysis | Script | Output | Paper |
|---|---|---|---|
| Held-out calibration: the order of every method is now fixed on fold A (smallest fold-A FRR after the fold-A calibration, ties averaged) before fold B is used; if fold B cannot calibrate that design, no design is deployed in the split and no other order is tried. Previously, orders that failed on fold B were dropped before the selection. The runs are unchanged; only the analysis changed | `analyze_fresh.py` (`select`), `make_main_tables.py`, `make_supp_tables.py`, `analyze_mlp.py` | `T_fresh_selected.csv` (columns `n_tied`, `n_deployed`, `p_deploy`), `T_fresh_system.csv`, `T_fresh_stats.csv` (paired over splits in which both designs were deployed), `T_fresh_compliance.csv` (`n_deployed`, `n_met`) | Sects. 5.2, 6.3–6.4, Table 6, Tables S17, S19 |
| D4 candidate sets: face only, face + one finger, three matchers, all orders | `analyze_d4_subsets.py` | `T_d4_subsets.csv` | Sect. 6.3, Table S20 |
| Calibration sensitivity with order re-selection: B = 1000, bootstrap seeds 7000 + split and 8000 + split, and no step-(i) Clopper–Pearson floor for the GP designs; Proposition 1 checked at every deployed stage threshold | `calib_sensitivity_all.py` (`jobs_sensall.txt`), `analyze_sens.py` | `results/E3sensall`, `T_sens_system.csv`, `T_sens_stats.csv`, `T_sens_summary.csv`, `T_sens_lemma.csv` | Sects. 3.5, 6.4, Table S21 |
| Controlled simulation with known population error rates (bootstrap and held-out calibration; correlation 0–0.8) | `sim_controlled.py` (`jobs_sim.txt`; on a multi-core PC `run_local_sim.py`), `analyze_sim.py` | `results/E9sim`, `T_sim.csv` | Sect. 6.5, Online Resource 1 Sect. S4, Table S22 |
| `verify_numbers.py --numbers-only` | `verify_numbers.py` | -- | recomputes every number of the article and compares it with the value written into the script (the checklist), without the manuscript source |

`calib_sensitivity_all.py` reuses the stage thresholds of the decision-level rules from `results/E3b` for the designs that
are feasible there (identical to recomputing them; checked on D1 split 0) and recomputes the others. The simulation ran on
the 24-core PC (Windows, Python 3.12.5), the sensitivity analysis on the 2-vCPU Linux machine, so that its paper variant
reproduces `results/E3b` exactly. `dev/calib_sensitivity.py` is an earlier version restricted to the selected orders.

## IJIS v09: additional analyses (release v1.2.0)
Table and section numbers follow the v09 manuscript (Online Resource 1 Tables S23 and S24 are new).

| Analysis | Script | Output | Paper |
|---|---|---|---|
| Fold-A-only control of the held-out calibration: the fold-A designs of `run_fresh.py` (same fold split and seeds) deployed with their fold-A calibration, fold B unused; checks that every fold-A design reproduces the xfit arm of `results/E3fresh`, and compares the bootstrap, fold-A-only and held-out calibrations | `run_foldA.py` (`jobs_foldA.txt`; on a multi-core PC `run_local_foldA.py`), `analyze_foldA.py` | `results/E3foldA`, `E3foldA_provenance.csv`, `T_foldA_repro.csv`, `T_foldA_selected.csv`, `T_foldA_system.csv`, `T_foldA_paired.csv`, `T_foldA_methods.csv` | Sects. 5.2, 6.4, 7, Table S23 |
| Presentation-attack sensitivity: attack strength (score interpolation), scores shifted above the genuine distribution, PAD at every trait acquisition (APCER 0.2 / 0.05, BPCER 0.01), FRR with PAD and trait acquisitions per claim; lambda = 1 reproduces Table 8 | `spoof_sens.py` | `spoof_sens_raw_*.csv`, `T_spoof_sens.csv` | Sect. 6.6, Table S24 |

The control arm ran D1 and D4 on the 2-vCPU Linux machine and D2 and D3 on the 24-core PC; split 12 of D2 was run on
both machines and gave identical rates (`results/E3foldA_cloud_overlap`). Two of the 15,050 feasible fold-A designs (D1,
splits 17 and 27) differ from the original xfit runs by one genuine comparison of fold A; in the one setting where this
changes the tied best orders, `analyze_foldA.py` deploys the orders fixed in the xfit arm.

D4 spoof analyses (Table 8 D4 row, Table S24 D4 rows): the thresholds of D4 splits 2-9 were computed on the 24-core PC.
The SPRT re-estimates its log-likelihood ratios when a design is evaluated, and their last bits differ between the PC
and the Linux machine, which flipped a few test scores lying exactly at an SPRT threshold in splits 4 and 7 (SPRT test
FRR 0.0016 instead of 0.0011 on D4 at alpha = 1e-3). `spoof_trait.py lfw_x_fing` and `spoof_sens.py lfw_x_fing` were
therefore also run on the PC; `merge_d4_spoof.py` keeps the PC rows of splits 2-9 (all other rows are identical on the
two machines), keeps the local files as `*_local.csv`, writes `results/D4_spoof_provenance.csv`, and re-aggregates
`T_rev_spoof_trait.csv` and `T_spoof_sens.csv`. This corrects the D4 SPRT entry of Table 8 (0.956 / 0.587 in v08,
now 0.981 / 0.596); the evaluated test FRR now equals that of `results/E3fresh` for every method and split.

## IJIS v12: estimand of the held-out calibration and the fold-A-only control (release v1.3.0)
Changes after the second-round review of the v11 manuscript (items R1, R2, and the minor items). Table numbers follow the
v12 manuscript; Online Resource 1 Tables S25 and S26 are new.

* Tie-break (R1). All counts and means are expectations over a uniform random tie-break among the orders with the best
  training (or fold-A) FRR, drawn independently for every method and split before fold B is used. With the held-out
  calibration, a split j with m_j tied orders of which d_j can be calibrated on fold B deploys a design with probability
  p_j = d_j / m_j (`p_deploy` in `T_fresh_selected.csv`). Means over the deployed designs (test FRR, FAR, FAR / alpha,
  stages) are now the deployment-conditional means sum_j p_j r_j / sum_j p_j, where r_j is the mean over the deployable tied
  orders (`analyze_fresh.py`, `analyze_foldA.py`, `analyze_mlp.py`). Up to v1.2.0, every split with p_j > 0 had equal
  weight; deployment and compliance counts were already p-weighted and do not change. Only D1 and D4 have 0 < p_j < 1;
  their held-out FRRs change by -8.5 % to +10.4 %.
* Paired tests of the held-out calibration (Tables S17 and S19): conditional on both designs being deployed, with
  independent tie-breaks for the two methods, so split j has the weight w_j = p_j p'_j and the per-split difference is that
  of the means over the deployable tied orders. `corrected_t_w` in `analyze_rev.py` applies the Nadeau-Bengio correction
  with the effective number of splits K = (sum w)^2 / sum w^2 and K - 1 degrees of freedom; with all weights one it equals
  `corrected_t`. No Holm decision changed (checked in `verify_numbers.py` by recomputing the earlier unweighted tests).
* `analyze_foldA.py` (R2) adds `T_foldA_category_splits.csv` and `T_foldA_categories.csv` (Table S25 a: the 190
  combinations of the proposed design by the outcome of the held-out calibration, every / some / no tied order deployed,
  with the fold-A-only results of the withheld designs) and `T_foldA_pairdiff.csv` (Table S25 b: held-out minus
  fold-A-only test FAR / alpha and FRR of the deployed designs, weighted corrected resampled t per subset and requirement).
* `tiebreak_sens.py` (new, about 3 min): a single random tie-break per method and split instead of the expectation,
  1000 draws (`numpy.random.default_rng(9000 + draw)`); `T_tiebreak_summary.csv` (deployment, compliance, FRR and
  FAR / alpha of the proposed design) and `T_tiebreak_decisions.csv` (Holm decisions of the held-out comparisons against
  the expectation-based ones; a comparison with fewer than five jointly deployed splits is not tested in that draw).
* `analyze_sim.py` adds `frac_reps` and `xfit_frac_reps`, the replicates whose outcome is fractional because tied orders
  are averaged (13 and 38 of 3000). The Wilson interval is computed from the summed outcomes; for outcomes in [0, 1] the
  variance is at most p (1 - p), so the fractional outcomes do not make the interval narrower than for Bernoulli outcomes,
  but the Wilson interval itself is approximate and can undercover for shares near one (corrected wording in the v14 package).
* `verify_numbers.py`: new checks for all numbers and statements of this revision. The check of the HiGHS and SciPy
  versions now distinguishes the paper from the running environment: the versions stated in the paper are checked in the
  text, and a different running environment is printed as INFO and not counted as a failure.

Release v1.3.1 changes only `CITATION.cff` (author order of the preferred citation), the README files, and the
manuscript-text checks of `verify_numbers.py` (revised author list and affiliation; the commit-placeholder check no longer
matches `\@@input`).

## IJIS v14: uncertainty of the held-out FRR cost, exact tie-break analysis, certificates (release v1.4.0; part of the submission package until that release is public)
Changes after a simulated review of the v13 manuscript. Table numbers follow the v14 manuscript; Online Resource 1
Tables S27 and S28 are new. No experiment was rerun and no earlier value changed (two summary tables gained columns); the new
tables are computed from the stored per-split results (and, for S28, from envelopes fitted again with the released code).

* `analyze_foldA.py` adds `T_foldA_cost.csv` (Table S27): on the splits in which the held-out calibration deploys a design
  (p_j > 0), weighted by p_j, the test FRR of the bootstrap design on the whole training half, of the fold-A-only versions
  of the deployed tied orders, and of the held-out designs, with the weighted corrected resampled t interval of the three
  paired differences (held-out - bootstrap = (held-out - fold-A-only) + (fold-A-only - bootstrap) in every split).
* `tiebreak_sens.py` adds the possible ranges of the deployment and compliance counts over all tie-breaks
  (`deployed_possible_min/max`, `met_possible_min/max` in `T_tiebreak_summary.csv`) and `T_tiebreak_exact.csv`: the exact
  probability that each held-out comparison can be tested with a single tie-break (Poisson-binomial over the splits), and on
  D2 and D3 the exact distribution of its Holm decision by enumeration of all distinct tie outcomes. On D3 at alpha = 1e-4
  the comparisons with sum fusion and the SPRT are significant with probability 0.50 and 0.75 (Monte Carlo 0.52, 0.77).
* `analyze_fresh.py` adds `p_holm_global` to `T_fresh_stats.csv`: Holm correction across all 82 tested primary comparisons
  of one calibration (new splits of D1-D3 and D4), the sensitivity analysis already reported for the original splits.
* `envelope_certs.py` (new, about 1 h on two cores): fits the proposed envelopes of the new splits and D4 again (whole
  training half and fold A), records `complete`, `gap`, `root_gap`, `nodes`, `open_leaves`, and `dominates_all`, and checks
  that the single-stage designs reproduce the stored thresholds and error rates (`T_envelope_certs.csv`, Table S28; run per
  subset, then `python envelope_certs.py --merge`). 376 of 380 envelopes are certified within 1e-4; in four, one to four
  leaves remain open and the final gap is 0.02 %-0.16 %; all dominate every training corner and reproduce the stored designs.
* `make_main_tables.py` and `make_supp_tables.py`: Table 5 row "Matcher invocations per genuine claim"; Table 6 with
  one-decimal counts and conditional and per-split compliance; captions of S16, S17, S19, S22, S23, S25 and S26 revised;
  new Tables S27 and S28. `make_springer_refs.py`: five new references.
* `verify_numbers.py`: new checks for all numbers and statements of this revision.
* Pre-submission check (manuscript v15): typographic minus signs in Tables 4, 7 and S6 (`make_main_tables.py`,
  `make_supp_tables.py`), the count of splits meeting alpha in partly feasible HYP cells of Table 5, column headers
  "Designs" and "Fits" instead of n in Tables S5, S6 and S14, n_s for the simulated subjects in Table S22, revised captions of
  S25 and S26, and the corresponding checks in `verify_numbers.py`. No number changed.
* Pre-submission review (manuscript v16, 11 November 2026): `analyze_sim.py` adds `xfit_frac_outcome_reps` to
  `T_sim.csv` (held-out replicates with a fractional deployment or compliance share: 42, of which 38 have a fractional
  deployment probability); no other value of a result file changed. `make_supp_tables.py`: note c of Table S15 defined,
  caption of Table S16, count in the caption of Table S22. `make_springer_refs.py` / `refs.bib`: the code record is cited by
  the Zenodo DOI of release v1.3.1 (10.5281/zenodo.23284170). `verify_numbers.py`: checks of the added statements (root
  statistics of the 380 envelope searches from `T_envelope_certs.csv`, LLR fusion on the new D1 splits, the Wilson interval of
  the lowest simulation share, the grids of the symmetric-rejection and direct-search baselines, the LLR-fusion definition,
  the threshold placement of `thr_for_far`) and of the wording of the manuscript, which no longer refers to an earlier
  submission.

## IJIS v17: continuation of the constant-product GP design (release v1.4.0; part of the submission package until that release is public)
The manuscript was retitled and repositioned as the continuation of the GP design with a constant-product model FAR x FRR = C
(Lin et al., IEEE Trans. Dependable Secure Comput. 23(1), 2026, doi 10.1109/TDSC.2025.3620382), which named a quantitative
validation of that model on large data sets as future work. No experiment was rerun and no earlier value changed. Table and
figure numbers in this section are those of the v17 manuscript (main Tables 1-9, Figs. 1-4; Online Resource 1 Tables S1-S31,
Figs. S1-S2, Sects. S1-S11).

* `hyp_product_check.py` (new; NumPy only): for every matcher, on all subjects and on the ten training halves of seeds 0-9,
  the squared EER, the largest corner product and the largest product at the sampled operating points, the product a*R(a)
  at a = 1e-1 ... 1e-4, the ratio of the largest to the smallest corner product for FARs in [1e-4, 1e-1], the least-squares
  slope of log10 R(a) on log10 a over that range, and the factor by which the hyperbola C/a overstates R(a)
  (`T_hyp_product.csv`; Table 4 and Table S29). It can be run per subset where the score file is stored
  (`--ds ... --data ... --out part.csv`, then `--merge part_*.csv`). The largest corner products of the training halves equal
  the constants of the hyperbolas fitted by the envelope pipeline (`results/E1`, `T_d4_hyp_constants.csv`), which
  `verify_numbers.py` checks.
* `deploy_rules.py` (new): the held-out calibration of the proposed design under three deployment rules, from the stored
  `results/E3fresh` runs: the rule of the paper (order fixed on fold A, no other order tried), fold B breaking ties among the
  best fold-A orders, and the best fold-A order that fold B can calibrate (fallback; this is the order selection as first
  implemented, see IJIS v08) (`T_deploy_rules.csv`; Table S30).
* `make_main_tables.py`: body of Table 4 (`tab_product_body.tex`). `make_supp_tables.py`: Tables S29 and S30, and the main-table
  numbers quoted in captions (Tables 6, 7 and 9). The stage-budget table is now Table S31 of Online Resource 1 (its body files
  `tab_cost_body.tex` and `tab_cost_orders.tex` are unchanged), and the scalability figure is Fig. S2.
* `make_springer_refs.py` / `refs.bib`: twelve references added (75 in total).
* `run_all.sh`: the two new scripts; figure files `Fig1`-`Fig4`, `FigS1`, `FigS2`.
* `verify_numbers.py`: phrases updated to the v17 text (secondary analyses now in Online Resource 1, Sects. S6-S11); new checks
  of the constant-product test (including its recomputation from the processed scores when they are present), of the comparison
  with the constant-product design, of the three deployment rules (recomputed from the stored runs), and of every table,
  section, proposition, equation and figure number that the paper and Online Resource 1 quote from each other.

## IJIS v18: main text shortened to 20 pages (release v1.4.0; part of the submission package until that release is public)
No analysis, result file or number changed. Secondary detail of the main text moved to Online Resource 1 (Sects. S1, S2, S4 and
S11), the table of the per-design decomposition is now only Table S6, and the ablations are reported in Sect. 6.4. The manuscript
has main Tables 1-8 (Table 8 is the presentation-attack stress test) and Figs. 1-4; Online Resource 1 is unchanged in its
numbering (Tables S1-S31, Figs. S1-S2, Sects. S1-S11). `make_supp_tables.py`, `run_all.sh` and this file quote the new table
number; `verify_numbers.py` checks the moved statements where they now stand and that the main text ends on page 20.
`tab_decomp_body.tex` is still generated but no longer used by the manuscript.

## IJIS v19: verified advantages brought forward (release v1.4.0; part of the submission package until that release is public)
No experiment was rerun and no earlier number changed. The manuscript now states three advantages that the stored results
support, each with its limit, and three descriptive summaries were added after all other results were known:

- `analyze_cost_benefit.py` (a) compares the selected proposed design with the proposed design restricted to single-stage
  orders, i.e. the best single matcher designed, calibrated and selected in the same way (`T_single_matcher.csv`; Sect. 6.3,
  Table S32): lower test FRR in every split of every setting (80 + 160 + 30), by 89%-93% (D1), 41%-50% (D2), 8%-25% (D3) and
  67%-85% (D4), with 1.02-1.30 matcher invocations per genuine claim.
- (c) The same comparison at matched FAR (`T_single_matched.csv`), because the single-matcher designs realize a lower test FAR:
  lower in every split in which the matched FAR can be reached (239 of 240 on D1-D3), by 89%-93%, 42%-50% and 5%-24%;
  not significant on D3 at alpha = 1e-4 of the original splits. The single-matcher rows read the processed scores:
  `python analyze_cost_benefit.py --matched-rows <subset> [--data <npz>] [--results <folder>] [--out <csv>] [--seeds lo-hi]`
  (NumPy and pandas only), then `python analyze_cost_benefit.py --merge-matched`. Every stored single-stage design must
  reproduce its stored test rates. For the article, D1, D3 and D4 were evaluated on the two-CPU machine and D2 on the computer
  that stores the D2 scores; the D2 rows were then checked against the stored designs (180 of 180 identical).
- (b) Paired differences of the test FRR with a presentation-attack detector at every acquisition (BPCER 0.01), from the
  per-split rows of `spoof_sens.py` (`T_pad_frr.csv`; Sect. 6.6, Online Resource 1, Sect. S11): with the detector the proposed
  design has a lower mean FRR than every parallel fusion rule on D1, D2 and D4 (in 9 or 10 of 10 splits), not on D3.

Text: abstract, Introduction, Discussion and Conclusion lead with these results and keep the limits (SPRT and parallel fusion
7%-13% better at alpha <= 1e-3; bootstrap calibration below its target; FRR prediction informative on D2 only). To stay within
20 pages, secondary detail that Online Resource 1 already held was shortened in Sects. 4.1, 5.2, 6.1-6.6 and 7, the column of the
mixed-integer formulation was removed from Table 1 (the comparison remains in Sect. 6.2), and the step rule of the subgradient
method moved to Sect. S11. Online Resource 1 has Tables S1-S32. `make_main_tables.py` writes `tab_single_body.tex` (Table S32);
`verify_numbers.py` has a block "IJIS v19" (recomputation of the three tables from the per-split files, of the matched-FAR rows
from the processed scores where they are available, and every new figure of the text); four groups of its checks read the
processed data and are skipped when the data are absent.

## IJIS v20: six-section layout, abstract without figures, 54 references (release v1.4.0; part of the submission package until that release is public)
No experiment was rerun, and no result file or reported number changed. The manuscript was reorganized into six sections
(Introduction, Literature review, Method, Experiments, Discussion, Conclusion); tables, figures, equations and propositions
keep their numbers. The file names of `paper_ijis/sections/` are unchanged: `s3_model.tex` and `s4_lr.tex` form Sect. 3,
`s5_setup.tex` is Sect. 4.1, `s6_results.tex` is Sects. 4.2-4.7, and `s7_discussion.tex` holds Sects. 5 and 6.

| Until v19 | From v20 |
|---|---|
| 3.1-3.5 System model | 3.1-3.5 (Method) |
| 4 Lagrangian relaxation; 4.1-4.4 | 3.6; 3.6.1-3.6.4 |
| 4.5 Scope of the guarantees | 3.7 |
| 5.1-5.4 Experimental setup | 4.1.1-4.1.4 |
| 6.1-6.6 Results | 4.2-4.7 |
| 7 Discussion, 8 Conclusion | 5, 6 |

The version notes of v02-v19 in this file keep the section numbers of the manuscript version they describe; the table
"Experiments and where they appear" and the labels of `verify_numbers.py` use the new numbers. `make_supp_tables.py` and
Online Resource 1 quote the new numbers.

Other changes of the text: the abstract states the contributions and advantages without figures (the figures stand in the
Introduction, Sect. 4 and the Conclusion); the end matter was shortened to one sentence on Online Resource 1 and six
statements, as in the journal's guidelines and published articles; the reference list was reduced from 75 to 54 entries
(`refcheck/ref_check_ijis_v20_selection.csv` lists every entry of v19 with its Crossref citation count of 11 November 2026 and
the decision), with three added articles of the International Journal of Information Security.

`verify_numbers.py` has a block "IJIS v20": every qualitative claim of the abstract is checked on the result tables (ratio of
the corner products, feasibility of the constant-product design, invocations, the comparisons with the best single matcher,
the constant-product design, the zero-FAR/zero-FRR rule, the SPRT and parallel fusion, the stress test), together with the
section numbers, the references of Online Resource 1 to sections of the paper, the order and number of the references, and
the statements of the end matter. Full run: 952 checks; `--numbers-only`: 866 checks, 58 skipped.

## IJIS v21: reference list of 60 entries (release v1.4.0; part of the submission package until that release is public)
No experiment was rerun, and no result file or reported number changed. Four references removed in v20 were restored (Jiang et
al. 2024, Rastogi et al. 2026, Fogliato et al. 2024, and the article of the authors' group on security resource allocation), and
two further articles of the authors' group that use Lagrangian relaxation were added (IEEE Transactions on Network and Service
Management 2025; IEEE Access 2019). The list has 60 entries, 13 of them from 2022 or later;
`refcheck/ref_check_ijis_v21_selection.csv` replaces the v20 table as the current record (80 rows: decision, number in the
list, Crossref citation count of 11 November 2026, reason). `make_springer_refs.py` knows the two new journal names.

`verify_numbers.py` has a block "IJIS v21" (places of the restored citations, bibliographic data of the three articles of the
group, number and years of the entries). Full run: 955 checks; `--numbers-only`: 866 checks, 59 skipped.

## IJIS v22: authors' text in Sects. 1-3, Sects. 4-6 rewritten (release v1.4.0; part of the submission package until that release is public)
No experiment was rerun, and no result file or reported number changed. The abstract and Sects. 1-3 carry the authors' rewritten
text; Sects. 4-6 were rewritten so that each subsection states its main result first, and the limits are given as statements of
fact. The main text no longer recounts how the analysis developed: the record of these decisions (revision of the calibration
after the results on the original splits, what was fixed before the new splits were run, and the seven later changes) stands in
Online Resource 1, Sect. S11, to which Sect. 4.1.2 refers. Section numbers, tables, figures and the reference list (60 entries)
are unchanged, except that two references exchanged their numbers because of the order of first citation.

`verify_numbers.py` follows the new wording and has a block "IJIS v22" (statements introduced by the rewrite; absence of the
analysis history in the main text and its presence in Online Resource 1; limits kept in Sect. 4). Full run: 966 checks;
`--numbers-only`: see the log in `results/logs`. Sentence checks fail when the text is reworded further; number checks should not.

## IJIS v23: text rewritten in plain wording, new Figs. 1 and 2 (release v1.4.0; part of the submission package until that release is public)
No experiment was rerun, and no result file or reported number changed. The whole main text (abstract and Sects. 1-6) was
rewritten in plain wording. The Introduction now asks four questions (Q1-Q4) and lists four contributions, one for each
question, and the Discussion answers the questions in the same order. Two figures are new: Fig. 1 is a three-dimensional
schematic of a serial dual-threshold system together with the operating staircase, its corner points and the upper-bound curve
(`paper_ijis/figsrc/Fig1_system3d.tex`), and Fig. 2 is a flowchart of the design procedure (`paper_ijis/figsrc/Fig2_flowchart.tex`).
Both are TikZ sources compiled with pdfLaTeX; they use opaque colours only, so that the EPS copies stay vector graphics. The former
Figs. 2-4 are now Figs. 3-5. Sects. 3.6.1-3.6.4 became run-in paragraphs of Sect. 3.6; the description of the machines moved to
Online Resource 1, Sect. S5; the overview sentence at the start of Sect. 4 and the last row of Table 1 were removed to keep the
main text within 20 pages. The statement on the use of generative AI (Sect. 4.1.4) now says that the model wrote and ran the
experiment code and drafted and edited the text, and that the authors reviewed the code and the text and verified the numbers.

`verify_numbers.py` follows the new wording and has a block "IJIS v23": code constants quoted in the flowchart (120 FAR bins,
30 corners per round), figure files, sizes and lettering, the section, equation and proposition numbers printed in the
flowchart, figure numbers, the four questions and their answers, and a list of words that the text avoids. Full run: 978 checks;
`--numbers-only`: see the log in `results/logs`. Sentence checks fail when the text is reworded further; number checks should not.

## IJIS v24: Figs. 1 and 2 redrawn (release v1.4.0; part of the submission package until that release is public)
No experiment was rerun, and no result file, reported number or sentence of the text changed. The two TikZ drawings were
redrawn so that nothing touches the border of a figure, a box or a neighbouring element. Each source now declares its own
bounding box (174.0 mm wide, with a white margin of at least 2.3 mm on every side). In Fig. 1 the score panels are higher
and the stages further apart, so that the threshold labels clear the densities, and panel (b) keeps its axes away from the
panel title and the right border. In Fig. 2 the four parts have header bars instead of background lanes and end on a common
bottom line, the box texts no longer reach the box borders, and the branch-and-bound loop shows the step in which the leaves
(one exponent per term) update the incumbent value, as described in Sect. 3.6 of the paper.

`verify_numbers.py` follows the new lettering of the flowchart and has a block "IJIS v24": bounding boxes and identity of the
installed PDF files with the compiled sources, the geometry of the schematic in Fig. 1b (the drawn envelope lies above every
corner point; the dashed curve lies above every sampled point and below some corner points), the correspondence of the
branch-and-bound steps with Sect. 3.6, and the measured white margins of both figures (needs `pdftoppm` and Pillow; reported
as INFO otherwise). Full run: 982 checks; `--numbers-only`: see the log in `results/logs`.

## IJIS v25: analyses for the pre-submission review of 2026-12-05 (release v1.4.0; part of the submission package until that release is public)
No design was rerun. The new scripts evaluate the stored designs and thresholds; their results are Sect. S12 and Tables S33-S35 of
Online Resource 1 and the MIQP-OA series of Fig. S2. They ran on the same type of two-CPU machine with Python 3.13.18, NumPy 2.5.3,
SciPy 1.18.1 (HiGHS 1.12.0), scikit-learn 1.9.1 and pandas 3.0.5, and they reproduce every stored rate they use, except for the
refitted logistic regression of `pad_sens.py` (at most 0.0003 per split on D2; the solver of the newer SciPy ends elsewhere).

- `misspec_check.py`: joint training FRR of the selected designs versus their FRR under the product of the per-matcher training
  distributions (the model behind the GP objective), for the proposed design, the direct search and the Marcialis rule; proposed
  minus direct search per split; `--check-only` evaluates the deployment check of the FRR prediction (training FRR above the
  calibrated prediction) on the original splits (`T_misspec*.csv`, `T_misspec_check.csv`, Table S33).
- `spoof_mechanism.py`: stage FARs at the accept and reject thresholds of the decision-level serial designs selected on D1 at
  alpha = 1e-3, and the share of impostor claims reaching each stage (`T_spoof_mechanism*.csv`, Table S34).
- `pad_sens.py`: break-even BPCER of the detector analysis of Sect. 4.7 for face detectors with k = 0.5, 1, 2 times the fingerprint
  BPCER and for detector errors that depend on the score (Gaussian copula, rho = 0, 0.5, 0.8); exact expectation over the detector
  decisions (`pad_sens_raw_*.csv`, `T_pad_sens.csv`, Table S35). Check: rho = 0, k = 1, BPCER 0.01 reproduces `spoof_sens.py`.
- `gp_cert.py`: Lagrangian lower bound (KKT multipliers, L-BFGS-B with a convexity bound on the inner minimum) for all 1520 GPs of
  the proposed designs on the original splits (`T_gp_cert*.csv`).
- `run_e7_miqp.py`: MIQP-OA (`miqp_oa.py`) on the instances of the scalability study, each run directly after a rerun of the
  exact-dual LR-BB (`results/E7miqp`); `figures.py` adds it to Fig. S2.
- `make_s12_tables.py`: bodies of Tables S33-S35.

The D2 score file was converted again from the BSSR1 archive with `prepare_bssr1.py` for these analyses. `np.savez` stores time
stamps, so its SHA-256 differs from the one in `data/README.md`; its fingerprint scores equal those embedded in `lfw_x_fing.npz` for
all 1680 D4 subjects, and every stored D2 rate was reproduced (checked by `verify_numbers.py`).

`verify_numbers.py` follows the revised wording (the three references on other applications of Lagrangian relaxation were removed;
57 references) and has a block "IJIS v25" for the new analyses and statements. Full run: 1053 checks; `--numbers-only`: 941 checks.

## IJIS v26: deep-audit review of 2026-12-07 (release v1.4.0; part of the submission package until that release is public)
No reported design was changed. The scripts ran on the same two-CPU machine and software as the v25 scripts.

- Attack exposure over tied orders. `spoof_trait.py` and `spoof_sens.py` averaged each trait's acceptance over the tied orders that
  acquire the trait and then took the largest / mean over the traits. They now take the largest / mean over the traits of each
  tied order and average over the tied orders, which is the expected exposure of the deployed design when one tied order is drawn.
  `spoof_tieorder.py` recomputes the per-order, per-trait rates of every serial method, split and subset with several tied orders
  (`spoof_order_raw_<subset>.csv`), checks that the old aggregation reproduces the stored per-split values to 1e-12, and rewrites
  `spoof_sens_raw_*`, `spoof_trait_raw_*`, `T_spoof_sens.csv` and `T_rev_spoof_trait.csv` (v25 versions kept as `*_v25.csv`;
  `T_spoof_tieorder_check.csv` lists old and new values). For the SPRT of D4 splits 4 and 7, whose stored values were computed on
  the PC, a cumulative LLR within a relative 1e-9 of a bound is counted as on the bound (`TIE_TOL`); this reproduces all stored
  values of these splits (the SPRT accept bound lies on a plateau of the histogram LLR). `spoof_sens_fix_check.py` runs the
  corrected `spoof_sens.py` on D1 (`T_spoof_sens_fix_check.csv`: at most 4.4e-16 apart, 0.0017 for the refitted logistic regression).
- `tail_check.py`: the uncalibrated GP re-solved with the stored P1 and P1-rel envelopes of `results/E1`; envelope / staircase ratios
  at high and low FAR, share of the GP objective due to the envelope excess at the reject thresholds, location of the reject
  thresholds (`T_tail.csv`, `T_tail_rows.csv`, `T_tail_stages.csv`, `T_tail_corners.csv`; P1 reproduces `T_reject_far.csv`).
- `envelope_solvers.py`: the P1 bound is floored at 0 (a sum of squares; pruning needs a bound of at least (1 - eps) U > 0, so only
  bounds reported below zero change), the SLSQP status, largest relative constraint violation and value of the root relaxation are
  reported (`root_qp_*`), and `fit_with_cuts` warns when its rounds run out with undominated corners (`experiment_core.fit_envelope`,
  which the experiments use, records `dominates_all` and now also warns). `cert_floor_check.py` fits the 20 D4 face envelopes of
  `envelope_certs.py` again: same nodes, gaps, completeness and open leaves; the one negative root bound (443%) becomes 100%.
  `T_envelope_certs.csv` holds the root gaps with this floor (min(v25 value, 1)); the v25 file is `T_envelope_certs_v25.csv`.
- `figures.py`: Fig. 5 shows the test FAR / alpha per subset (panels b-d) instead of pooling D1-D3 with D1 making up 80% of the
  designs.

`verify_numbers.py` has a block "IJIS v26". Full run: 1117 checks; `--numbers-only`: 1001 checks (68 skipped).

## IJIS v27: second-round review of 2026-12-07 (release v1.4.0)
- `pad_sens.py`: the SPRT of D4 splits 4 and 7 uses the tie tolerance of `spoof_tieorder.py` and reproduces the stored PC values,
  so `T_pad_sens.csv` and Table S35 now include the D4 SPRT (9 rows added; the 99 earlier rows are unchanged). The v26 files are
  kept as `T_pad_sens_v26.csv` and `pad_sens_raw_lfw_x_fing_v26.csv`; `--aggregate-only` recomputes the table from the raw files.
- `spoof_trait.py`, `spoof_sens.py`, `pad_sens.py`: the final aggregation reads only the per-subset raw files, so the
  `*_local.csv`, `*_v25.csv` and `*_v26.csv` copies kept for the record are not counted twice when the scripts are rerun.
- `make_s12_tables.py`: math-mode signs in Table S33; the D4 SPRT column of Table S35.
- The tie tolerance (`TIE_TOL`, `paths_tol`) is now defined in `spoof_sens.py` and used by `spoof_trait.py`, `spoof_sens.py`,
  `spoof_tieorder.py` and `pad_sens.py`, so a rerun on this machine gives the PC values of the D4 SPRT without merging.
  `spoof_d4_tol_check.py` reruns both spoof scripts on D4 (`T_spoof_d4_tol_check.csv`): every stored value is reproduced to
  2.2e-16, except the logistic regression, which is refitted in the later software environment (up to 0.043 for a single
  trait, 0.0042 for the mean over the traits).

`verify_numbers.py` has a block "IJIS v27". Full run: 1130 checks; `--numbers-only`: 1012 checks (69 skipped).

