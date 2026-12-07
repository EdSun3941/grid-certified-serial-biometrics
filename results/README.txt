Per-split result CSVs of every experiment and the summary tables (tables/*.csv, each with a `source` column).
E1: envelope fitting (preliminary implementation, subgradient LR-BB)   E1xd: refit with the exact-dual LR-BB
E2/E7: solver comparison and scalability, preliminary implementation   E2v2/E7v2: exact-dual LR-BB and MILP (final, one core)
E2v2/*_N3.csv: exact-dual LR-BB with N = 3 (v02)   E2miqp: MIQP reference for P1 by outer approximation, N = 2 and 3 (v02)
E2ref: independent exact reference (all exponent pairs)    E3: uncalibrated designs   E3cal: Clopper-Pearson calibration
E3b: subject-bootstrap calibration (final; LR-BB rows with E1xd envelopes)   E3b_round1: E3b before the LR-BB update
E3fresh: v02 - new splits 10-29 of D1-D3 and splits 0-9 of D4, bootstrap (calib = boot) and held-out (calib = xfit)
         calibration; E3fresh_provenance.csv gives the machine of every file and the comparison of splits run on both
E3fresh_pc_overlap: v05 - the PC copies of the seven splits computed on both machines (cloud copies in E3fresh are used)
E8: stage-budget designs   S3: SPRT (preliminary implementation)
E3mlp: v04 - MLP parallel fusion (secondary baseline), D1-D3 splits 0-29 and D4 splits 0-9, calib = boot / xfit (Table S19)
tables/T_rev_spoof_trait.csv, tables/T_rev_cost_spoof_trait.csv, tables/*spoof_trait_raw_*.csv: per-trait spoof analysis (IJIS Tables 8-9)
tables/T_rev_matchedfar*.csv: matched FAR, original splits (Table S15); tables/T_fresh_matchedfar*.csv: new splits and D4 (Table S18)
tables/T_fresh_*.csv: analysis of E3fresh (Tables 5-6, S16-S17); tables/T_d4_hyp_constants.csv: hyperbola constants of D4
figures_springer/: figures at IJIS sizes (84 / 174 mm), copied to 02_overleaf/figures as Fig2-Fig5 and FigS1
data_logs/lfw_x_fing_build.json: build log of D4 (detections, model hashes, output hash); the D4 scores are not redistributed
logs/verify_numbers_ijis.log: IJIS manuscript v15, 729 checks, 0 failures; logs/verify_numbers_ijis_numbers_only.log: the same without the
     manuscript source (--numbers-only), 675 checks, 0 failures, 39 skipped; logs/verify_numbers.log: IEEE-format version, 217 checks, 0 failures.
logs/run_local2_progress.csv: jobs run on the 24-core PC (dataset, seed, return code, seconds, output written).
logs/run_local_mlp_progress.csv: the 100 MLP jobs run on the same PC; logs/analyze_mlp.log: output of analyze_mlp.py.
tables/T_mlp_system.csv, tables/T_mlp_stats.csv: analysis of E3mlp (Table S19, Sect. 6.3).
v05: tables/T_fresh_selected.csv and T_fresh_system.csv record the stage counts of parallel fusion as the number of matchers;
     figures_springer/F2_*.pdf redrawn with each staircase level ending at its corner point.
v08 (release v1.1.0 of the repository):
  tables/T_fresh_*.csv recomputed with the held-out order fixed on fold A (no reselection when fold B fails; columns n_tied,
     n_deployed, p_deploy in T_fresh_selected, n_deployed and n_met in T_fresh_system and T_fresh_compliance); T_mlp_stats.csv likewise.
  E3sensall: calibration sensitivity (B = 1000, bootstrap seeds 7000/8000 + split, no step-(i) floor), all orders of the
     primary methods on the original splits of D1-D3, plus lemma_*.csv (Proposition 1 at every calibrated GP stage threshold);
     tables/T_sens_*.csv (Table S21, Sect. 6.4). Computed on the 2-vCPU machine; its paper variant reproduces E3b exactly.
  E9sim: controlled simulation with known population error rates (Sect. 6.5, Online Resource 1 Sect. S4); tables/T_sim.csv (Table S22).
     Computed on the 24-core PC.
  tables/T_d4_subsets.csv: D4 face only, face + one finger, three matchers (Table S20).
v09 (release v1.2.0 of the repository):
  E3foldA: fold-A-only control of the held-out calibration (fold-A designs of run_fresh.py with their fold-A calibration,
     fold B unused), 70 files; E3foldA_provenance.csv: machine of every file (D1 and D4 on the 2-vCPU machine, D2 and D3 on
     the 24-core PC); E3foldA_cloud_overlap: the cloud copy of D2 split 12 (identical rates); logs/foldA_*.log, logs/foldA_pc/.
     tables/T_foldA_*.csv (Table S23, Sect. 6.4): reproduction check, selected designs, system summary, paired and pooled results.
  tables/T_spoof_sens.csv, tables/spoof_sens_raw_*.csv: attack strength, score shift and PAD (Table S24, Sect. 6.6); lambda = 1
     reproduces T_rev_spoof_trait.csv.
  D4_spoof_pc: spoof_trait.py and spoof_sens.py for D4 run on the PC that computed the D4 thresholds of splits 2-9;
     D4_spoof_provenance.csv: comparison with the local run (only the SPRT of splits 4 and 7 differed). The merged files replace
     tables/spoof_trait_raw_lfw_x_fing.csv and spoof_sens_raw_lfw_x_fing.csv (local versions kept as *_local.csv); this corrects
     the D4 SPRT entry of T_rev_spoof_trait.csv (Table 8) from 0.956 / 0.587 to 0.981 / 0.596.
v12 (release v1.3.0 of the repository, commit 838c572f32dc):
  tables/T_fresh_system.csv, T_fresh_compliance.csv, T_fresh_stats.csv, T_mlp_stats.csv, T_foldA_system.csv: means over the deployed
     held-out designs weighted by the deployment probability p_deploy of each split (deployment-conditional means); paired held-out
     tests weighted by the probability that both designs are deployed (column n_eff = effective number of splits). Only D1 and D4 change.
  tables/T_foldA_category_splits.csv, T_foldA_categories.csv, T_foldA_pairdiff.csv: fold-A-only control by the outcome of the held-out
     calibration (147 / 31 / 12 combinations) with paired FAR/alpha and FRR differences (Table S25).
  tables/T_tiebreak_summary.csv, T_tiebreak_decisions.csv: single random tie-break, 1000 draws (Table S26); logs/tiebreak_sens.log.
  tables/T_sim.csv: columns frac_reps and xfit_frac_reps (replicates with a fractional, tie-averaged outcome).
  logs/analyze_fresh.log, analyze_mlp.log, analyze_foldA.log: outputs of the reruns, which reproduce every table byte for byte.
  The experiment runs are unchanged.
v13 (release v1.3.1 of the repository, commit e867a99c316f): citation metadata and manuscript checks only; all results identical to v12.
v14 (additions of the v14 submission package; not yet a public release; the cited release remains v1.3.1):
  tables/T_foldA_cost.csv: FRR cost of the held-out calibration of the proposed design on the splits in which it deploys a design,
     weighted by p_deploy: bootstrap, fold-A-only and held-out test FRR and the three paired differences with weighted corrected
     resampled t intervals (Table S27); logs/analyze_foldA.log.
  tables/T_tiebreak_exact.csv: exact probability that each held-out comparison can be tested after a single tie-break, and on D2 and
     D3 the exact distribution of its Holm decision (enumeration of all tie outcomes); T_tiebreak_summary.csv gains the possible ranges
     of the deployment and compliance counts (Table S26); logs/tiebreak_sens.log.
  tables/T_fresh_stats.csv: new column p_holm_global (Holm correction across the 82 tested comparisons of each calibration);
     all other columns unchanged; logs/analyze_fresh.log.
  tables/T_envelope_certs.csv: certificate status of the proposed envelopes of the new splits and D4 (training half and fold A),
     fitted again with envelope_certs.py, and the check that they reproduce the stored single-stage designs (Table S28);
     logs/envelope_certs_d1.log ... _d4.log.
  No experiment was rerun; earlier result files changed only by the added columns noted above, and no earlier value changed.
v15 (pre-submission check of the manuscript text; not yet a public release; the cited release remains v1.3.1):
  No result file changed. make_main_tables.py and make_supp_tables.py changed only how the tables are printed
     (minus signs, column headings, captions, the number of splits for HYP on D2 at alpha = 1e-2 in Table 5); verify_numbers.py checks the revised wording; logs/verify_numbers*.log rerun
     on the v15 manuscript.
v25 (pre-submission review of 2026-12-05; no design rerun; Sect. S12 of Online Resource 1):
  E7miqp: MIQP-OA in the scalability study, each run after a same-session rerun of the exact-dual LR-BB (Fig. S2).
  tables/T_misspec_rows.csv, T_misspec.csv, T_misspec_pairs.csv, T_misspec_check.csv: dependence between the matchers (Table S33).
  tables/T_spoof_mechanism.csv, T_spoof_mechanism_rows.csv: thresholds of the D1 serial designs (Table S34).
  tables/pad_sens_raw_<subset>.csv, T_pad_sens.csv: detector model (Table S35).
  tables/T_gp_cert.csv, T_gp_cert_rows.csv: Lagrangian lower bounds of the GP solutions.
  logs/verify_ijis_v25.log: 1053 checks, 0 failures; logs/verify_ijis_v25_numbers_only.log: 941 checks, 0 failures, 65 skipped.
v26 (deep-audit review of 2026-12-07; no reported design changed; Sect. S12 of Online Resource 1):
  tables/spoof_order_raw_<subset>.csv, T_spoof_tieorder_check.csv: per-order trait exposure (spoof_tieorder.py); spoof_sens_raw_*, spoof_trait_raw_*,
     T_spoof_sens.csv and T_rev_spoof_trait.csv rewritten with the per-order aggregation (v25 versions kept as *_v25.csv). T_spoof_sens_fix_check.csv.
  tables/T_tail.csv, T_tail_rows.csv, T_tail_stages.csv, T_tail_corners.csv: envelope excess at the reject thresholds (tail_check.py).
  tables/T_cert_floor_check.csv: zero floor of the P1 bound (cert_floor_check.py); T_envelope_certs.csv root gaps floored (v25 file kept).
  logs/verify_ijis_v26.log, logs/verify_ijis_v26_numbers_only.log.
v27 (second-round review of 2026-12-07):
  tables/T_pad_sens.csv, pad_sens_raw_lfw_x_fing.csv: D4 SPRT added (pad_sens.py with the tie tolerance; v26 files kept as *_v26.csv).
  tables/T_spoof_d4_tol_check.csv: rerun of spoof_sens.py and spoof_trait.py on D4 with the tie tolerance (spoof_d4_tol_check.py).
  logs/verify_ijis_v27.log: 1130 checks, 0 failures; logs/verify_ijis_v27_numbers_only.log: 1012 checks, 0 failures, 69 skipped.

