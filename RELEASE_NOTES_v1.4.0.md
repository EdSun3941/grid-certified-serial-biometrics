# Release v1.4.0

Code and per-split results for the manuscript "Lagrangian Relaxation for Optimizing the FAR-FRR Upper-Bound Curve in Serial
Multimodal Biometric Authentication" (submitted to the International Journal of Information Security). The manuscript was
retitled; the repository keeps its name. No experiment was rerun. The aggregation of the simulated attack exposure over
tied orders was corrected (Table 8, Table S24; the earlier files are kept as `results/tables/*_v25.csv`), and the root gaps of
`T_envelope_certs.csv` are reported with the zero floor of the P1 bound (`T_envelope_certs_v25.csv` keeps the earlier values).
The detector analysis now includes the SPRT of D4 (Table S35; the v26 files are kept as `*_v26.csv`).

Added since v1.3.1 (details in `code/README.md`, sections "IJIS v14", "IJIS v17", "IJIS v19", "IJIS v20", "IJIS v21", "IJIS v22", "IJIS v23", "IJIS v24", "IJIS v25", "IJIS v26" and "IJIS v27"):

- `code/hyp_product_check.py`, `results/tables/T_hyp_product.csv`: test of the constant-product model FAR x FRR = C on all
  subjects and on the training halves (Table 4, Table S29).
- `code/deploy_rules.py`, `results/tables/T_deploy_rules.csv`: held-out calibration under three deployment rules (Table S30).
- `code/envelope_certs.py`, `results/tables/T_envelope_certs.csv`: certificate status of the envelopes of the new splits and D4
  (Table S28); additions to `tiebreak_sens.py`, `analyze_foldA.py`, `analyze_fresh.py`, and `analyze_sim.py`.
- `code/analyze_cost_benefit.py`, `results/tables/T_single_matcher.csv`, `T_single_matched.csv`, `T_single_matched_rows_<subset>.csv`,
  `T_pad_frr.csv`: selected designs against the best single matcher, with the same calibration and at matched FAR (Table S32),
  and paired differences of the FRR with a presentation-attack detector; computed from stored results.
- `code/misspec_check.py`, `spoof_mechanism.py`, `pad_sens.py`, `gp_cert.py`, `run_e7_miqp.py`, `make_s12_tables.py`, their result
  tables and `results/E7miqp`: analyses on the stored designs (Online Resource 1, Sect. S12, Tables S33-S35) and the MIQP-OA
  series of Fig. S2.
- `code/spoof_tieorder.py`, `spoof_sens_fix_check.py`, `tail_check.py`, `cert_floor_check.py` and their result tables: attack exposure
  per tied order (the corrected `spoof_trait.py` and `spoof_sens.py`), envelope excess at the reject thresholds, and the zero floor
  of the P1 bound in `envelope_solvers.py` (Online Resource 1, Sect. S12); Fig. 5 with one panel per subset.
- `code/spoof_d4_tol_check.py` and `results/tables/T_spoof_d4_tol_check.csv`: rerun of the attack analyses on D4 with the tie
  tolerance now defined in `spoof_sens.py`; `pad_sens.py --aggregate-only`; the aggregation of the attack and detector scripts reads
  only the per-subset files.
- `code/verify_numbers.py`: 1130 checks of the manuscript (1012 with `--numbers-only`, which needs no manuscript source); they
  follow the six-section layout of the manuscript (the mapping from the earlier section numbers is in `code/README.md`).
- `refcheck/ref_check_ijis_v21_selection.csv`: the reference list of the manuscript in v24 (60 entries; three were removed in v25) with the Crossref citation
  counts of 11 November 2026 and the entries removed since v19 (`ref_check_ijis_v20_selection.csv` is the earlier table).
- Table and figure generators for the renumbered manuscript (main Tables 1-8, Figs. 3-5; Online Resource 1 Tables S1-S35,
  Figs. S1-S2). Figs. 1 and 2 of the manuscript are TikZ drawings kept with the manuscript source.

Released on 7 December 2026 (`date-released` in `CITATION.cff`). After Zenodo has minted the DOI of this release, the manuscript
cites that DOI and the release commit (Code availability, the code reference, Online Resource 1, Sect. S5).
