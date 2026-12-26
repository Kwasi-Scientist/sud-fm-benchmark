# ADR-003: Donor-Level Nested CV, Pooling, Small-Sample Calibration, and Reproducibility Tolerances

- **Status:** Accepted (Gate 2 Frozen 2026-12-26 with PubMed Refinements)
- **Owner:** Kwasi Osae-Kwapong

## Context
Multi-donor snRNA-seq datasets contain thousands of correlated nuclei per donor (`donor_id`). Naive nucleus-level splitting causes severe pseudoreplication leakage, and small donor sample sizes (`N = 14–73`) induce optimistic CV bias and calibration overfitting if high-DOF calibrators or sparse fixed-width ECE bins are used.

## Decision
1. **Strict Donor-Level Nested CV:** Outer `5-fold StratifiedGroupKFold(groups=donor_id)` stratified by `condition × sex` (stepping to `4-fold` when `n_donors < 15`), with inner `3-fold StratifiedGroupKFold` on `train_donors` only for L2 penalty `C ∈ {0.001, 0.01, 0.1, 1.0, 10.0}` and calibration fitting. All unsupervised transforms (HVGs, PCA, `scVI` + scArches query projection) fit strictly on `train_donors`.
2. **Donor Pooling:** Mean pooling of L2-normalized nucleus embeddings per `(donor_id, cell_class)` (`≥ 10` nuclei) is primary; `10% trimmed mean` and `attention MIL` are Stage 07 sensitivity checks.
3. **Small-Sample Calibration (Refinement 2):** Use **Temperature scaling** (1 DOF, primary) and **Platt scaling** (2 DOF, secondary) instead of isotonic regression. Report **Brier score, NLL, calibration slope/intercept**, and **`M = 5` equal-frequency (quantile) ECE** as primary calibration metrics.
4. **Exact Permutation & Bootstrap Inference (Refinement 3):** Compute permutation p-values strictly via Phipson & Smyth $p = (b + 1)/(B + 1)$ (`B = 200` for CI/null calibration; `B = 1,000` for real-cohort BH-FDR tests) and `1,000` donor-stratified bootstrap resamples for 95% CIs.
5. **Reproducibility Envelope:** CPU golden tests enforce `rtol = 1e-4`; Colab T4 `fp16` 3-seed runs enforce embedding cosine similarity `≥ 0.995` and `ΔAUROC ≤ 0.01`.
