# ADR-001: Region-Matched DLPFC/PFC Cohorts, HIV-Negative Guards, and CUD Contingency

- **Status:** Accepted (Gate 1 Closed 2026-12-23; Gate 2 Frozen 2026-12-26)
- **Owner:** Kwasi Osae-Kwapong

## Context
Comparing substance use disorders (AUD, OUD, CUD) across mismatched brain regions (e.g., cortical DLPFC excitatory neurons vs. striatal D1/D2 medium spiny neurons) conflates brain-region identity with substance-specific dysregulation. Additionally, SCORCH human cohorts frequently include HIV-positive and dual-diagnosis (`OUD+HIV+`) donors, where HIV-driven microglial/astrocytic activation can confound SUD signatures.

## Decision
1. **Primary Region-Matched Cortical Benchmark (Option 2):** Restrict all primary cross-substance benchmarks to open-access human post-mortem DLPFC/PFC snRNA-seq:
   - **AUD Anchor:** Warden et al. DLPFC (`GSE247416`, `PMC12667600`, 36 AUD + 37 Ctrl) + external cortical check Brenner et al. PFC (`GSE141552`, `PMC7206851`, 3 AUD + 4 Ctrl).
   - **OUD Primary:** UCSD SCORCH Forebrain Multiome (`U01DA053630_rana`, `PMC13001470`, live HTTP 200 verified on NeMO Archive) filtered strictly to `hiv_status == "negative"` PFC donors (7 OUD + 6–7 Ctrl).
   - **CUD Primary Candidate:** MIT SCORCH Multiome (`U01DA053631_kellis`, `nemo:col-d3vub1d`, 50 live HTTP 200 `BA9-FC` libraries) subject to open donor-level diagnosis and HIV metadata verification in Ticket T3.
   - **Cross-Study Shift Null:** PsychAD HBCC adult DLPFC controls (`CELLxGENE 84ce6837-548d-4a1f-919f-0bc0d9a3952f`).
2. **Hard Exclusion Guard:** `data_ingest.py` must reject or explicitly drop any `HIV+` or non-cortical donor and emit an auditable CSV (`outputs/qc/<cohort>_exclusion_audit.csv`). Missing metadata is never fabricated or inferred from filenames.
3. **Pre-Registered CUD Contingency:** If `U01DA053631_kellis` donor-level phenotype/HIV metadata is embargoed, primary cortical neuronal + glial benchmarks run on `AUD ↔ OUD` (DLPFC/PFC), and CUD caudate (`PMC11982542`, Zillich et al. 2025) is evaluated strictly in a separated **glial-only** out-of-region transfer appendix calibrated against a control-vs-control cross-region baseline.
