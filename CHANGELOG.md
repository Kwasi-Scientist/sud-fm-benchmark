# Changelog & AI Contribution / Human Verification Log

All notable changes to `sud-fm-benchmark` are documented here alongside human approval gate sign-offs.

## [Unreleased]

### Gate Sign-Offs
- **Gate 1 (Scientific Design):** Closed 2026-12-23 by Kwasi Osae-Kwapong. Locked Option 2 DLPFC/PFC cohorts (`GSE247416`, `GSE141552`, NeMO `U01DA053630_rana` HIV-negative OUD, `U01DA053631_kellis` BA9-FC with ADR-001 contingency, PsychAD HBCC controls) and 2×2 FM matrix (`Geneformer-V1-10M`, `Geneformer-V2-104M`, `scGPT_human`, `scGPT_brain`).
- **Gate 2 (Implementation Spec):** Signed off 2026-12-26 by Kwasi Osae-Kwapong with three PubMed-backed refinements (`min_genes=300`/`min_counts=500` + per-donor `3 MAD` audit; `M=5` quantile ECE + Brier/NLL/slope primary; exact Phipson & Smyth `(b+1)/(B+1)` permutation p-values with `B=200` CI / `B=1000` real-cohort runs) and PubMed citations archived in `docs/methods/parameter_justifications.md`.

### Ticket T1 (`feat/t1-repo-scaffold`)
- Initialized Python 3.12 `uv` project, strict Pydantic v2 config schemas, `configs/`, `manifests/`, `docs/decisions/ADR-001`–`003`, `docs/methods/parameter_justifications.md`, `workflows/Snakefile`, package skeleton, and GitHub Actions CI.

### Ticket T2 (`feat/t2-red-test-suite`)
- Added 13 typed pipeline module stubs (`provenance`, `gene_mapping`, `data_ingest`, `qc_harmonize`, `splits`, `baselines/*`, `foundation/*`, `evaluation/*`) raising `NotImplementedError`.
- Built deterministic 12-donor × 2-substance × 3-cell-class synthetic DLPFC fixtures (`tests/conftest.py`) including duplicate-HGNC collision, HIV-positive exclusion, null donor-random-effect, and positive glial `NFKB1`/`STAT3` fixtures.
- Authored all 6 Stage 04 ("Red") specification-derived test layers (`5 passed`, `16 xfailed` on `NotImplementedError`, `1 deselected` slow).

### Ticket T3 (`feat/t3-ingest-qc-gene-map`)
- Implemented FAIR4RS provenance writer (`provenance.py`), GENCODE Ensembl↔HGNC mapping with sparse CSR duplicate-symbol raw count summing (`gene_mapping.py`), ADR-001 sparse CSR integer & HIV/region donor guards (`data_ingest.py`), and post-mortem QC + per-donor 3-MAD audit + cell-class harmonization + donor-balanced subsampling (`qc_harmonize.py`).
- Completed live NeMO SCORCH `U01DA053631_kellis` pre-flight check (2026-12-26): confirmed technical QC CSVs and counts are open HTTP 200, while donor-level HIV/diagnosis metadata is controlled-access, activating ADR-001's CUD caudate glial-only contingency (`PMC11982542`) unless portal metadata is supplied.
- Promoted all 4 T3 Stage 04 Red tests to Green and added 5 new unit tests in `tests/unit/test_t3_qc_provenance.py` (`14 passed, 12 xfailed, 1 deselected`).

### Ticket T4 (`feat/t4-donor-splits`)
- Implemented donor uniqueness validation, strict zero-overlap donor-grouped stratified CV (`build_donor_cv_splits`) with small-cohort fold adaptation, naive nucleus-level CV (`build_naive_nucleus_cv_splits`) for $\Delta_{\text{leak}}$ ablation, cross-substance transfer splits (`build_cross_substance_split`), donor-level label permutations (`generate_donor_label_permutations`), and exact Phipson & Smyth (2010, PMID:21044043) $(b+1)/(B+1)$ permutation p-values (`exact_permutation_pvalue`) in `splits.py`.
- Promoted both T4 Stage 04 Red tests to Green and added 6 new unit tests in `tests/unit/test_t4_splits.py`.

### Ticket T5 (`feat/t5-baselines`)
- Implemented fold-safe training-only HVG selection and sign-canonicalized full-SVD PCA (`baselines/pca_linear.py`), zero-dense sparse CSR pseudobulk aggregation + PyDESeq2/CollecTRI TF runner (`baselines/pseudobulk_de.py`), and fold-safe unsupervised scVI + scArches query projection (`baselines/scvi_model.py`).
- Promoted all 4 T5 Stage 04 Red tests (including end-to-end synthetic smoke, PCA determinism regression, and sparse pseudobulk memory profile) to Green and added 4 unit tests in `tests/unit/test_t5_baselines.py`.

### Tickets T6a & T6b (`feat/t6-foundation-models-colab`)
- Implemented `foundation/geneformer_embed.py` (`Geneformer-V1-10M` i2048 & `Geneformer-V2-104M` i4096 Ensembl preparation, VRAM-guarded fp16 pretrained extraction, and deterministic CPU contract path) and `foundation/scgpt_embed.py` (`scGPT_human` & `scGPT_brain` duplicate-HGNC raw UMI summing, strict Colab T4 `fast_transformer=False` / `pytorch_sdpa` guard, 51-bin expression binning, and deterministic CPU contract path).
- Authored Google Colab T4 GPU notebooks `notebooks/01_colab_t4_geneformer.ipynb` and `notebooks/02_colab_t4_scgpt.ipynb` embedding all PubMed PMIDs and 1–2 sentence rationales from `docs/methods/parameter_justifications.md`.
- Promoted both T6 Stage 04 Red tests to Green and added 4 tests in `tests/unit/test_t6_foundation_models.py`.

### Ticket T7 (`feat/t7-evaluation-suite`)
- Implemented row-order-invariant donor embedding pooling (`evaluation/pooling.py`: `l2_mean`, `trimmed_mean_10pct`, `mean`), small-sample probability calibration (`evaluation/calibration.py`: Temperature scaling, Platt scaling, Brier, NLL, `M=5` equal-frequency quantile ECE, Van Calster logistic slope/intercept), and nested donor-CV L2 probes + naive nucleus-CV $\Delta_{\text{leak}}$ ablation + stratified bootstrap CIs (`evaluation/classification.py`).
- Promoted the final 4 Stage 04 Red tests (including null donor random-effect $\Delta_{\text{leak}}$ exposure and positive glial `NFKB1`/`STAT3` recovery) to **100% Green** and added 3 unit tests in `tests/unit/test_t7_evaluation.py`.

### Ticket T8 (`feat/t8-snakemake-smoke-figures`)
- Implemented end-to-end synthetic smoke orchestrator (`pipeline.py`) and headless publication figures (`figures.py`: `fig1_donor_vs_naive_auroc.png` & `fig2_calibration_summary.png`) with full FAIR4RS SHA-256 provenance export.
- Wired `sud-fm-bench run-smoke` into `cli.py`, `workflows/Snakefile`, and GitHub Actions CI (`.github/workflows/ci.yml`), added Open-in-Colab badges & T4 pilot instructions to `README.md`, and added end-to-end CLI/figure/provenance tests in `tests/integration/test_t8_smoke_cli_figures.py`.







