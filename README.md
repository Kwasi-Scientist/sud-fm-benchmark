# sud-fm-benchmark

**Critical Benchmarking of Single-Cell Foundation Models vs. Probabilistic & Pseudobulk Models on Cross-Substance Human Brain snRNA-seq**

[![CI](https://github.com/Kwasi-Scientist/sud-fm-benchmark/actions/workflows/ci.yml/badge.svg)](https://github.com/Kwasi-Scientist/sud-fm-benchmark/actions/workflows/ci.yml)

## Scientific Objective
On multi-donor human post-mortem dorsolateral prefrontal cortex (DLPFC, BA9/BA46) and PFC snRNA-seq across substance use disorders (AUD, OUD, CUD), this repository evaluates whether zero-shot single-cell foundation models — spanning a **2×2 matrix** of `Geneformer-V1-10M` (`i2048`), `Geneformer-V2-104M` (`i4096`), `scGPT_human` (33M pan-human), and `scGPT_brain` (13.2M brain) — outperform probabilistic (`scVI` + scArches), donor-pseudobulk (`PyDESeq2` + `decoupler` CollecTRI), and linear (`HVG + PCA`) baselines under strict **donor-level (`donor_id`)** cross-validation.

## Repository Structure
- `AGENTS.md`: Persistent agent guardrails and Gates 1–3 approval boundaries.
- `configs/`: Frozen Gate 2 study parameters (`study.yaml`), canonical cortical cell-class map (`celltype_harmonization.yaml`), and synthetic smoke config (`smoke_synthetic.yaml`).
- `docs/decisions/`: Architectural Decision Records (`ADR-001`, `ADR-002`, `ADR-003`).
- `docs/methods/parameter_justifications.md`: PubMed-indexed meta-analyses and 1–2 sentence parameter rationales embedded into Colab notebooks and reports.
- `manifests/`: Open-access dataset accessions/SHA256 tracking (`input_datasets.yaml`) and FAIR4RS provenance schema (`provenance_schema.json`).
- `src/sud_fm_bench/`: Modular Python 3.12 package and CLI (`sud-fm-bench`).
- `workflows/Snakefile`: End-to-end reproducible DAG.
- `notebooks/`: Thin Colab T4 (`sm_75`) orchestrators for Geneformer (`01_colab_t4_geneformer.ipynb`) and scGPT (`02_colab_t4_scgpt.ipynb`).
- `tests/`: Six-layer test suite (unit, Hypothesis property, synthetic integration, golden regression, scientific controls, and memory/GPU profiling).

## Quickstart (Local CPU & CI)
```bash
uv sync --frozen --dev
uv run ruff check .
uv run ruff format --check .
uv run pytest -m "not gpu and not slow"
uv run sud-fm-bench run-smoke --output-dir outputs/smoke
```

## Google Colab T4 GPU Notebooks (Real-Cohort Execution)
- **Notebook 00 (1-Click Pilot Data Prep — downloads & QCs `GSE141552` AUD PFC into Google Drive):**
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kwasi-Scientist/sud-fm-benchmark/blob/main/notebooks/00_colab_pilot_prepare_gse141552.ipynb)
- **Notebook 01 (Geneformer-V1-10M i2048 & V2-104M i4096):**
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kwasi-Scientist/sud-fm-benchmark/blob/main/notebooks/01_colab_t4_geneformer.ipynb)
- **Notebook 02 (scGPT_human & scGPT_brain — PyTorch SDPA, `fast_transformer=False`):**
  [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/Kwasi-Scientist/sud-fm-benchmark/blob/main/notebooks/02_colab_t4_scgpt.ipynb)

### Recommended Real-Data Pilot Order
1. **Run Notebook 00 (~3–5 min, CPU):** Automatically downloads `GSE141552` (7 AUD/Control PFC donors, merging technical replicate libraries `598C-1`/`598C-2` under one `donor_id`), runs Gate 2 QC + harmonization, and saves `MyDrive/sud_fm_benchmark/data/processed/harmonized_dlpfc_45k.h5ad`.
2. **Run Notebooks 01 & 02 (~10–15 min each, T4 GPU):** Verifies live checkpoint downloads, `< 13.0 GB` peak VRAM, `0 NaNs`, and `.parquet` + provenance export.
3. **Full Harmonized Corpus:** Scale `PILOT_MAX_NUCLEI` to `45000` across `GSE247416`, `GSE141552`, `U01DA053630_rana` (HIV-negative OUD), PsychAD HBCC controls, and the ADR-001 CUD caudate glial arm (`PMC11982542`).

## Governance & Data Privacy
Only open-access, de-identified human post-mortem snRNA-seq count matrices are ingested (GEO, NeMO Archive open HTTP, CELLxGENE). Controlled-access dbGaP genotypes and raw FASTQs with identifiable variants are strictly out of scope.
