# PubMed-Backed Parameter Justifications (Colab Notebook & Methods Reference)

This document archives every PubMed-verified meta-analysis, systematic review, and large-scale benchmark backing the frozen Gate 2 parameters in `configs/study.yaml`. Each entry provides a **Colab-ready 1–2 sentence rationale** designed to be embedded verbatim into `notebooks/01_colab_t4_geneformer.ipynb`, `notebooks/02_colab_t4_scgpt.ipynb`, and the final Gate 3 report.

---

## 1. Post-Mortem Brain snRNA-seq Quality Control

- **Mitochondrial fraction (`max_pct_mt = 5.0%` primary; `10.0%` sensitivity; per-donor `3 MAD` audit):**
  - *Colab rationale:* Because nuclear isolation removes cytoplasmic mitochondria, intact human post-mortem brain nuclei typically exhibit `< 5%` mitochondrial RNA, whereas fixed whole-cell cutoffs do not generalize across modalities; we pair a `< 5%` primary cap (`< 10%` sensitivity) with per-donor `3 MAD` outlier auditing to account for post-mortem interval heterogeneity.
  - *Sources:* Osorio & Cai, *Bioinformatics* 2021 ([PMID: 32840568](https://pubmed.ncbi.nlm.nih.gov/32840568/)); Heumos et al., *Nat Rev Genet* 2023 ([PMID: 37002403](https://pubmed.ncbi.nlm.nih.gov/37002403/)); Song et al., *Mol Neurodegener* 2022 ([PMID: 35236372](https://pubmed.ncbi.nlm.nih.gov/35236372/)).

- **Gene & UMI bounds (`min_genes = 300`, `min_counts = 500`, `max_genes = 7,500`; `min_genes = 500` sensitivity):**
  - *Colab rationale:* Human cortical cell classes span a wide transcriptional dynamic range, where large L5/L6 pyramidal neurons express up to `7,500` genes/nucleus while resting microglia often express `300–1,000` genes. Setting `min_genes = 300` (`min_counts = 500`) avoids selectively depleting microglia (a primary neuroinflammatory target in SUD) while `500` genes is retained as a sensitivity check.
  - *Sources:* Germain et al., *Genome Biol* 2020 (`pipeComp`, [PMID: 32873325](https://pubmed.ncbi.nlm.nih.gov/32873325/)); Heumos et al., *Nat Rev Genet* 2023 ([PMID: 37002403](https://pubmed.ncbi.nlm.nih.gov/37002403/)); Song et al., *Mol Neurodegener* 2022 ([PMID: 35236372](https://pubmed.ncbi.nlm.nih.gov/35236372/)).

- **Minimum nuclei per gene (`min_cells_per_gene = 10`):**
  - *Colab rationale:* Filtering genes detected in fewer than `10` nuclei stabilizes negative-binomial dispersion estimation and HVG selection without altering foundation-model tokenization, which operates over nonzero expressed genes per nucleus.
  - *Sources:* Heumos et al., *Nat Rev Genet* 2023 ([PMID: 37002403](https://pubmed.ncbi.nlm.nih.gov/37002403/)).

- **Per-library doublet filtering (`Scrublet`, expected rate `0.8%` per 1,000 nuclei, bounded `[0.01, 0.12]`):**
  - *Colab rationale:* Systematic benchmarks show doublet detectors must run per capture library rather than on pooled multi-donor matrices, with 10x Chromium multiplet loading scaling linearly at `~0.8%` per 1,000 recovered nuclei.
  - *Sources:* Xi & Li, *Cell Syst* 2021 ([PMID: 33338399](https://pubmed.ncbi.nlm.nih.gov/33338399/)); Germain et al., *F1000Research* 2021 ([PMID: 35814628](https://pubmed.ncbi.nlm.nih.gov/35814628/)).

---

## 2. Subsampling & Donor-Level Aggregation

- **Donor-balanced, cell-class-floored subsampling (`max_total_nuclei = 45,000`, `min_per_donor_cell_class = 25`, 3 seeds):**
  - *Colab rationale:* Unbalanced cell-type proportions across donors can inflate apparent disease or aging signals in frozen foundation models by up to ~3×. We therefore cap the harmonized corpus at `45,000` nuclei with a `25`-nucleus per-donor-cell-class floor across 3 seeds (`42, 43, 44`) to control both Colab T4 runtime and compositional confounding.
  - *Sources:* Composition-matched frozen scFM evaluation, 2026 ([PMID: 42509463](https://pubmed.ncbi.nlm.nih.gov/42509463/)).

- **Minimum nuclei for pseudobulk & donor pooling (`min_nuclei_for_aggregation = 10`; `20` sensitivity):**
  - *Colab rationale:* Multi-subject single-cell DE benchmarks establish that raw-count-sum pseudobulk (`DESeq2`/`PyDESeq2`) outperforms cell-level tests on false-discovery control, using `≥ 10` nuclei per `(donor_id, cell_class)` as the standard minimum floor (`20` checked in sensitivity).
  - *Sources:* Squair et al., *Nat Commun* 2021 ([PMID: 34584091](https://pubmed.ncbi.nlm.nih.gov/34584091/)); Crowell et al., *Nat Commun* 2020 (`muscat`, [PMID: 33257685](https://pubmed.ncbi.nlm.nih.gov/33257685/)); Junttila et al., *Brief Bioinform* 2022 ([PMID: 35880426](https://pubmed.ncbi.nlm.nih.gov/35880426/)); Atlas DE Benchmark, 2025 ([PMID: 40794957](https://pubmed.ncbi.nlm.nih.gov/40794957/)).

- **Donor embedding pooling (`l2_mean` primary; `10% trimmed mean` and `attention MIL` sensitivity):**
  - *Colab rationale:* Mean pooling of L2-normalized nucleus embeddings provides a transparent, parameter-free donor representation that avoids overfitting at small donor sample sizes, while trimmed mean and attention MIL test sensitivity to outlier nuclei and subpopulation shifts.
  - *Sources:* Kedzierska et al., *Genome Biol* 2025 ([PMID: 40251685](https://pubmed.ncbi.nlm.nih.gov/40251685/)); Unified scFM Benchmark, 2026 ([PMID: 41542465](https://pubmed.ncbi.nlm.nih.gov/41542465/)).

---

## 3. Feature Selection, Probabilistic Baselines & Foundation Models

- **Training-only HVGs (`3,000`, `seurat_v3`, unscaled) & PCA (`50` PCs):**
  - *Colab rationale:* Atlas-level integration and feature-selection benchmarks show that selecting `2,000–3,000` unscaled HVGs and `30–50` PCs optimizes biological conservation, and fitting HVGs/PCA strictly inside each training fold eliminates feature-selection leakage.
  - *Sources:* Luecken et al., *Nat Methods* 2022 (`scIB`, [PMID: 34949812](https://pubmed.ncbi.nlm.nih.gov/34949812/)); 47-Method HVG Benchmark, 2025 ([PMID: 41382205](https://pubmed.ncbi.nlm.nih.gov/41382205/)); Large-Scale scRNA-seq Benchmark, 2025 ([PMID: 41279840](https://pubmed.ncbi.nlm.nih.gov/41279840/)); Vabalas et al., *PLoS ONE* 2019 ([PMID: 31697686](https://pubmed.ncbi.nlm.nih.gov/31697686/)).

- **`scVI` latent dimension (`n_latent = 20`; `{10, 20, 30}` sensitivity) & Negative Binomial likelihood (`gene_likelihood = "nb"`):**
  - *Colab rationale:* Droplet UMI snRNA-seq counts follow a Negative Binomial distribution without extra zero-inflation, justifying `gene_likelihood="nb"` over `zinb`, while `n_latent = 20` (`{10, 20, 30}` sensitivity) matches atlas-scale integration benchmarks for complex human brain cohorts.
  - *Sources:* Svensson, *Nat Biotechnol* 2020 ([PMID: 31937974](https://pubmed.ncbi.nlm.nih.gov/31937974/)); Luecken et al., *Nat Methods* 2022 ([PMID: 34949812](https://pubmed.ncbi.nlm.nih.gov/34949812/)); scvi-hub, *Nat Methods* 2025 ([PMID: 40921843](https://pubmed.ncbi.nlm.nih.gov/40921843/)).

- **2×2 Zero-Shot Foundation Models (`Geneformer-V1-10M` / `V2-104M` & `scGPT_human` / `scGPT_brain`, `n_bins = 51`):**
  - *Colab rationale:* Recent zero-shot scFM benchmarks demonstrate that foundation models can be outperformed by simpler PCA/pseudobulk baselines and are sensitive to preprocessing mismatches; we evaluate both Geneformer generations (`i2048` vs. `i4096`) and both scGPT checkpoints (`n_bins = 51` fixed to pretraining, PyTorch SDPA `fp16` on T4 `sm_75`) under identical donor-CV splits.
  - *Sources:* Kedzierska et al., *Genome Biol* 2025 ([PMID: 40251685](https://pubmed.ncbi.nlm.nih.gov/40251685/)); Ahlmann-Eltze et al., 2025 ([PMID: 40269681](https://pubmed.ncbi.nlm.nih.gov/40269681/)); BioLLM, 2025 ([PMID: 40843339](https://pubmed.ncbi.nlm.nih.gov/40843339/)); scEval, 2026 ([PMID: 41869863](https://pubmed.ncbi.nlm.nih.gov/41869863/)).

---

## 4. Cross-Validation, Calibration & Statistical Inference

- **Nested Donor-CV (`5-fold` outer, `4-fold` if `N < 15`; `3-fold` inner; L2 `C ∈ {1e-3..10}`):**
  - *Colab rationale:* Non-nested K-fold CV produces severe optimistic bias in small biomedical cohorts (`N < 1,000`), especially when preprocessing or hyperparameter tuning spans train and test splits; grouped nested donor-CV eliminates both donor leakage and selection bias.
  - *Sources:* Vabalas et al., *PLoS ONE* 2019 ([PMID: 31697686](https://pubmed.ncbi.nlm.nih.gov/31697686/)); Small-Sample Neuroimaging ML Framework, 2026 ([PMID: 41675351](https://pubmed.ncbi.nlm.nih.gov/41675351/)); PRI-Audit, 2026 ([PMID: 43089447](https://pubmed.ncbi.nlm.nih.gov/43089447/)).

- **Small-Sample Calibration (`Temperature` primary, `Platt` secondary; `M = 5` quantile ECE + Brier/NLL/slope):**
  - *Colab rationale:* Non-parametric isotonic regression overfits when `N_donors < 100`, and fixed-width 10-bin ECE becomes sparse/noisy; we therefore use 1-DOF temperature scaling (with 2-DOF Platt secondary) and prioritize Brier score, NLL, calibration slope/intercept, and `M = 5` equal-frequency quantile ECE.
  - *Sources:* Van Calster et al., *BMC Med* 2019 ([PMID: 31842878](https://pubmed.ncbi.nlm.nih.gov/31842878/)); Huang et al., *JAMIA* 2020 ([PMID: 32106284](https://pubmed.ncbi.nlm.nih.gov/32106284/)).

- **Exact Permutation P-Values (`p = (b + 1) / (B + 1)`, `B = 200` CI / `B = 1,000` real FDR) & `1,000` Bootstraps:**
  - *Colab rationale:* Monte Carlo permutation p-values must use the exact discrete formula `p = (b + 1) / (B + 1)` so p-values are never understated or zero under multiple testing; we run `B = 200` for fast null calibration and `B = 1,000` for real-cohort BH-FDR tests alongside `1,000` donor-stratified bootstraps.
  - *Sources:* Phipson & Smyth, *Stat Appl Genet Mol Biol* 2010 ([PMID: 21044043](https://pubmed.ncbi.nlm.nih.gov/21044043/)).
