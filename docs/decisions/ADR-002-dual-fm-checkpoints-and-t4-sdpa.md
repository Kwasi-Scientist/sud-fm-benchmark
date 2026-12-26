# ADR-002: 2×2 Dual-Foundation-Model Matrix, Ensembl↔HGNC Mapping, and Colab T4 SDPA Execution

- **Status:** Accepted (Gate 1 Closed 2026-12-23; Gate 2 Frozen 2026-12-26)
- **Owner:** Kwasi Osae-Kwapong

## Context
Evaluating only one checkpoint per foundation model family conflates architecture with pretraining scale/context length (Geneformer V1 vs. V2) and tissue specialization vs. pan-human breadth (scGPT brain vs. human). Furthermore, `Geneformer` tokenizes version-stripped Ensembl IDs from raw integer counts, whereas `scGPT` tokenizes HGNC symbols from 51-bin discretized expression, and Colab T4 GPUs (`sm_75`, 15 GB VRAM) do not support FlashAttention-2 (`sm_80+`).

## Decision
1. **2×2 Foundation Model Matrix:** Benchmark all four zero-shot checkpoints head-to-head against `HVG + PCA`, `scVI`, and `PyDESeq2 + decoupler`:
   - `Geneformer-V1-10M` (`i2048`, 6L, 256-d, ~30M cells, coding + non-coding vocab)
   - `Geneformer-V2-104M` (`i4096`, 12L, 768-d, ~104M non-cancer cells, protein-coding vocab; excludes `_CLcancer`)
   - `scGPT_human` (12L, 512-d, 33M pan-human cells, `n_bins=51`)
   - `scGPT_brain` (12L, 512-d, 13.2M brain cells, `n_bins=51`)
2. **Pinned GENCODE v47 Ensembl↔HGNC Contract:** `adata.var_names` stores unique version-stripped Ensembl IDs paired with `var["gene_symbol"]` (HGNC) and boolean vocabulary membership flags for all four models. When projecting to `scGPT`, multi-Ensembl collisions mapping to the same HGNC symbol are **summed in raw integer count space** prior to value-binning (audited in `gene_mapping_audit.json`) rather than arbitrarily dropped.
3. **Colab T4 (`sm_75`) Execution Contract:** Both `scGPT` checkpoints enforce `fast_transformer=False` using PyTorch 2.4+ native SDPA in `fp16` with zero `flash_attn` import requirement. Peak T4 VRAM must remain `< 13.0 GB` with `0` `NaN`/`Inf` outputs.
