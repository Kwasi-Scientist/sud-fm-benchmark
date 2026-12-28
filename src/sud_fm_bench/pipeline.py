"""End-to-end deterministic synthetic smoke pipeline & benchmark orchestrator (Ticket T8)."""

from __future__ import annotations

from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
from scipy import sparse

from sud_fm_bench.baselines.pca_linear import fit_transform_hvg_pca
from sud_fm_bench.baselines.pseudobulk_de import aggregate_pseudobulk_counts
from sud_fm_bench.config import (
    load_harmonization_config,
    load_input_manifest,
    load_study_config,
)
from sud_fm_bench.evaluation.classification import evaluate_representation_donor_cv
from sud_fm_bench.figures import plot_calibration_summary, plot_donor_vs_naive_auroc
from sud_fm_bench.foundation.geneformer_embed import extract_geneformer_embeddings
from sud_fm_bench.foundation.scgpt_embed import extract_scgpt_embeddings
from sud_fm_bench.gene_mapping import map_ensembl_to_hgnc
from sud_fm_bench.provenance import write_provenance_manifest
from sud_fm_bench.qc_harmonize import compute_qc_and_filter
from sud_fm_bench.splits import build_donor_cv_splits

_CELL_CLASSES = ("Excitatory_Neuron", "Astrocyte", "Microglia")
_CANONICAL_SYMBOLS = [
    "SLC17A7",
    "SATB2",
    "AQP4",
    "GFAP",
    "CSF1R",
    "P2RY12",
    "NFKB1",
    "STAT3",
    "IL1B",
    "TNF",
    "MT-CO1",
    "MT-ND1",
    "MT-CYB",
    "DUPGENE",
    "DUPGENE",
]


def generate_synthetic_dlpfc_cohort(
    *,
    seed: int = 42,
    n_donors: int = 12,
    nuclei_per_donor: int = 100,
    n_genes: int = 200,
    donor_random_effect_sd: float = 0.25,
    inject_glial_signal: float = 1.2,
) -> tuple[ad.AnnData, pd.DataFrame]:
    """Generate a deterministic 12-donor sparse CSR synthetic DLPFC cohort for smoke testing."""
    rng = np.random.default_rng(seed)
    n_obs = n_donors * nuclei_per_donor

    ensembl_versioned = [f"ENSG{idx + 1:011d}.1" for idx in range(n_genes)]
    ensembl_stripped = [e.split(".")[0] for e in ensembl_versioned]
    symbols = list(_CANONICAL_SYMBOLS) + [
        f"GENE_{idx:03d}" for idx in range(len(_CANONICAL_SYMBOLS), n_genes)
    ]
    gencode_df = pd.DataFrame(
        {
            "ensembl_id": ensembl_stripped,
            "ensembl_versioned": ensembl_versioned,
            "gene_symbol": symbols,
            "gene_biotype": ["protein_coding"] * n_genes,
        }
    )

    obs_rows: list[dict[str, object]] = []
    counts = np.zeros((n_obs, n_genes), dtype=np.int32)
    row_cursor = 0
    for d_idx in range(n_donors):
        substance = "AUD" if d_idx < (n_donors // 2) else "OUD"
        cohort_id = f"synth_{substance.lower()}"
        condition = "case" if (d_idx % 2 == 0) else "control"
        donor_id = f"{cohort_id}_D{d_idx:02d}"
        sex = "M" if ((d_idx // 2) % 2 == 0) else "F"
        donor_shift = (
            rng.normal(0.0, donor_random_effect_sd, size=n_genes)
            if donor_random_effect_sd > 0
            else np.zeros(n_genes)
        )

        for n_idx in range(nuclei_per_donor):
            cell_class = _CELL_CLASSES[n_idx % len(_CELL_CLASSES)]
            base_rate = np.full(n_genes, 1.2, dtype=np.float64)
            if cell_class == "Excitatory_Neuron":
                base_rate[0:2] = 18.0
            elif cell_class == "Astrocyte":
                base_rate[2:4] = 18.0
            else:
                base_rate[4:6] = 18.0
            base_rate[10:13] = 0.25
            if (
                inject_glial_signal > 0
                and condition == "case"
                and cell_class != "Excitatory_Neuron"
            ):
                base_rate[6:10] *= np.exp(inject_glial_signal)

            rate = np.clip(base_rate * np.exp(donor_shift), 0.05, 80.0)
            counts[row_cursor] = rng.poisson(rate).astype(np.int32)
            obs_rows.append(
                {
                    "obs_name": f"{cohort_id}__{donor_id}__BC{n_idx:04d}",
                    "donor_id": donor_id,
                    "cohort_id": cohort_id,
                    "library_id": f"LIB_{d_idx:02d}",
                    "substance": substance,
                    "condition": condition,
                    "brain_region": "DLPFC",
                    "hiv_status": "negative",
                    "cell_class": cell_class,
                    "author_cell_type": cell_class,
                    "sex": sex,
                    "age": float(45 + (d_idx % 20)),
                    "pmi": float(12.0 + (d_idx % 8)),
                    "rin": float(7.5 + 0.1 * (d_idx % 5)),
                }
            )
            row_cursor += 1

    obs = pd.DataFrame(obs_rows).set_index("obs_name")
    var = pd.DataFrame(
        {
            "gene_symbol": symbols,
            "gene_biotype": ["protein_coding"] * n_genes,
            "is_mt": [s.startswith("MT-") for s in symbols],
        },
        index=pd.Index(ensembl_versioned, name="gene_id"),
    )
    counts_csr = sparse.csr_matrix(counts, dtype=np.int32)
    lib_sizes = np.asarray(counts_csr.sum(axis=1)).ravel().astype(np.float32)
    scale = np.divide(10_000.0, lib_sizes, out=np.zeros_like(lib_sizes), where=lib_sizes > 0)
    x_norm = sparse.diags(scale) @ counts_csr.astype(np.float32)
    x_norm.data = np.log1p(x_norm.data)

    adata = ad.AnnData(X=x_norm.tocsr(), obs=obs, var=var)
    adata.layers["counts"] = counts_csr
    return adata, gencode_df


def _build_fold_safe_pca_oof_matrix(
    adata: ad.AnnData,
    *,
    n_splits: int,
    n_top_hvgs: int,
    n_comps: int,
    seed: int,
) -> np.ndarray:
    """Compute out-of-fold HVG+PCA coordinates so no test donor ever leaks into PCA loadings."""
    splits = build_donor_cv_splits(adata, n_splits=n_splits, seed=seed)
    oof = np.zeros((adata.n_obs, n_comps), dtype=np.float32)
    for fold in splits:
        _, z_te, _ = fit_transform_hvg_pca(
            adata,
            fold.train_idx,
            fold.test_idx,
            n_top_hvgs=n_top_hvgs,
            n_comps=n_comps,
            seed=seed + fold.fold,
        )
        oof[fold.test_idx] = z_te
    return oof


def run_synthetic_smoke_benchmark(
    output_dir: str | Path,
    *,
    study_config_path: str | Path = "configs/smoke_synthetic.yaml",
    harm_config_path: str | Path = "configs/celltype_harmonization.yaml",
    input_manifest_path: str | Path = "manifests/input_datasets.yaml",
    seed: int = 42,
) -> dict[str, Path]:
    """Execute full end-to-end synthetic smoke DAG: ingest -> QC -> models -> eval -> figures."""
    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    study_cfg = load_study_config(study_config_path)
    harm_cfg = load_harmonization_config(harm_config_path)
    _ = load_input_manifest(input_manifest_path)

    # 1. Synthetic cohort generation + GENCODE mapping + QC/3-MAD harmonization
    raw_adata, gencode_df = generate_synthetic_dlpfc_cohort(seed=seed)
    mapped_adata, map_audit = map_ensembl_to_hgnc(raw_adata, gencode_df)
    qc_adata, qc_summary_df = compute_qc_and_filter(mapped_adata, study_cfg.qc, harm_cfg, seed=seed)
    qc_csv = out_root / "qc_donor_summary.csv"
    qc_summary_df.to_csv(qc_csv, index=False)

    # 2. Sparse CSR pseudobulk aggregation
    pb_counts, pb_meta = aggregate_pseudobulk_counts(
        qc_adata, min_nuclei=study_cfg.subsampling.min_nuclei_for_aggregation
    )
    pb_csv = out_root / "pseudobulk_summary.csv"
    pb_meta_out = pb_meta.copy()
    pb_meta_out["total_umis"] = pb_counts.sum(axis=1).to_numpy()
    pb_meta_out.to_csv(pb_csv, index=True)

    # 3. Extract representations (fold-safe HVG+PCA + 2x2 FM CPU contract extractors)
    reps: dict[str, tuple[np.ndarray, str]] = {}
    pca_oof = _build_fold_safe_pca_oof_matrix(
        qc_adata,
        n_splits=study_cfg.evaluation.outer_cv_folds,
        n_top_hvgs=study_cfg.features_and_baselines.n_top_hvgs,
        n_comps=study_cfg.features_and_baselines.pca_n_comps,
        seed=seed,
    )
    reps["hvg_pca_baseline"] = (pca_oof, "fold_safe_hvg_pca")

    for gf_cfg in study_cfg.foundation_models.geneformer:
        gf_emb = extract_geneformer_embeddings(qc_adata, gf_cfg, seed=seed)
        reps[gf_cfg.id] = (gf_emb.to_numpy(dtype=np.float32), str(gf_emb.attrs.get("backend", "")))

    for scgpt_cfg in study_cfg.foundation_models.scgpt:
        scgpt_emb = extract_scgpt_embeddings(qc_adata, scgpt_cfg, seed=seed)
        reps[scgpt_cfg.id] = (
            scgpt_emb.to_numpy(dtype=np.float32),
            str(scgpt_emb.attrs.get("backend", "")),
        )

    # 4. Evaluate Donor-CV vs. Naive-CV across glial cell classes
    metric_rows: list[dict[str, object]] = []
    for cc in ("Microglia", "Astrocyte"):
        for model_id, (emb_mat, backend) in reps.items():
            d_score = evaluate_representation_donor_cv(
                emb_mat,
                qc_adata,
                study_cfg.evaluation,
                cell_class=cc,
                mode="donor_cv",
                seed=seed,
                min_nuclei=study_cfg.subsampling.min_nuclei_for_aggregation,
            )
            n_score = evaluate_representation_donor_cv(
                emb_mat,
                qc_adata,
                study_cfg.evaluation,
                cell_class=cc,
                mode="naive_cv",
                seed=seed,
                min_nuclei=study_cfg.subsampling.min_nuclei_for_aggregation,
            )
            metric_rows.append(
                {
                    "model_id": model_id,
                    "backend": backend,
                    "cell_class": cc,
                    "donor_auroc": d_score.auroc,
                    "donor_auprc": d_score.auprc,
                    "donor_brier": d_score.brier,
                    "donor_nll": d_score.nll,
                    "donor_ece_q5": d_score.ece_q5,
                    "donor_ci_low": d_score.ci_low_auroc,
                    "donor_ci_high": d_score.ci_high_auroc,
                    "naive_auroc": n_score.auroc,
                    "delta_leak_auroc": n_score.auroc - d_score.auroc,
                }
            )

    metrics_df = pd.DataFrame(metric_rows)
    metrics_csv = out_root / "benchmark_metrics.csv"
    metrics_df.to_csv(metrics_csv, index=False)

    # 5. Publication figures
    fig1 = plot_donor_vs_naive_auroc(metrics_df, out_root / "fig1_donor_vs_naive_auroc.png")
    fig2 = plot_calibration_summary(metrics_df, out_root / "fig2_calibration_summary.png")

    outputs = {
        "qc_donor_summary": qc_csv,
        "pseudobulk_summary": pb_csv,
        "benchmark_metrics": metrics_csv,
        "fig1_donor_vs_naive_auroc": fig1,
        "fig2_calibration_summary": fig2,
    }

    # 6. FAIR4RS run provenance manifest
    prov_path = write_provenance_manifest(
        out_root / "run_provenance.json",
        study_config_path=study_config_path,
        input_manifest_path=input_manifest_path,
        outputs=outputs,
        extra={
            "mode": "synthetic_smoke",
            "n_nuclei_post_qc": int(qc_adata.n_obs),
            "n_genes_post_qc": int(qc_adata.n_vars),
            "n_duplicate_hgnc_groups": map_audit.n_duplicate_hgnc_groups,
        },
    )
    outputs["run_provenance"] = prov_path
    return outputs
