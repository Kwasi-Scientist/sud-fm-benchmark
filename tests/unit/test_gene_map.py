"""Layer 1 Unit Tests: GENCODE v47 Ensembl<->HGNC mapping & duplicate count summing (T3)."""

from __future__ import annotations

import anndata as ad
import numpy as np
import pandas as pd

from sud_fm_bench.gene_mapping import (
    collapse_duplicate_hgnc_counts,
    map_ensembl_to_hgnc,
    strip_ensembl_version,
)


def test_strip_ensembl_version() -> None:
    assert strip_ensembl_version("ENSG00000104884.15") == "ENSG00000104884"
    assert strip_ensembl_version("ENSG00000104884") == "ENSG00000104884"


def test_duplicate_hgnc_collision_sums_raw_integer_counts(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, gencode_df = synthetic_dlpfc_bundle
    mapped, audit = map_ensembl_to_hgnc(adata.copy(), gencode_df)
    assert audit.n_duplicate_hgnc_groups == 1
    assert all("." not in g for g in mapped.var_names)

    collapsed = collapse_duplicate_hgnc_counts(mapped)
    assert collapsed.var_names.is_unique
    assert "DUPGENE" in collapsed.var_names

    # Total UMI conservation across the entire dataset after summing duplicate symbols
    orig_total = int(mapped.layers["counts"].sum())
    collapsed_total = int(collapsed.layers["counts"].sum())
    assert orig_total == collapsed_total
    np.testing.assert_array_equal(
        np.asarray(mapped.layers["counts"].sum(axis=1)).ravel(),
        np.asarray(collapsed.layers["counts"].sum(axis=1)).ravel(),
    )


def test_deduplicate_ensembl_features_sums_par_y_pairs_and_conserves_umis() -> None:
    from scipy import sparse

    from sud_fm_bench.gene_mapping import deduplicate_ensembl_features

    mat = sparse.csr_matrix(np.array([[3, 2, 7], [1, 4, 0]], dtype=np.int32))
    raw_ens = ["ENSG00000182378.14", "ENSG00000182378.14_PAR_Y", "ENSG00000104884.15"]
    raw_sym = ["PLCXD1", "PLCXD1", "ARHGAP35"]

    dedup, var_df = deduplicate_ensembl_features(mat, raw_ens, raw_sym)
    assert list(var_df.index) == ["ENSG00000182378", "ENSG00000104884"]
    np.testing.assert_array_equal(dedup.toarray(), np.array([[5, 7], [5, 0]], dtype=np.int32))


def test_h5ad_categorical_roundtrip_through_qc_and_fm_extractors(
    tmp_path: object,
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    from pathlib import Path

    from sud_fm_bench.config import load_harmonization_config, load_study_config
    from sud_fm_bench.foundation.geneformer_embed import extract_geneformer_embeddings
    from sud_fm_bench.foundation.scgpt_embed import extract_scgpt_embeddings
    from sud_fm_bench.qc_harmonize import compute_qc_and_filter

    repo_root = Path(__file__).resolve().parents[2]
    smoke_cfg = load_study_config(repo_root / "configs" / "smoke_synthetic.yaml")
    harm_cfg = load_harmonization_config(repo_root / "configs" / "celltype_harmonization.yaml")

    adata, gencode_df = synthetic_dlpfc_bundle
    mapped, _ = map_ensembl_to_hgnc(adata.copy(), gencode_df)
    h5_path = Path(str(tmp_path)) / "roundtrip.h5ad"
    mapped.write_h5ad(h5_path)

    reloaded = ad.read_h5ad(h5_path)
    assert isinstance(reloaded.var["gene_symbol"].dtype, pd.CategoricalDtype)
    qc_adata, _ = compute_qc_and_filter(reloaded, smoke_cfg.qc, harm_cfg, seed=42)
    qc_h5 = Path(str(tmp_path)) / "qc_roundtrip.h5ad"
    qc_adata.write_h5ad(qc_h5)

    qc_reloaded = ad.read_h5ad(qc_h5)
    gf_emb = extract_geneformer_embeddings(qc_reloaded, smoke_cfg.foundation_models.geneformer[0])
    sc_emb = extract_scgpt_embeddings(qc_reloaded, smoke_cfg.foundation_models.scgpt[0])
    assert gf_emb.shape[0] == qc_reloaded.n_obs
    assert sc_emb.shape[0] == qc_reloaded.n_obs
