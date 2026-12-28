"""Unit tests for Ticket T3 modules: provenance, QC/MAD audit, harmonization, and subsampling."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from sud_fm_bench.config import load_harmonization_config, load_study_config
from sud_fm_bench.data_ingest import CohortExclusionError, assert_raw_csr_integer_counts
from sud_fm_bench.provenance import compute_sha256, write_provenance_manifest
from sud_fm_bench.qc_harmonize import compute_qc_and_filter, donor_balanced_subsample

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_provenance_manifest_matches_required_schema_fields(tmp_path: Path) -> None:
    dummy_out = tmp_path / "metrics.json"
    dummy_out.write_text('{"auroc": 0.75}\n', encoding="utf-8")

    manifest_out = write_provenance_manifest(
        tmp_path / "run_provenance.json",
        study_config_path=REPO_ROOT / "configs" / "smoke_synthetic.yaml",
        input_manifest_path=REPO_ROOT / "manifests" / "input_datasets.yaml",
        outputs={"metrics": dummy_out},
    )
    payload = json.loads(manifest_out.read_text(encoding="utf-8"))
    schema = json.loads(
        (REPO_ROOT / "manifests" / "provenance_schema.json").read_text(encoding="utf-8")
    )

    for key in schema["required"]:
        assert key in payload, f"Missing required provenance field: {key}"
    assert payload["outputs_sha256"]["metrics"] == compute_sha256(dummy_out)
    assert payload["executor"]["python_version"]
    assert payload["executor"]["device"] in {"cpu", "cuda"}


def test_assert_raw_csr_rejects_dense_matrix() -> None:
    dense = np.ones((5, 4), dtype=np.int32)
    adata = ad.AnnData(X=dense)
    with pytest.raises(CohortExclusionError, match="csr_matrix"):
        assert_raw_csr_integer_counts(adata)


def test_qc_harmonize_applies_thresholds_mad_audit_and_aliases(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    adata = adata.copy()
    # Replace one donor's labels with cohort aliases from celltype_harmonization.yaml
    adata.obs["author_cell_type"] = adata.obs["author_cell_type"].replace(
        {"Excitatory_Neuron": "L2/3 IT", "Microglia": "Micro", "Astrocyte": "Ast"}
    )
    smoke_cfg = load_study_config(REPO_ROOT / "configs" / "smoke_synthetic.yaml")
    harm_cfg = load_harmonization_config(REPO_ROOT / "configs" / "celltype_harmonization.yaml")

    filtered, summary_df = compute_qc_and_filter(adata, smoke_cfg.qc, harm_cfg, seed=42)
    assert filtered.n_obs > 0
    assert sparse.isspmatrix_csr(filtered.X)
    assert sparse.isspmatrix_csr(filtered.layers["counts"])
    assert np.issubdtype(filtered.layers["counts"].dtype, np.integer)
    assert set(filtered.obs["cell_class"].unique()) == {
        "Excitatory_Neuron",
        "Astrocyte",
        "Microglia",
    }
    assert "mad_outlier_any" in filtered.obs.columns
    assert len(summary_df) == 12
    assert (filtered.obs["pct_counts_mt"] <= smoke_cfg.qc.max_pct_mt).all()


def test_qc_harmonize_fails_explicitly_on_unmapped_cell_type(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    adata = adata.copy()
    adata.obs["author_cell_type"] = adata.obs["author_cell_type"].astype(str)
    adata.obs.iloc[0, adata.obs.columns.get_loc("author_cell_type")] = "UnknownMysteryCluster"
    smoke_cfg = load_study_config(REPO_ROOT / "configs" / "smoke_synthetic.yaml")
    harm_cfg = load_harmonization_config(REPO_ROOT / "configs" / "celltype_harmonization.yaml")

    with pytest.raises(ValueError, match="UnknownMysteryCluster"):
        compute_qc_and_filter(adata, smoke_cfg.qc, harm_cfg, seed=42)


def test_donor_balanced_subsample_respects_budget_and_is_deterministic(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    smoke_cfg = load_study_config(REPO_ROOT / "configs" / "smoke_synthetic.yaml")
    sub_cfg = smoke_cfg.subsampling.model_copy(
        update={"max_total_nuclei": 600, "min_per_donor_cell_class": 10}
    )

    sub_a = donor_balanced_subsample(adata, sub_cfg, seed=42)
    sub_b = donor_balanced_subsample(adata, sub_cfg, seed=42)

    assert sub_a.n_obs == 600
    assert list(sub_a.obs_names) == list(sub_b.obs_names)
    counts_per_stratum = sub_a.obs.groupby(["donor_id", "cell_class"], observed=True).size()
    assert int(counts_per_stratum.min()) >= 10
