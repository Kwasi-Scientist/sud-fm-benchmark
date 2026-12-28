"""Unit tests for Tickets T6a & T6b: 2x2 FM extractors and Colab T4 notebook contracts."""

from __future__ import annotations

import json
from pathlib import Path

import anndata as ad
import numpy as np
import pandas as pd
import pytest

from sud_fm_bench.config import load_study_config
from sud_fm_bench.foundation.geneformer_embed import (
    extract_geneformer_embeddings,
    prepare_geneformer_anndata,
)
from sud_fm_bench.foundation.scgpt_embed import (
    extract_scgpt_embeddings,
    prepare_scgpt_anndata,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
REQUIRED_PMIDS = (
    "PMID:32840568",
    "PMID:37002403",
    "PMID:32873325",
    "PMID:34584091",
    "PMID:40251685",
    "PMID:31697686",
    "PMID:31842878",
    "PMID:21044043",
)


def test_geneformer_both_generations_deterministic_and_require_pretrained_guard(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    cfg = load_study_config(REPO_ROOT / "configs" / "study.yaml")

    prep = prepare_geneformer_anndata(adata)
    assert all("." not in g and g.startswith("ENSG") for g in prep.var_names)
    assert "n_counts" in prep.obs.columns

    for ckpt, expected_dim in zip(cfg.foundation_models.geneformer, (256, 512), strict=True):
        emb_a = extract_geneformer_embeddings(adata, ckpt, seed=42)
        emb_b = extract_geneformer_embeddings(adata, ckpt, seed=42)
        assert emb_a.shape == (adata.n_obs, expected_dim)
        assert emb_a.index.equals(adata.obs_names)
        np.testing.assert_allclose(emb_a.to_numpy(), emb_b.to_numpy(), rtol=1e-6, atol=1e-6)

        with pytest.raises(ImportError, match="require"):
            extract_geneformer_embeddings(adata, ckpt, require_pretrained=True)


def test_scgpt_both_checkpoints_collapse_dupgene_and_require_pretrained_guard(
    synthetic_dlpfc_bundle: tuple[ad.AnnData, pd.DataFrame],
) -> None:
    adata, _ = synthetic_dlpfc_bundle
    cfg = load_study_config(REPO_ROOT / "configs" / "study.yaml")

    collapsed = prepare_scgpt_anndata(adata)
    assert collapsed.var_names.is_unique
    assert "DUPGENE" in collapsed.var_names
    assert int(collapsed.layers["counts"].sum()) == int(adata.layers["counts"].sum())

    for ckpt in cfg.foundation_models.scgpt:
        emb_a = extract_scgpt_embeddings(adata, ckpt, seed=42)
        emb_b = extract_scgpt_embeddings(adata, ckpt, seed=42)
        assert emb_a.shape == (adata.n_obs, 512)
        assert emb_a.index.equals(adata.obs_names)
        np.testing.assert_allclose(emb_a.to_numpy(), emb_b.to_numpy(), rtol=1e-6, atol=1e-6)

        with pytest.raises(ImportError, match="require"):
            extract_scgpt_embeddings(adata, ckpt, require_pretrained=True)


@pytest.mark.parametrize(
    "nb_name",
    ["01_colab_t4_geneformer.ipynb", "02_colab_t4_scgpt.ipynb"],
)
def test_colab_notebooks_are_valid_json_with_pubmed_citations(nb_name: str) -> None:
    nb_path = REPO_ROOT / "notebooks" / nb_name
    assert nb_path.is_file(), f"Missing Colab notebook: {nb_path}"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    assert nb["metadata"]["colab"]["gpuType"] == "T4"

    full_text = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "require_pretrained=True" in full_text
    for pmid in REQUIRED_PMIDS:
        assert pmid in full_text, f"{nb_name} missing required citation {pmid}"
    if "scgpt" in nb_name:
        assert "fast_transformer is False" in full_text
        assert "pytorch_sdpa" in full_text


def test_colab_pilot_prep_notebook_contract() -> None:
    nb_path = REPO_ROOT / "notebooks" / "00_colab_pilot_prepare_gse141552.ipynb"
    assert nb_path.is_file()
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb["nbformat"] == 4
    full_text = "\n".join("".join(cell.get("source", [])) for cell in nb["cells"])
    assert "GSE141552_RAW.tar" in full_text
    # Ensure technical replicates GSM4206904 & GSM4206905 both map to GSE141552_598C
    assert full_text.count("GSE141552_598C") >= 2
    assert "assert_raw_csr_integer_counts" in full_text
    assert "compute_qc_and_filter" in full_text
