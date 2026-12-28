"""End-to-end integration test for T8: synthetic smoke pipeline, figures, CLI & provenance."""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd
from typer.testing import CliRunner

from sud_fm_bench.cli import app
from sud_fm_bench.pipeline import run_synthetic_smoke_benchmark
from sud_fm_bench.provenance import compute_sha256

REPO_ROOT = Path(__file__).resolve().parents[2]


def test_end_to_end_synthetic_smoke_generates_metrics_figures_and_provenance(
    tmp_path: Path,
) -> None:
    outputs = run_synthetic_smoke_benchmark(
        tmp_path / "smoke_out",
        study_config_path=REPO_ROOT / "configs" / "smoke_synthetic.yaml",
        harm_config_path=REPO_ROOT / "configs" / "celltype_harmonization.yaml",
        input_manifest_path=REPO_ROOT / "manifests" / "input_datasets.yaml",
        seed=42,
    )

    expected_keys = {
        "qc_donor_summary",
        "pseudobulk_summary",
        "benchmark_metrics",
        "fig1_donor_vs_naive_auroc",
        "fig2_calibration_summary",
        "run_provenance",
    }
    assert set(outputs.keys()) == expected_keys
    for path in outputs.values():
        assert path.is_file() and path.stat().st_size > 0

    metrics_df = pd.read_csv(outputs["benchmark_metrics"])
    # 5 models (HVG+PCA + 2x2 FM matrix) x 2 glial cell classes = 10 rows
    assert len(metrics_df) == 10
    assert set(metrics_df["model_id"]) == {
        "hvg_pca_baseline",
        "geneformer_v1_10m",
        "geneformer_v2_104m",
        "scgpt_human",
        "scgpt_brain",
    }
    assert (
        not metrics_df[["donor_auroc", "naive_auroc", "donor_brier", "donor_ece_q5"]]
        .isna()
        .any()
        .any()
    )

    prov = json.loads(outputs["run_provenance"].read_text(encoding="utf-8"))
    for key in ("benchmark_metrics", "fig1_donor_vs_naive_auroc", "fig2_calibration_summary"):
        assert prov["outputs_sha256"][key] == compute_sha256(outputs[key])


def test_cli_run_smoke_exits_zero(tmp_path: Path) -> None:
    runner = CliRunner()
    out_dir = tmp_path / "cli_smoke"
    result = runner.invoke(
        app,
        [
            "run-smoke",
            "--output-dir",
            str(out_dir),
            "--study",
            str(REPO_ROOT / "configs" / "smoke_synthetic.yaml"),
            "--harmonization",
            str(REPO_ROOT / "configs" / "celltype_harmonization.yaml"),
            "--manifest",
            str(REPO_ROOT / "manifests" / "input_datasets.yaml"),
            "--seed",
            "42",
        ],
    )
    assert result.exit_code == 0, result.output
    assert (out_dir / "benchmark_metrics.csv").is_file()
    assert (out_dir / "run_provenance.json").is_file()
