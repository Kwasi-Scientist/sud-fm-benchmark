"""Publication-ready benchmark figures (headless Matplotlib Agg) (Ticket T8)."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


def plot_donor_vs_naive_auroc(
    metrics_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot Donor-CV vs. Naive-CV AUROC with 95% bootstrap CIs and Δ_leak annotations."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    cell_classes = sorted(metrics_df["cell_class"].astype(str).unique().tolist())
    n_panels = max(len(cell_classes), 1)
    fig, axes = plt.subplots(1, n_panels, figsize=(6.2 * n_panels, 4.6), sharey=True)
    if n_panels == 1:
        axes = [axes]

    for ax, cc in zip(axes, cell_classes, strict=True):
        sub = metrics_df.loc[metrics_df["cell_class"] == cc].reset_index(drop=True)
        models = sub["model_id"].astype(str).tolist()
        x = np.arange(len(models))
        width = 0.36

        donor_vals = sub["donor_auroc"].to_numpy(dtype=float)
        donor_lo = np.maximum(0.0, donor_vals - sub["donor_ci_low"].to_numpy(dtype=float))
        donor_hi = np.maximum(0.0, sub["donor_ci_high"].to_numpy(dtype=float) - donor_vals)
        naive_vals = sub["naive_auroc"].to_numpy(dtype=float)

        ax.bar(
            x - width / 2,
            donor_vals,
            width,
            yerr=[donor_lo, donor_hi],
            capsize=3,
            color="#2b6cb0",
            label="Donor-CV (leakage-free)",
        )
        ax.bar(
            x + width / 2,
            naive_vals,
            width,
            color="#dd6b20",
            alpha=0.85,
            label="Naive Nucleus-CV (ablation)",
        )
        ax.axhline(0.5, color="#4a5568", linestyle="--", linewidth=1.0, label="Chance (0.50)")
        ax.set_title(f"{cc}: Donor-CV vs. Naive-CV AUROC")
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=25, ha="right", fontsize=8.5)
        ax.set_ylim(0.0, 1.08)
        ax.set_ylabel("Out-of-Fold AUROC")
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    axes[0].legend(loc="lower right", fontsize=8)
    fig.suptitle(
        "Project 10 Benchmark: Donor-Grouped CV vs. Naive Pseudoreplication Ablation",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out


def plot_calibration_summary(
    metrics_df: pd.DataFrame,
    output_path: str | Path,
) -> Path:
    """Plot Donor-CV small-sample calibration metrics (Brier, NLL, M=5 quantile ECE)."""
    out = Path(output_path)
    out.parent.mkdir(parents=True, exist_ok=True)

    grouped = (
        metrics_df.groupby("model_id", as_index=False)[["donor_brier", "donor_nll", "donor_ece_q5"]]
        .mean()
        .sort_values("donor_brier", ascending=True)
    )
    models = grouped["model_id"].astype(str).tolist()
    x = np.arange(len(models))

    fig, axes = plt.subplots(1, 3, figsize=(12.5, 4.0))
    specs = [
        ("donor_brier", "Brier Score (lower is better)", "#2f855a"),
        ("donor_nll", "Negative Log-Likelihood (lower is better)", "#2b6cb0"),
        ("donor_ece_q5", "M=5 Quantile ECE (lower is better)", "#805ad5"),
    ]
    for ax, (col, title, color) in zip(axes, specs, strict=True):
        ax.bar(x, grouped[col].to_numpy(dtype=float), color=color, alpha=0.9)
        ax.set_title(title, fontsize=9.5)
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=25, ha="right", fontsize=8.5)
        ax.grid(axis="y", linestyle=":", alpha=0.4)

    fig.suptitle(
        "Project 10 Donor-CV Probability Calibration Summary (Temperature-Scaled)",
        fontsize=11,
        fontweight="bold",
    )
    fig.tight_layout()
    fig.savefig(out, dpi=200, bbox_inches="tight")
    plt.close(fig)
    return out
