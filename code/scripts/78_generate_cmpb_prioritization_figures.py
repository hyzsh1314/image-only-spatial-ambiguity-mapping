"""Re-render CMPB prioritization figures without changing frozen experimental data.

This script only updates the terminology and panel hierarchy for submission:
Fig5 summarizes grouped nested OOF evidence, Fig6 retains validation-role
retrospective evidence, and the historically opened test role is exported as a
supplementary figure.  It never overwrites prior experiment outputs.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OOF_SOURCE = (
    ROOT
    / "data"
    / "experiments"
    / "major_revision"
    / "stage_r_grouped_nested_oof_ablation_analysis_formal_v2"
)
ALLOCATION_SOURCE = (
    ROOT
    / "data"
    / "experiments"
    / "major_revision"
    / "stage_l_spatial_ambiguity_resource_allocation_validation"
)
REUSED_TEST_SOURCE = (
    ROOT
    / "data"
    / "experiments"
    / "major_revision"
    / "stage_m_independent_score_calibration_exploratory_reused_test"
)
OUTPUT = (
    ROOT
    / "data"
    / "experiments"
    / "major_revision"
    / "stage_s_cmpb_submission_prioritization_figures_v1"
)

METHOD_ORDER = [
    "direct_image_regression",
    "rater_conditioned_full",
    "rater_conditioned_annotator_only",
    "unconditioned_mc_dropout_segmentation",
]
MAP_ORDER = [
    "rater_conditioned_full",
    "rater_conditioned_full_mean_entropy",
    "rater_conditioned_annotator_only",
    "unconditioned_mc_dropout_segmentation",
]
SHORT = {
    "direct_image_regression": "Direct regression",
    "rater_conditioned_full": "Full rater conditioning",
    "rater_conditioned_annotator_only": "Annotator only",
    "unconditioned_mc_dropout_segmentation": "MC dropout",
    "rater_conditioned_full_mean_entropy": "Mean probability entropy",
}
COLORS = {
    "direct_image_regression": "#0072B2",
    "rater_conditioned_full": "#D55E00",
    "rater_conditioned_annotator_only": "#009E73",
    "unconditioned_mc_dropout_segmentation": "#CC79A7",
    "rater_conditioned_full_mean_entropy": "#E69F00",
}
BLUE = "#2C6EAA"
ORANGE = "#D97732"
GREEN = "#2A9D8F"
GREY = "#707070"
DARK = "#263238"


def configure_style() -> None:
    mpl.rcParams.update(
        {
            "font.family": "DejaVu Sans",
            "font.size": 7.2,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "axes.linewidth": 0.7,
            "lines.linewidth": 1.25,
            "lines.markersize": 3.7,
            "svg.fonttype": "none",
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.facecolor": "white",
        }
    )


def clean_axis(axis: plt.Axes, grid_axis: str = "y") -> None:
    axis.grid(axis=grid_axis, color="#E4E8EC", linewidth=0.55, zorder=0)
    axis.tick_params(direction="out", length=2.5, width=0.65)


def save_figure(fig: plt.Figure, stem: str) -> None:
    for extension in ("pdf", "svg"):
        fig.savefig(OUTPUT / f"{stem}.{extension}", bbox_inches="tight", pad_inches=0.04)
    fig.savefig(OUTPUT / f"{stem}.png", dpi=600, bbox_inches="tight", pad_inches=0.04)
    fig.savefig(
        OUTPUT / f"{stem}.tiff",
        dpi=600,
        bbox_inches="tight",
        pad_inches=0.04,
        pil_kwargs={"compression": "tiff_lzw"},
    )
    plt.close(fig)


def forest(axis: plt.Axes, frame: pd.DataFrame, order: list[str], key: str, xlabel: str) -> None:
    frame = frame.set_index(key).loc[order].reset_index()
    y = np.arange(len(frame))[::-1]
    for position, row in zip(y, frame.itertuples(index=False)):
        method = getattr(row, key)
        axis.errorbar(
            row.estimate,
            position,
            xerr=[[row.estimate - row.ci_low], [row.ci_high - row.estimate]],
            fmt="o",
            color=COLORS[method],
            capsize=2,
            markersize=4.5,
            linewidth=1.1,
        )
    axis.set_yticks(y, [SHORT[method] for method in order])
    axis.set_xlabel(xlabel)
    clean_axis(axis, "x")


def make_fig5() -> None:
    case = pd.read_csv(OOF_SOURCE / "case_level_metric_summary.csv")
    spatial = pd.read_csv(OOF_SOURCE / "spatial_metric_summary.csv")
    fig = plt.figure(figsize=(7.09, 5.95))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.03), hspace=0.52, wspace=0.58)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])
    forest(ax_a, case[case["metric"].eq("spearman")], METHOD_ORDER, "method", "OOF Spearman $\\rho$")
    ax_a.set_title("a  Case-level ambiguity ranking", loc="left", fontweight="bold")
    forest(ax_b, spatial[spatial["metric"].eq("spearman")], MAP_ORDER, "map_method", "Macro spatial Spearman $\\rho$")
    ax_b.set_title("b  Spatial disagreement localization", loc="left", fontweight="bold")
    for method in METHOD_ORDER:
        rows = [
            case[
                case["method"].eq(method)
                & case["metric"].eq(f"allocation_target_gain_{budget}pct")
            ].iloc[0]
            for budget in (10, 20, 30)
        ]
        x = np.array([10, 20, 30], dtype=float)
        estimate = np.array([row.estimate for row in rows], dtype=float)
        low = np.array([row.ci_low for row in rows], dtype=float)
        high = np.array([row.ci_high for row in rows], dtype=float)
        ax_c.plot(x, estimate, marker="o", color=COLORS[method], label=SHORT[method])
        ax_c.fill_between(x, low, high, color=COLORS[method], alpha=0.12, linewidth=0)
    ax_c.axhline(0, color=GREY, linewidth=0.75)
    ax_c.set_xticks([10, 20, 30])
    ax_c.set_xlabel("Prioritization budget (% of cases)")
    ax_c.set_ylabel("Mean rater-adjusted target enrichment")
    ax_c.set_title("c  OOF retrospective prioritization enrichment", loc="left", fontweight="bold")
    ax_c.legend(frameon=False, ncol=2, fontsize=7.0, loc="upper right")
    clean_axis(ax_c)
    fig.subplots_adjust(left=0.19, right=0.98, top=0.95, bottom=0.10)
    save_figure(fig, "Fig5_cmpb_oof_prioritization")
    case.to_csv(OUTPUT / "Fig5_case_level_source_data.csv", index=False)
    spatial.to_csv(OUTPUT / "Fig5_spatial_source_data.csv", index=False)


def filtered_allocation(path: Path) -> pd.DataFrame:
    frame = pd.read_csv(path)
    return frame.loc[frame["metric"].eq("utility_captured_fraction")].copy()


def plot_capture(axis: plt.Axes, frame: pd.DataFrame, title: str) -> None:
    specs = [("oracle", "Oracle upper bound", GREEN), ("model", "Model", BLUE), ("random", "Random", GREY)]
    for strategy, label, color in specs:
        subset = frame.loc[frame["strategy"].eq(strategy)].sort_values("budget")
        x = subset["budget"].to_numpy(float) * 100
        y = subset["estimate"].to_numpy(float)
        low = subset["ci_low"].to_numpy(float)
        high = subset["ci_high"].to_numpy(float)
        axis.plot(x, y, marker="o", color=color, label=label)
        axis.fill_between(x, low, high, color=color, alpha=0.12, linewidth=0)
    axis.set(
        xlabel="Prioritization budget (%)",
        ylabel="Observed utility captured fraction",
        title=title,
        xticks=[10, 20, 30],
        xlim=(8, 32),
        ylim=(0, 1.02),
    )
    axis.legend(frameon=False, loc="upper left")
    clean_axis(axis)


def plot_difference(
    axis: plt.Axes,
    validation: pd.DataFrame,
    reused_test: pd.DataFrame,
    title: str,
    ylim: tuple[float, float],
    validation_label: str,
) -> None:
    for frame, offset, color, label in (
        (validation, -0.7, BLUE, validation_label),
        (reused_test, 0.7, ORANGE, "Exploratory reused test"),
    ):
        subset = frame.loc[frame["strategy"].eq("model_minus_random")].sort_values("budget")
        x = subset["budget"].to_numpy(float) * 100 + offset
        y = subset["estimate"].to_numpy(float)
        errors = np.vstack((y - subset["ci_low"].to_numpy(float), subset["ci_high"].to_numpy(float) - y))
        axis.errorbar(x, y, yerr=errors, fmt="o-", color=color, capsize=2.2, linewidth=1.1, label=label)
    axis.axhline(0, color=DARK, linewidth=0.75)
    axis.set(
        xlabel="Prioritization budget (%)",
        ylabel="Model minus random",
        title=title,
        xticks=[10, 20, 30],
        xlim=(7, 33),
        ylim=ylim,
    )
    axis.legend(frameon=False, loc="upper left")
    clean_axis(axis)


def make_fig6_and_supplement() -> None:
    validation_all = filtered_allocation(ALLOCATION_SOURCE / "resource_allocation_all_validation.csv")
    validation_multi = filtered_allocation(ALLOCATION_SOURCE / "resource_allocation_multimask_validation.csv")
    reused_all = filtered_allocation(REUSED_TEST_SOURCE / "reused_test_resource_allocation.csv")
    reused_multi = filtered_allocation(REUSED_TEST_SOURCE / "reused_test_multimask_resource_allocation.csv")

    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.75))
    plot_capture(axes[0], validation_all, "a  Model-selection ambiguity-burden capture ($n=359$)")
    plot_capture(axes[1], validation_multi, "b  Model-selection third-annotation capture ($n=50$)")
    fig.subplots_adjust(wspace=0.35, left=0.09, right=0.99, top=0.88, bottom=0.20)
    save_figure(fig, "Fig6_cmpb_validation_prioritization")

    fig, axes = plt.subplots(1, 2, figsize=(7.09, 2.75))
    plot_difference(
        axes[0], validation_all, reused_all, "a  All-case ambiguity-burden gain", (-0.04, 0.37), "Model-selection validation"
    )
    plot_difference(
        axes[1], validation_multi, reused_multi, "b  Third-annotation-value gain", (-0.23, 0.48), "Validation ($n=50$)"
    )
    fig.subplots_adjust(wspace=0.35, left=0.09, right=0.99, top=0.88, bottom=0.20)
    save_figure(fig, "FigS1_cmpb_exploratory_reused_test")

    validation_all.to_csv(OUTPUT / "Fig6_validation_all_case_source_data.csv", index=False)
    validation_multi.to_csv(OUTPUT / "Fig6_validation_third_annotation_source_data.csv", index=False)
    reused_all.to_csv(OUTPUT / "FigS1_reused_test_all_case_source_data.csv", index=False)
    reused_multi.to_csv(OUTPUT / "FigS1_reused_test_third_annotation_source_data.csv", index=False)


def main() -> int:
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite prior output: {OUTPUT}")
    OUTPUT.mkdir(parents=True)
    configure_style()
    make_fig5()
    make_fig6_and_supplement()
    (OUTPUT / "README.md").write_text(
        "# CMPB prioritization figure revision\n\n"
        "Core conclusion: grouped nested OOF results are the principal comparison; "
        "model-selection budget curves are retrospective supporting evidence; the "
        "historically opened test role is supplementary and exploratory.\n\n"
        "No data, estimates, intervals, or statistical methods were changed. "
        "Only wording, panel hierarchy, and output placement were revised.\n",
        encoding="utf-8",
    )
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
