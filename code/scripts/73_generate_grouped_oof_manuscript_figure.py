"""Generate the grouped-nested-OOF manuscript figure from frozen tables."""

from __future__ import annotations

from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SOURCE = (
    ROOT
    / "data"
    / "experiments"
    / "major_revision"
    / "stage_r_grouped_nested_oof_ablation_analysis_formal_v2"
)
OUTPUT = (
    ROOT
    / "manuscript"
    / "figures"
    / "major_revision"
    / "spatial_ambiguity_python_v7_oof"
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


def forest(
    axis: plt.Axes,
    frame: pd.DataFrame,
    order: list[str],
    key: str,
    xlabel: str,
) -> None:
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
            markersize=5,
            linewidth=1.2,
        )
    axis.set_yticks(y)
    axis.set_yticklabels([SHORT[method] for method in order])
    axis.set_xlabel(xlabel)
    axis.grid(axis="x", color="#DDDDDD", linewidth=0.6)


def main() -> int:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite manuscript figure: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    case = pd.read_csv(SOURCE / "case_level_metric_summary.csv")
    spatial = pd.read_csv(SOURCE / "spatial_metric_summary.csv")
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 8.5,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 400,
        }
    )
    fig = plt.figure(figsize=(7.2, 6.4))
    grid = fig.add_gridspec(2, 2, height_ratios=(1, 1.05), hspace=0.48, wspace=0.55)
    ax_a = fig.add_subplot(grid[0, 0])
    ax_b = fig.add_subplot(grid[0, 1])
    ax_c = fig.add_subplot(grid[1, :])

    forest(
        ax_a,
        case[case["metric"].eq("spearman")],
        METHOD_ORDER,
        "method",
        "OOF Spearman ρ",
    )
    ax_a.set_title("a  Case-level ambiguity ranking", loc="left", fontweight="bold")
    forest(
        ax_b,
        spatial[spatial["metric"].eq("spearman")],
        MAP_ORDER,
        "map_method",
        "Macro spatial Spearman ρ",
    )
    ax_b.set_title("b  Spatial disagreement localization", loc="left", fontweight="bold")

    for method in METHOD_ORDER:
        rows = []
        for budget in (10, 20, 30):
            rows.append(
                case[
                    case["method"].eq(method)
                    & case["metric"].eq(f"allocation_target_gain_{budget}pct")
                ].iloc[0]
            )
        ax_c.plot(
            [10, 20, 30],
            [row["estimate"] for row in rows],
            marker="o",
            color=COLORS[method],
            label=SHORT[method],
            linewidth=1.5,
        )
        ax_c.fill_between(
            [10, 20, 30],
            [row["ci_low"] for row in rows],
            [row["ci_high"] for row in rows],
            color=COLORS[method],
            alpha=0.12,
        )
    ax_c.axhline(0, color="#777777", linewidth=0.8)
    ax_c.set_xticks([10, 20, 30])
    ax_c.set_xlabel("Additional-annotation budget (% of cases)")
    ax_c.set_ylabel("Mean rater-adjusted target enrichment")
    ax_c.set_title("c  OOF annotation-allocation enrichment", loc="left", fontweight="bold")
    ax_c.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    ax_c.legend(frameon=False, ncol=2, fontsize=8, loc="upper right")
    fig.subplots_adjust(left=0.19, right=0.98, top=0.96, bottom=0.09)
    fig.savefig(OUTPUT / "figure_6_grouped_nested_oof.png", bbox_inches="tight")
    fig.savefig(OUTPUT / "figure_6_grouped_nested_oof.pdf", bbox_inches="tight")
    print(f"Wrote {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
