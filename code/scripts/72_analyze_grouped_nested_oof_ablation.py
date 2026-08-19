"""Aggregate and analyze the frozen grouped nested OOF ablation experiment."""

from __future__ import annotations

import hashlib
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import (
    average_precision_score,
    mean_absolute_error,
    r2_score,
    roc_auc_score,
)


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "data" / "experiments" / "major_revision"
MODEL_ROOT = EXPERIMENT_ROOT / "stage_q_grouped_nested_oof_ablation_models"
PROTOCOL_ROOT = (
    EXPERIMENT_ROOT
    / "stage_o_frozen_spatial_ablation_grouped_nested_oof_protocol"
)
OUTPUT = (
    EXPERIMENT_ROOT
    / "stage_r_grouped_nested_oof_ablation_analysis_formal_v2"
)
MANIFEST = PROTOCOL_ROOT / "non_test_grouped_nested_oof_manifest.csv"
BOOTSTRAP_REPLICATES = 2000
SEED = 2026072403
BUDGETS = (0.10, 0.20, 0.30)

RUNS = {
    0: {
        "direct_image_regression": "direct_image_regression_formal_v2",
        "rater_conditioned_full": "rater_conditioned_full_formal_v1",
        "rater_conditioned_annotator_only": (
            "rater_conditioned_annotator_only_formal_v1"
        ),
        "unconditioned_mc_dropout_segmentation": (
            "unconditioned_mc_dropout_segmentation_formal_v1"
        ),
    },
    1: {
        "direct_image_regression": "direct_image_regression_formal_v1",
        "rater_conditioned_full": "rater_conditioned_full_formal_v1",
        "rater_conditioned_annotator_only": (
            "rater_conditioned_annotator_only_formal_v1"
        ),
        "unconditioned_mc_dropout_segmentation": (
            "unconditioned_mc_dropout_segmentation_formal_v2"
        ),
    },
    2: {
        "direct_image_regression": "direct_image_regression_formal_v1",
        "rater_conditioned_full": "rater_conditioned_full_formal_v1",
        "rater_conditioned_annotator_only": (
            "rater_conditioned_annotator_only_formal_v1"
        ),
        "unconditioned_mc_dropout_segmentation": (
            "unconditioned_mc_dropout_segmentation_formal_v2"
        ),
    },
}

METHOD_LABELS = {
    "direct_image_regression": "Direct image regression",
    "rater_conditioned_full": "Rater-conditioned (annotator+tool+skill)",
    "rater_conditioned_annotator_only": "Rater-conditioned (annotator only)",
    "unconditioned_mc_dropout_segmentation": "Unconditioned MC-dropout U-Net",
}
MAP_LABELS = {
    "rater_conditioned_full": "Full rater-conditioned variance",
    "rater_conditioned_full_mean_entropy": "Full-model mean probability entropy",
    "rater_conditioned_annotator_only": "Annotator-only variance",
    "unconditioned_mc_dropout_segmentation": "MC-dropout variance",
}
COLORS = {
    "direct_image_regression": "#0072B2",
    "rater_conditioned_full": "#D55E00",
    "rater_conditioned_annotator_only": "#009E73",
    "unconditioned_mc_dropout_segmentation": "#CC79A7",
    "rater_conditioned_full_mean_entropy": "#E69F00",
}


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def holm_adjust(p_values: list[float]) -> list[float]:
    order = np.argsort(p_values)
    adjusted = np.empty(len(p_values), dtype=float)
    running = 0.0
    total = len(p_values)
    for rank, index in enumerate(order):
        candidate = min(1.0, (total - rank) * p_values[index])
        running = max(running, candidate)
        adjusted[index] = running
    return adjusted.tolist()


def two_sided_bootstrap_p(values: np.ndarray) -> float:
    return float(
        min(1.0, 2.0 * min((values <= 0).mean(), (values >= 0).mean()))
    )


def case_metrics(
    target: np.ndarray,
    prediction: np.ndarray,
    high: np.ndarray,
) -> dict[str, float]:
    return {
        "spearman": float(stats.spearmanr(prediction, target).statistic),
        "mae": float(mean_absolute_error(target, prediction)),
        "r_squared": float(r2_score(target, prediction)),
        "auroc_high_quartile": float(roc_auc_score(high, prediction)),
        "average_precision_high_quartile": float(
            average_precision_score(high, prediction)
        ),
    }


def allocation_metrics(
    target: np.ndarray,
    prediction: np.ndarray,
    high: np.ndarray,
) -> dict[str, float]:
    result: dict[str, float] = {}
    order = np.argsort(-prediction, kind="stable")
    baseline_mean = float(target.mean())
    total_high = int(high.sum())
    for budget in BUDGETS:
        count = max(1, int(math.ceil(budget * len(target))))
        selected = order[:count]
        key = f"{int(100 * budget)}pct"
        result[f"allocation_target_gain_{key}"] = float(
            target[selected].mean() - baseline_mean
        )
        result[f"allocation_high_case_recall_{key}"] = float(
            high[selected].sum() / total_high
        )
        result[f"allocation_high_case_precision_{key}"] = float(
            high[selected].mean()
        )
    return result


def load_and_audit() -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    manifest = pd.read_csv(MANIFEST, dtype=str).fillna("")
    prediction_frames: list[pd.DataFrame] = []
    spatial_frames: list[pd.DataFrame] = []
    run_rows: list[dict[str, object]] = []
    expected = {0: 718, 1: 718, 2: 719}
    for fold, methods in RUNS.items():
        target_reference: pd.Series | None = None
        id_reference: set[str] | None = None
        for method, directory in methods.items():
            run_dir = MODEL_ROOT / f"outer_fold_{fold}" / directory
            required = [
                run_dir / "run_config.json",
                run_dir / "model_best.pt",
                run_dir / "outer_test_predictions.csv",
                run_dir / "fold_specific_targets.csv",
            ]
            missing = [str(path) for path in required if not path.exists()]
            if missing:
                raise FileNotFoundError(f"Missing formal outputs: {missing}")
            predictions = pd.read_csv(run_dir / "outer_test_predictions.csv")
            if len(predictions) != expected[fold]:
                raise ValueError(f"Unexpected cases in {run_dir}: {len(predictions)}")
            if predictions["isic_id"].duplicated().any():
                raise ValueError(f"Duplicate outer predictions in {run_dir}")
            predictions["outer_fold"] = fold
            predictions["method"] = method
            prediction_frames.append(predictions)
            current_ids = set(predictions["isic_id"])
            current_target = predictions.set_index("isic_id")[
                "rater_adjusted_boundary_disagreement"
            ].sort_index()
            if id_reference is None:
                id_reference = current_ids
                target_reference = current_target
            else:
                if current_ids != id_reference:
                    raise ValueError(f"Method case sets differ in outer fold {fold}")
                assert target_reference is not None
                if not np.allclose(
                    current_target.loc[target_reference.index],
                    target_reference,
                    atol=1e-12,
                    rtol=0,
                ):
                    raise ValueError(f"Fold-specific targets differ across methods: {fold}")
            spatial_path = run_dir / "outer_test_spatial_metrics.csv"
            if spatial_path.exists():
                spatial = pd.read_csv(spatial_path)
                spatial["outer_fold"] = fold
                spatial_frames.append(spatial)
            config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
            history_path = run_dir / "training_history.csv"
            history = pd.read_csv(history_path)
            best_epoch = config.get("training_result", {}).get("best_epoch")
            if best_epoch is None:
                checkpoint_epoch = config.get("checkpoint_epoch")
                best_epoch = checkpoint_epoch if checkpoint_epoch is not None else np.nan
            run_rows.append(
                {
                    "outer_fold": fold,
                    "method": method,
                    "formal_directory": str(run_dir.relative_to(ROOT)),
                    "n_outer_test": len(predictions),
                    "training_epochs": len(history),
                    "best_epoch": best_epoch,
                    "prediction_sha256": sha256_file(
                        run_dir / "outer_test_predictions.csv"
                    ),
                    "run_config_sha256": sha256_file(run_dir / "run_config.json"),
                    "manual_masks_used_for_model_inference": bool(
                        config.get(
                            "outer_test_manual_masks_used_for_model_inference",
                            False,
                        )
                    ),
                    "outer_test_target_used_for_model_selection": bool(
                        config.get(
                            "outer_test_target_used_for_model_selection", False
                        )
                    ),
                }
            )
    predictions = pd.concat(prediction_frames, ignore_index=True)
    spatial = pd.concat(spatial_frames, ignore_index=True)
    runs = pd.DataFrame(run_rows)
    if runs["manual_masks_used_for_model_inference"].any():
        raise RuntimeError("At least one run used manual masks for model inference.")
    if runs["outer_test_target_used_for_model_selection"].any():
        raise RuntimeError("At least one run used outer-test target for selection.")
    for method, frame in predictions.groupby("method"):
        if len(frame) != 2155 or frame["isic_id"].nunique() != 2155:
            raise ValueError(f"Incomplete OOF method: {method}")
    method_sets = [
        set(frame["isic_id"]) for _, frame in predictions.groupby("method")
    ]
    if any(ids != method_sets[0] for ids in method_sets[1:]):
        raise ValueError("OOF case sets differ across methods.")
    manifest_ids = set(manifest["isic_id"])
    if method_sets[0] != manifest_ids:
        raise ValueError("OOF predictions do not cover the frozen non-test cohort.")
    return predictions, spatial, runs


def case_bootstrap(
    wide: pd.DataFrame,
    threshold: float,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    methods = list(METHOD_LABELS)
    group_indices = [
        indices.to_numpy()
        for _, indices in wide.reset_index(drop=True).groupby("group_id").groups.items()
    ]
    n_groups = len(group_indices)
    rng = np.random.default_rng(SEED)
    replicate_rows: list[dict[str, object]] = []
    for replicate in range(BOOTSTRAP_REPLICATES):
        sampled_groups = rng.integers(0, n_groups, size=n_groups)
        indices = np.concatenate([group_indices[index] for index in sampled_groups])
        target = wide["target"].to_numpy()[indices]
        high = (target >= threshold).astype(int)
        for method in methods:
            prediction = wide[method].to_numpy()[indices]
            values = {
                **case_metrics(target, prediction, high),
                **allocation_metrics(target, prediction, high),
            }
            replicate_rows.append(
                {"replicate": replicate, "method": method, **values}
            )
    replicates = pd.DataFrame(replicate_rows)
    target = wide["target"].to_numpy()
    high = (target >= threshold).astype(int)
    point_rows: list[dict[str, object]] = []
    for method in methods:
        prediction = wide[method].to_numpy()
        point_rows.append(
            {
                "method": method,
                **case_metrics(target, prediction, high),
                **allocation_metrics(target, prediction, high),
            }
        )
    points = pd.DataFrame(point_rows)
    metric_columns = [
        column
        for column in points.columns
        if column not in {"method"}
    ]
    summary_rows: list[dict[str, object]] = []
    for row in points.itertuples(index=False):
        method_replicates = replicates[replicates["method"].eq(row.method)]
        for metric in metric_columns:
            summary_rows.append(
                {
                    "method": row.method,
                    "method_label": METHOD_LABELS[row.method],
                    "metric": metric,
                    "estimate": float(getattr(row, metric)),
                    "ci_low": float(method_replicates[metric].quantile(0.025)),
                    "ci_high": float(method_replicates[metric].quantile(0.975)),
                    "n_cases": len(wide),
                    "n_groups": wide["group_id"].nunique(),
                }
            )
    summary = pd.DataFrame(summary_rows)
    contrast_rows: list[dict[str, object]] = []
    reference = "rater_conditioned_full"
    primary_metrics = ["spearman", "mae", "auroc_high_quartile"]
    for metric in primary_metrics:
        pivot = replicates.pivot(
            index="replicate", columns="method", values=metric
        )
        point_lookup = points.set_index("method")[metric]
        for comparator in methods:
            if comparator == reference:
                continue
            differences = (pivot[reference] - pivot[comparator]).to_numpy()
            contrast_rows.append(
                {
                    "metric": metric,
                    "contrast": f"{reference}-minus-{comparator}",
                    "reference": reference,
                    "comparator": comparator,
                    "point_difference": float(
                        point_lookup[reference] - point_lookup[comparator]
                    ),
                    "ci_low": float(np.quantile(differences, 0.025)),
                    "ci_high": float(np.quantile(differences, 0.975)),
                    "p_value": two_sided_bootstrap_p(differences),
                }
            )
    contrasts = pd.DataFrame(contrast_rows)
    for metric, indices in contrasts.groupby("metric").groups.items():
        adjusted = holm_adjust(
            contrasts.loc[indices, "p_value"].astype(float).tolist()
        )
        contrasts.loc[indices, "holm_adjusted_p_value"] = adjusted
    return summary, contrasts, replicates


def spatial_bootstrap(
    spatial: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    metrics = [
        "spearman",
        "average_precision",
        "auroc",
        "average_precision_lift",
        "top10_mass_capture",
        "top20_mass_capture",
    ]
    methods = list(MAP_LABELS)
    point = spatial.groupby("map_method")[metrics].mean()
    grouped = (
        spatial.groupby(["map_method", "group_id"])[metrics]
        .agg(["sum", "count"])
    )
    group_ids = sorted(spatial["group_id"].unique())
    rng = np.random.default_rng(SEED + 1)
    replicate_rows: list[dict[str, object]] = []
    for replicate in range(BOOTSTRAP_REPLICATES):
        sampled = rng.choice(group_ids, size=len(group_ids), replace=True)
        for method in methods:
            method_grouped = grouped.loc[method]
            sampled_frame = method_grouped.loc[sampled]
            values = {}
            for metric in metrics:
                values[metric] = float(
                    sampled_frame[(metric, "sum")].sum()
                    / sampled_frame[(metric, "count")].sum()
                )
            replicate_rows.append(
                {"replicate": replicate, "map_method": method, **values}
            )
    replicates = pd.DataFrame(replicate_rows)
    summary_rows: list[dict[str, object]] = []
    for method in methods:
        frame = replicates[replicates["map_method"].eq(method)]
        for metric in metrics:
            summary_rows.append(
                {
                    "map_method": method,
                    "map_method_label": MAP_LABELS[method],
                    "metric": metric,
                    "estimate": float(point.loc[method, metric]),
                    "ci_low": float(frame[metric].quantile(0.025)),
                    "ci_high": float(frame[metric].quantile(0.975)),
                    "n_cases": int(
                        spatial[spatial["map_method"].eq(method)]["isic_id"].nunique()
                    ),
                    "n_groups": int(
                        spatial[spatial["map_method"].eq(method)]["group_id"].nunique()
                    ),
                }
            )
    summary = pd.DataFrame(summary_rows)
    reference = "rater_conditioned_full"
    contrast_rows: list[dict[str, object]] = []
    for metric in ("spearman", "average_precision"):
        pivot = replicates.pivot(
            index="replicate", columns="map_method", values=metric
        )
        for comparator in methods:
            if comparator == reference:
                continue
            differences = (pivot[reference] - pivot[comparator]).to_numpy()
            contrast_rows.append(
                {
                    "metric": metric,
                    "contrast": f"{reference}-minus-{comparator}",
                    "reference": reference,
                    "comparator": comparator,
                    "point_difference": float(
                        point.loc[reference, metric] - point.loc[comparator, metric]
                    ),
                    "ci_low": float(np.quantile(differences, 0.025)),
                    "ci_high": float(np.quantile(differences, 0.975)),
                    "p_value": two_sided_bootstrap_p(differences),
                }
            )
    contrasts = pd.DataFrame(contrast_rows)
    for metric, indices in contrasts.groupby("metric").groups.items():
        contrasts.loc[indices, "holm_adjusted_p_value"] = holm_adjust(
            contrasts.loc[indices, "p_value"].astype(float).tolist()
        )
    return summary, contrasts


def save_figures(
    wide: pd.DataFrame,
    case_summary: pd.DataFrame,
    spatial_summary: pd.DataFrame,
    figure_dir: Path,
) -> None:
    plt.rcParams.update(
        {
            "font.family": "Arial",
            "font.size": 9,
            "axes.spines.top": False,
            "axes.spines.right": False,
            "figure.dpi": 150,
            "savefig.dpi": 300,
        }
    )
    figure_dir.mkdir(parents=True, exist_ok=True)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for axis, metric, title in (
        (axes[0], "spearman", "Case-level ranking"),
        (axes[1], "mae", "Case-level absolute error"),
    ):
        frame = case_summary[case_summary["metric"].eq(metric)].copy()
        frame["y"] = np.arange(len(frame))[::-1]
        for row in frame.itertuples(index=False):
            axis.errorbar(
                row.estimate,
                row.y,
                xerr=[[row.estimate - row.ci_low], [row.ci_high - row.estimate]],
                fmt="o",
                color=COLORS[row.method],
                capsize=2,
            )
        axis.set_yticks(frame["y"])
        axis.set_yticklabels(frame["method_label"])
        axis.set_title(title)
        axis.set_xlabel("Spearman ρ" if metric == "spearman" else "MAE")
        axis.grid(axis="x", color="#DDDDDD", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(figure_dir / "case_level_oof_performance.png", bbox_inches="tight")
    fig.savefig(figure_dir / "case_level_oof_performance.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(7.2, 3.2))
    for axis, metric, title in (
        (axes[0], "spearman", "Spatial correspondence"),
        (axes[1], "average_precision", "Disagreement-pixel detection"),
    ):
        frame = spatial_summary[spatial_summary["metric"].eq(metric)].copy()
        frame["y"] = np.arange(len(frame))[::-1]
        for row in frame.itertuples(index=False):
            axis.errorbar(
                row.estimate,
                row.y,
                xerr=[[row.estimate - row.ci_low], [row.ci_high - row.estimate]],
                fmt="o",
                color=COLORS[row.map_method],
                capsize=2,
            )
        axis.set_yticks(frame["y"])
        axis.set_yticklabels(frame["map_method_label"])
        axis.set_title(title)
        axis.set_xlabel("Macro mean Spearman ρ" if metric == "spearman" else "Macro mean AUPRC")
        axis.grid(axis="x", color="#DDDDDD", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(figure_dir / "spatial_oof_performance.png", bbox_inches="tight")
    fig.savefig(figure_dir / "spatial_oof_performance.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axes = plt.subplots(2, 2, figsize=(7.2, 6.4), sharex=True, sharey=True)
    target = wide["target"].to_numpy()
    for axis, method in zip(axes.flat, METHOD_LABELS):
        axis.hexbin(
            wide[method],
            target,
            gridsize=35,
            mincnt=1,
            cmap="Blues",
            linewidths=0,
        )
        axis.plot([0, 1], [0, 1], "--", color="#777777", linewidth=0.8)
        rho = stats.spearmanr(wide[method], target).statistic
        axis.set_title(f"{METHOD_LABELS[method]}\nρ={rho:.3f}")
        axis.set_xlim(0, 1)
        axis.set_ylim(0, 1)
    for axis in axes[:, 0]:
        axis.set_ylabel("Fold-specific target")
    for axis in axes[-1, :]:
        axis.set_xlabel("OOF prediction")
    fig.tight_layout()
    fig.savefig(figure_dir / "case_level_oof_hexbin.png", bbox_inches="tight")
    fig.savefig(figure_dir / "case_level_oof_hexbin.pdf", bbox_inches="tight")
    plt.close(fig)

    fig, axis = plt.subplots(figsize=(5.6, 3.4))
    for method in METHOD_LABELS:
        rows = []
        for budget in BUDGETS:
            metric = f"allocation_target_gain_{int(100 * budget)}pct"
            row = case_summary[
                case_summary["method"].eq(method)
                & case_summary["metric"].eq(metric)
            ].iloc[0]
            rows.append(row)
        axis.plot(
            [100 * value for value in BUDGETS],
            [row["estimate"] for row in rows],
            marker="o",
            label=METHOD_LABELS[method],
            color=COLORS[method],
        )
        axis.fill_between(
            [100 * value for value in BUDGETS],
            [row["ci_low"] for row in rows],
            [row["ci_high"] for row in rows],
            color=COLORS[method],
            alpha=0.12,
        )
    axis.axhline(0, color="#777777", linewidth=0.8)
    axis.set_xlabel("Annotation budget (% of cases)")
    axis.set_ylabel("Mean target enrichment over cohort")
    axis.set_xticks([10, 20, 30])
    axis.legend(frameon=False, fontsize=8)
    axis.grid(axis="y", color="#DDDDDD", linewidth=0.6)
    fig.tight_layout()
    fig.savefig(figure_dir / "oof_allocation_enrichment.png", bbox_inches="tight")
    fig.savefig(figure_dir / "oof_allocation_enrichment.pdf", bbox_inches="tight")
    plt.close(fig)


def format_ci(row: pd.Series, digits: int = 3) -> str:
    return (
        f"{row['estimate']:.{digits}f} "
        f"({row['ci_low']:.{digits}f}–{row['ci_high']:.{digits}f})"
    )


def markdown_table(frame: pd.DataFrame) -> str:
    columns = list(frame.columns)
    header = "| " + " | ".join(str(column) for column in columns) + " |"
    divider = "|" + "|".join("---" for _ in columns) + "|"
    rows = [header, divider]
    for record in frame.itertuples(index=False, name=None):
        values = []
        for value in record:
            if isinstance(value, (float, np.floating)):
                values.append(f"{float(value):.6g}")
            else:
                values.append(str(value))
        rows.append("| " + " | ".join(values) + " |")
    return "\n".join(rows)


def main() -> int:
    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(f"Refusing to overwrite analysis: {OUTPUT}")
    OUTPUT.mkdir(parents=True, exist_ok=True)
    figure_dir = OUTPUT / "figures"
    predictions, spatial, runs = load_and_audit()
    runs.to_csv(OUTPUT / "formal_run_whitelist_and_audit.csv", index=False)
    predictions.to_csv(OUTPUT / "all_oof_predictions_long.csv", index=False)
    spatial.to_csv(OUTPUT / "all_oof_spatial_metrics_long.csv", index=False)

    target_frame = (
        predictions[
            predictions["method"].eq("direct_image_regression")
        ][
            [
                "isic_id",
                "group_id",
                "outer_fold",
                "rater_adjusted_boundary_disagreement",
            ]
        ]
        .rename(columns={"rater_adjusted_boundary_disagreement": "target"})
        .sort_values("isic_id")
    )
    wide = target_frame.copy()
    for method in METHOD_LABELS:
        method_frame = predictions[predictions["method"].eq(method)][
            ["isic_id", "predicted_disagreement"]
        ].rename(columns={"predicted_disagreement": method})
        wide = wide.merge(method_frame, on="isic_id", validate="one_to_one")
    threshold = float(wide["target"].quantile(0.75))
    wide["high_target"] = wide["target"].ge(threshold)
    wide.to_csv(OUTPUT / "all_oof_predictions_wide.csv", index=False)

    case_summary, case_contrasts, case_replicates = case_bootstrap(
        wide, threshold
    )
    case_summary.to_csv(OUTPUT / "case_level_metric_summary.csv", index=False)
    case_contrasts.to_csv(
        OUTPUT / "case_level_paired_method_contrasts.csv", index=False
    )
    case_replicates.to_csv(
        OUTPUT / "case_level_group_bootstrap_replicates.csv.gz",
        index=False,
        compression="gzip",
    )
    spatial_summary, spatial_contrasts = spatial_bootstrap(spatial)
    spatial_summary.to_csv(OUTPUT / "spatial_metric_summary.csv", index=False)
    spatial_contrasts.to_csv(
        OUTPUT / "spatial_paired_method_contrasts.csv", index=False
    )
    save_figures(wide, case_summary, spatial_summary, figure_dir)

    primary_case = case_summary[
        case_summary["metric"].isin(["spearman", "mae", "auroc_high_quartile"])
    ].copy()
    primary_spatial = spatial_summary[
        spatial_summary["metric"].isin(["spearman", "average_precision"])
    ].copy()
    report_lines = [
        "# Grouped nested out-of-fold ablation analysis",
        "",
        "## Design and integrity",
        "",
        (
            f"The analysis contains {len(wide):,} images in "
            f"{wide['group_id'].nunique():,} frozen groups. Each image appears once "
            "as outer test in one of three grouped folds. The previously opened "
            "held-out test is excluded. Rater-effect coefficients were re-estimated "
            "from outer-training mask pairs only within every fold."
        ),
        "",
        "All 12 formal runs passed the prediction-count audit. No run read a manual "
        "mask during model inference or used an outer-test target for model selection.",
        "",
        "## Case-level OOF results",
        "",
        "| Method | Spearman ρ (95% CI) | MAE (95% CI) | High-target AUROC (95% CI) |",
        "|---|---:|---:|---:|",
    ]
    for method in METHOD_LABELS:
        rows = primary_case[primary_case["method"].eq(method)].set_index("metric")
        report_lines.append(
            f"| {METHOD_LABELS[method]} | {format_ci(rows.loc['spearman'])} | "
            f"{format_ci(rows.loc['mae'])} | "
            f"{format_ci(rows.loc['auroc_high_quartile'])} |"
        )
    report_lines.extend(
        [
            "",
            "## Spatial OOF results",
            "",
            "| Spatial map | Macro Spearman ρ (95% CI) | Macro AUPRC (95% CI) |",
            "|---|---:|---:|",
        ]
    )
    for method in MAP_LABELS:
        rows = primary_spatial[
            primary_spatial["map_method"].eq(method)
        ].set_index("metric")
        report_lines.append(
            f"| {MAP_LABELS[method]} | {format_ci(rows.loc['spearman'])} | "
            f"{format_ci(rows.loc['average_precision'])} |"
        )
    case_rho = primary_case[primary_case["metric"].eq("spearman")].set_index("method")
    spatial_rho = primary_spatial[
        primary_spatial["metric"].eq("spearman")
    ].set_index("map_method")
    best_case = case_rho["estimate"].idxmax()
    best_spatial = spatial_rho["estimate"].idxmax()
    report_lines.extend(
        [
            "",
            "## Interpretation under the frozen claim rule",
            "",
            (
                f"The highest case-level OOF rank correlation was obtained by "
                f"**{METHOD_LABELS[best_case]}** "
                f"(ρ={case_rho.loc[best_case, 'estimate']:.3f})."
            ),
            (
                f"The highest macro spatial rank correlation was obtained by "
                f"**{MAP_LABELS[best_spatial]}** "
                f"(ρ={spatial_rho.loc[best_spatial, 'estimate']:.3f})."
            ),
            (
                "The manuscript must not claim superiority of full rater conditioning "
                "unless its paired contrasts against both direct regression and the "
                "probabilistic segmentation baseline support that statement. The "
                "method should otherwise be presented as a quantitative feasibility "
                "framework for spatial ambiguity localization and annotation triage."
            ),
        ]
    )
    (OUTPUT / "analysis-report.md").write_text(
        "\n".join(report_lines) + "\n", encoding="utf-8"
    )

    stats_lines = [
        "# Statistical appendix",
        "",
        f"- Bootstrap replicates: {BOOTSTRAP_REPLICATES:,}",
        "- Resampling unit: frozen group_id (cluster bootstrap)",
        "- Confidence interval: percentile 95%",
        "- Case-level primary endpoint: OOF Spearman correlation",
        "- Spatial primary endpoints: per-case within-boundary-band Spearman and AUPRC, macro-averaged",
        f"- High-target threshold: OOF target 75th percentile = {threshold:.6f}",
        "- Multiplicity: Holm adjustment within each endpoint family",
        "",
        "## Case-level paired contrasts",
        "",
        markdown_table(case_contrasts),
        "",
        "## Spatial paired contrasts",
        "",
        markdown_table(spatial_contrasts),
        "",
        "Exact source tables are stored as CSV; compressed bootstrap replicates are retained.",
    ]
    (OUTPUT / "stats-appendix.md").write_text(
        "\n".join(stats_lines) + "\n", encoding="utf-8"
    )
    catalog = """# Figure catalog

1. `case_level_oof_performance`: forest plots for case-level Spearman and MAE.
2. `spatial_oof_performance`: forest plots for macro spatial Spearman and AUPRC.
3. `case_level_oof_hexbin`: fold-specific target versus OOF prediction for four methods.
4. `oof_allocation_enrichment`: target enrichment at 10%, 20%, and 30% annotation budgets.

PNG files are intended for manuscript review; vector PDF versions are retained
for final LaTeX assembly.
"""
    (OUTPUT / "figure-catalog.md").write_text(catalog, encoding="utf-8")
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256_file(Path(__file__)),
        "frozen_protocol_sha256": sha256_file(
            PROTOCOL_ROOT / "frozen_protocol.json"
        ),
        "n_images": len(wide),
        "n_groups": int(wide["group_id"].nunique()),
        "outer_folds": 3,
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_seed": SEED,
        "high_target_threshold": threshold,
        "formal_run_directories": RUNS,
        "previously_opened_held_out_test_used": False,
    }
    (OUTPUT / "analysis_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"Analysis written to {OUTPUT}")
    print(
        primary_case[
            ["method_label", "metric", "estimate", "ci_low", "ci_high"]
        ].to_string(index=False)
    )
    print(
        primary_spatial[
            ["map_method_label", "metric", "estimate", "ci_low", "ci_high"]
        ].to_string(index=False)
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
