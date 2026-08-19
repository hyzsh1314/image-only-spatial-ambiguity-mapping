"""Evaluate spatial ambiguity prediction and multi-annotation resource allocation.

This Stage L script is intentionally validation-only.  It aggregates completed
Stage K seeds, evaluates resolution-invariant and rater-adjusted disagreement
targets, and simulates allocation of additional annotations.  Independent
calibration and held-out test oracle targets are never loaded.

Two resource-allocation analyses are reported:

1. Ambiguity-burden capture over all validation images.
2. Empirical value of a third annotation among validation images with at least
   three human masks, measured by the reduction in distance between an initial
   two-reader soft consensus and the all-reader soft consensus.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import stats


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data"
STAGE_K_ROOT = (
    DATA_ROOT
    / "experiments"
    / "major_revision"
    / "stage_k_rater_conditioned_probabilistic_segmentation"
)
DEFAULT_TARGETS = (
    DATA_ROOT
    / "experiments"
    / "major_revision"
    / "stage_j_resolution_invariant_rater_targets"
    / "image_level_rater_adjusted_targets.csv"
)
DEFAULT_SEG_METADATA = (
    DATA_ROOT / "raw" / "ima_plus_plus" / "seg_metadata_multiannotator_subset.csv"
)
DEFAULT_MASK_DIR = DATA_ROOT / "raw" / "ima_plus_plus" / "segs"
DEFAULT_OUTPUT = (
    DATA_ROOT
    / "experiments"
    / "major_revision"
    / "stage_l_spatial_ambiguity_resource_allocation_validation"
)
TRAIN_SPLIT = "training"
VAL_SPLIT = "model_selection_validation"
PRIMARY_TARGET = "rater_adjusted_boundary_disagreement"
SECONDARY_TARGET = "rater_adjusted_segmentation_disagreement"
PRIMARY_PREDICTOR = "predicted_boundary_disagreement_from_profiles"
PREDICTOR_COLUMNS = (
    PRIMARY_PREDICTOR,
    "predicted_boundary_disagreement_direct_head",
    "mean_spatial_probability_variance",
    "q95_spatial_probability_variance",
    "predicted_segmentation_disagreement_from_profiles",
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--run-dir",
        action="append",
        type=Path,
        help="Completed Stage K seed directory. Repeat for multiple seeds.",
    )
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--seg-metadata", type=Path, default=DEFAULT_SEG_METADATA)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260730)
    parser.add_argument("--canvas-size", type=int, default=256)
    parser.add_argument(
        "--budgets",
        nargs="+",
        type=float,
        default=(0.10, 0.20, 0.30),
    )
    parser.add_argument("--minimum-completed-seeds", type=int, default=3)
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def ensure_empty_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite non-empty formal output: {path}")
    path.mkdir(parents=True, exist_ok=True)


def discover_completed_runs(explicit: list[Path] | None) -> list[Path]:
    candidates = explicit or sorted(STAGE_K_ROOT.glob("seed_*"))
    completed = []
    for path in candidates:
        if (path / "INCOMPLETE_DO_NOT_USE.md").exists():
            continue
        required = (
            path / "run_config.json",
            path / "validation_image_only_predictions.csv",
            path / "validation_predictions_with_oracle.csv",
            path / "model_best.pt",
        )
        if all(item.exists() for item in required):
            completed.append(path)
    return completed


def read_target_roles(path: Path, roles: set[str]) -> pd.DataFrame:
    """Stream and materialize only permitted roles from the target table."""
    frames = []
    for chunk in pd.read_csv(path, chunksize=500):
        selected = chunk[chunk["split"].isin(roles)].copy()
        if not selected.empty:
            frames.append(selected)
    if not frames:
        raise ValueError(f"No target rows found for roles: {sorted(roles)}")
    return pd.concat(frames, ignore_index=True)


def safe_spearman(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 3 or np.std(left) < 1e-12 or np.std(right) < 1e-12:
        return float("nan")
    return float(stats.spearmanr(left, right).statistic)


def safe_pearson(left: np.ndarray, right: np.ndarray) -> float:
    if len(left) < 3 or np.std(left) < 1e-12 or np.std(right) < 1e-12:
        return float("nan")
    return float(stats.pearsonr(left, right).statistic)


def binary_auroc(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(int)
    positives = int(labels.sum())
    negatives = int(len(labels) - positives)
    if positives == 0 or negatives == 0:
        return float("nan")
    ranks = stats.rankdata(scores)
    rank_sum = float(ranks[labels == 1].sum())
    return float((rank_sum - positives * (positives + 1) / 2) / (positives * negatives))


def average_precision(labels: np.ndarray, scores: np.ndarray) -> float:
    labels = labels.astype(int)
    positives = int(labels.sum())
    if positives == 0:
        return float("nan")
    order = np.argsort(-scores, kind="stable")
    ordered = labels[order]
    precision = np.cumsum(ordered) / np.arange(1, len(ordered) + 1)
    return float(np.sum(precision * ordered) / positives)


def predictor_metrics(
    target: np.ndarray,
    prediction: np.ndarray,
    high_threshold: float,
) -> dict[str, float]:
    high = (target >= high_threshold).astype(int)
    denominator = float(np.sum((target - target.mean()) ** 2))
    residual = float(np.sum((prediction - target) ** 2))
    return {
        "n": float(len(target)),
        "mae": float(np.mean(np.abs(prediction - target))),
        "rmse": float(np.sqrt(np.mean((prediction - target) ** 2))),
        "spearman": safe_spearman(prediction, target),
        "pearson": safe_pearson(prediction, target),
        "r2": float(1.0 - residual / denominator) if denominator > 0 else float("nan"),
        "high_disagreement_auroc": binary_auroc(high, prediction),
        "high_disagreement_average_precision": average_precision(high, prediction),
        "high_disagreement_prevalence": float(high.mean()),
    }


def aggregate_seed_predictions(run_dirs: list[Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    seed_frames = []
    seeds = []
    for run_dir in run_dirs:
        config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        seed = int(config["seed"])
        frame = pd.read_csv(run_dir / "validation_image_only_predictions.csv")
        required = {"isic_id", "split", *PREDICTOR_COLUMNS}
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(f"{run_dir} is missing prediction columns: {sorted(missing)}")
        frame = frame[["isic_id", "split", *PREDICTOR_COLUMNS]].copy()
        frame = frame.rename(
            columns={column: f"{column}__seed_{seed}" for column in PREDICTOR_COLUMNS}
        )
        seed_frames.append(frame)
        seeds.append(seed)

    merged = seed_frames[0]
    for frame in seed_frames[1:]:
        merged = merged.merge(
            frame,
            on=["isic_id", "split"],
            how="inner",
            validate="one_to_one",
        )

    reproducibility_rows = []
    for predictor in PREDICTOR_COLUMNS:
        columns = [f"{predictor}__seed_{seed}" for seed in seeds]
        merged[predictor] = merged[columns].mean(axis=1)
        for left_index in range(len(columns)):
            for right_index in range(left_index + 1, len(columns)):
                reproducibility_rows.append(
                    {
                        "predictor": predictor,
                        "seed_left": seeds[left_index],
                        "seed_right": seeds[right_index],
                        "spearman": safe_spearman(
                            merged[columns[left_index]].to_numpy(dtype=float),
                            merged[columns[right_index]].to_numpy(dtype=float),
                        ),
                    }
                )
    return merged, pd.DataFrame(reproducibility_rows)


def cluster_bootstrap_indices(
    frame: pd.DataFrame, rng: np.random.Generator
) -> np.ndarray:
    groups = frame["group_id"].astype(str).unique()
    sampled = rng.choice(groups, size=len(groups), replace=True)
    group_to_indices = {
        group: np.flatnonzero(frame["group_id"].astype(str).to_numpy() == group)
        for group in groups
    }
    return np.concatenate([group_to_indices[group] for group in sampled])


def bootstrap_predictor_metrics(
    frame: pd.DataFrame,
    predictors: list[str],
    target_column: str,
    threshold: float,
    replicates: int,
    seed: int,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    values = {
        (predictor, metric): []
        for predictor in predictors
        for metric in (
            "mae",
            "rmse",
            "spearman",
            "pearson",
            "r2",
            "high_disagreement_auroc",
            "high_disagreement_average_precision",
        )
    }
    for _ in range(replicates):
        indices = cluster_bootstrap_indices(frame, rng)
        sampled = frame.iloc[indices]
        target = sampled[target_column].to_numpy(dtype=float)
        for predictor in predictors:
            metrics = predictor_metrics(
                target,
                sampled[predictor].to_numpy(dtype=float),
                threshold,
            )
            for metric in metrics:
                if (predictor, metric) in values and np.isfinite(metrics[metric]):
                    values[(predictor, metric)].append(metrics[metric])
    rows = []
    for (predictor, metric), estimates in values.items():
        array = np.asarray(estimates, dtype=float)
        rows.append(
            {
                "predictor": predictor,
                "target": target_column,
                "metric": metric,
                "bootstrap_valid_replicates": len(array),
                "ci_low": float(np.quantile(array, 0.025)) if len(array) else float("nan"),
                "ci_high": float(np.quantile(array, 0.975)) if len(array) else float("nan"),
            }
        )
    return pd.DataFrame(rows)


def allocation_summary(
    frame: pd.DataFrame,
    score_column: str,
    utility_column: str,
    high_column: str,
    budget: float,
    strategy: str,
    rng: np.random.Generator | None = None,
) -> dict[str, float]:
    n_select = max(1, int(math.ceil(len(frame) * budget)))
    if strategy == "model":
        selected = frame.nlargest(n_select, score_column)
    elif strategy == "oracle":
        selected = frame.nlargest(n_select, utility_column)
    elif strategy == "random":
        if rng is None:
            raise ValueError("Random strategy requires a generator.")
        selected = frame.iloc[rng.choice(len(frame), size=n_select, replace=False)]
    else:
        raise ValueError(strategy)
    total_utility = float(frame[utility_column].sum())
    selected_utility = float(selected[utility_column].sum())
    total_high = int(frame[high_column].sum())
    selected_high = int(selected[high_column].sum())
    return {
        "n_images": float(len(frame)),
        "n_selected": float(n_select),
        "budget": float(budget),
        "utility_captured_fraction": (
            selected_utility / total_utility if total_utility > 0 else float("nan")
        ),
        "mean_selected_utility": float(selected[utility_column].mean()),
        "high_ambiguity_recall": (
            selected_high / total_high if total_high > 0 else float("nan")
        ),
        "high_ambiguity_precision": float(selected[high_column].mean()),
    }


def bootstrap_allocation(
    frame: pd.DataFrame,
    score_column: str,
    utility_column: str,
    high_column: str,
    budgets: list[float],
    replicates: int,
    seed: int,
    analysis: str,
) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    records = []
    for replicate in range(replicates):
        indices = cluster_bootstrap_indices(frame, rng)
        sampled = frame.iloc[indices].reset_index(drop=True)
        for budget in budgets:
            summaries = {}
            for strategy in ("model", "random", "oracle"):
                summaries[strategy] = allocation_summary(
                    sampled,
                    score_column,
                    utility_column,
                    high_column,
                    budget,
                    strategy,
                    rng,
                )
                records.append(
                    {
                        "analysis": analysis,
                        "replicate": replicate,
                        "budget": budget,
                        "strategy": strategy,
                        **summaries[strategy],
                    }
                )
            records.append(
                {
                    "analysis": analysis,
                    "replicate": replicate,
                    "budget": budget,
                    "strategy": "model_minus_random",
                    "n_images": summaries["model"]["n_images"],
                    "n_selected": summaries["model"]["n_selected"],
                    "utility_captured_fraction": (
                        summaries["model"]["utility_captured_fraction"]
                        - summaries["random"]["utility_captured_fraction"]
                    ),
                    "mean_selected_utility": (
                        summaries["model"]["mean_selected_utility"]
                        - summaries["random"]["mean_selected_utility"]
                    ),
                    "high_ambiguity_recall": (
                        summaries["model"]["high_ambiguity_recall"]
                        - summaries["random"]["high_ambiguity_recall"]
                    ),
                    "high_ambiguity_precision": (
                        summaries["model"]["high_ambiguity_precision"]
                        - summaries["random"]["high_ambiguity_precision"]
                    ),
                }
            )
    boot = pd.DataFrame(records)
    rows = []
    metrics = (
        "utility_captured_fraction",
        "mean_selected_utility",
        "high_ambiguity_recall",
        "high_ambiguity_precision",
    )
    for (budget, strategy), group in boot.groupby(["budget", "strategy"], sort=True):
        for metric in metrics:
            values = group[metric].replace([np.inf, -np.inf], np.nan).dropna().to_numpy()
            rows.append(
                {
                    "analysis": analysis,
                    "budget": budget,
                    "strategy": strategy,
                    "metric": metric,
                    "bootstrap_valid_replicates": len(values),
                    "estimate": float(np.mean(values)) if len(values) else float("nan"),
                    "ci_low": (
                        float(np.quantile(values, 0.025)) if len(values) else float("nan")
                    ),
                    "ci_high": (
                        float(np.quantile(values, 0.975)) if len(values) else float("nan")
                    ),
                }
            )
    return pd.DataFrame(rows)


def letterbox_mask(path: Path, size: int) -> np.ndarray:
    with Image.open(path) as source:
        mask = source.convert("L")
    width, height = mask.size
    scale = min(size / width, size / height)
    resized_size = (
        max(1, int(round(width * scale))),
        max(1, int(round(height * scale))),
    )
    resized = mask.resize(resized_size, Image.Resampling.NEAREST)
    canvas = Image.new("L", (size, size), color=0)
    offset = ((size - resized_size[0]) // 2, (size - resized_size[1]) // 2)
    canvas.paste(resized, offset)
    return (np.asarray(canvas, dtype=np.uint8) > 0).astype(np.float32)


def third_annotation_values(
    validation_ids: set[str],
    metadata_path: Path,
    mask_dir: Path,
    canvas_size: int,
) -> pd.DataFrame:
    metadata = pd.read_csv(metadata_path).rename(columns={"ISIC_id": "isic_id"})
    metadata = metadata[
        metadata["isic_id"].astype(str).isin(validation_ids)
        & metadata["annotator"].astype(str).str.match(r"^A\d+$")
    ].copy()
    counts = metadata.groupby("isic_id").size()
    eligible = set(counts[counts >= 3].index.astype(str))
    metadata = metadata[metadata["isic_id"].astype(str).isin(eligible)]
    rows = []
    for isic_id, group in metadata.groupby("isic_id", sort=True):
        masks = [
            letterbox_mask(mask_dir / str(filename), canvas_size)
            for filename in group["seg_filename"]
        ]
        all_reader_soft = np.mean(masks, axis=0)
        improvements = []
        initial_errors = []
        augmented_errors = []
        for left in range(len(masks)):
            for right in range(left + 1, len(masks)):
                initial = 0.5 * (masks[left] + masks[right])
                initial_error = float(np.mean(np.abs(initial - all_reader_soft)))
                remaining = [
                    index for index in range(len(masks)) if index not in (left, right)
                ]
                for extra in remaining:
                    augmented = (masks[left] + masks[right] + masks[extra]) / 3.0
                    augmented_error = float(
                        np.mean(np.abs(augmented - all_reader_soft))
                    )
                    initial_errors.append(initial_error)
                    augmented_errors.append(augmented_error)
                    improvements.append(initial_error - augmented_error)
        rows.append(
            {
                "isic_id": str(isic_id),
                "n_human_masks": len(masks),
                "n_initial_pair_extra_combinations": len(improvements),
                "initial_soft_consensus_mae_to_all_readers": float(
                    np.mean(initial_errors)
                ),
                "three_reader_soft_consensus_mae_to_all_readers": float(
                    np.mean(augmented_errors)
                ),
                "expected_third_annotation_value": float(np.mean(improvements)),
                "positive_value_fraction": float(np.mean(np.asarray(improvements) > 0)),
            }
        )
    return pd.DataFrame(rows)


def write_report(
    output_dir: Path,
    run_dirs: list[Path],
    metrics: pd.DataFrame,
    allocation: pd.DataFrame,
    multimask: pd.DataFrame,
    multimask_allocation: pd.DataFrame,
    threshold: float,
) -> None:
    primary = metrics[metrics["predictor"].eq(PRIMARY_PREDICTOR)].iloc[0]
    primary_allocation = allocation[
        allocation["strategy"].eq("model_minus_random")
        & allocation["metric"].eq("utility_captured_fraction")
    ]
    multi_allocation = multimask_allocation[
        multimask_allocation["strategy"].eq("model_minus_random")
        & multimask_allocation["metric"].eq("utility_captured_fraction")
    ]
    lines = [
        "# Stage L validation-only analysis",
        "",
        "## Scope",
        "",
        "This analysis evaluates a resolution-invariant, training-rater-adjusted "
        "spatial ambiguity model on the frozen model-selection validation role. "
        "Independent calibration and held-out test oracle targets were not loaded.",
        "",
        f"- Completed seeds: {len(run_dirs)}",
        f"- Training-derived high-ambiguity threshold: {threshold:.6f}",
        f"- Validation images: {int(primary['n'])}",
        f"- Validation images with at least three human masks: {len(multimask)}",
        "",
        "## Primary spatial ambiguity result",
        "",
        f"The virtual-rater segmentation distribution achieved MAE "
        f"{primary['mae']:.4f}, Spearman rho {primary['spearman']:.4f}, and "
        f"high-ambiguity AUROC {primary['high_disagreement_auroc']:.4f} on "
        "model-selection validation.",
        "",
        "## Annotation-allocation result",
        "",
    ]
    for _, row in primary_allocation.iterrows():
        lines.append(
            f"- At a {100 * row['budget']:.0f}% budget, model ranking changed "
            f"ambiguity-burden capture versus random by "
            f"{row['estimate']:.4f} (95% cluster-bootstrap CI "
            f"{row['ci_low']:.4f} to {row['ci_high']:.4f})."
        )
    lines.extend(
        [
            "",
            "Among cases with at least three masks, the empirical third-annotation "
            "simulation estimates where another reader most changes an initial "
            "two-reader soft consensus toward the all-reader consensus.",
            "",
        ]
    )
    for _, row in multi_allocation.iterrows():
        lines.append(
            f"- At a {100 * row['budget']:.0f}% budget, model ranking changed "
            f"capture of empirical third-annotation value versus random by "
            f"{row['estimate']:.4f} (95% cluster-bootstrap CI "
            f"{row['ci_low']:.4f} to {row['ci_high']:.4f})."
        )
    lines.extend(
        [
            "",
            "## Claim rule",
            "",
            "The manuscript may use the phrase “spatial ambiguity prediction and "
            "multi-annotation resource allocation” only as an evaluated method. "
            "A benefit claim requires the model-minus-random interval to exclude "
            "zero and stable seed-to-seed ranking. Otherwise, the paper must report "
            "a feasibility or negative result.",
            "",
        ]
    )
    (output_dir / "analysis_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )


def main() -> int:
    args = parse_args()
    if args.bootstrap_replicates < 100:
        raise ValueError("Use at least 100 bootstrap replicates.")
    if not args.budgets or any(budget <= 0 or budget >= 1 for budget in args.budgets):
        raise ValueError("Budgets must lie strictly between zero and one.")
    ensure_empty_output(args.output_dir)
    run_dirs = discover_completed_runs(args.run_dir)
    if len(run_dirs) < args.minimum_completed_seeds:
        raise RuntimeError(
            f"Found {len(run_dirs)} completed Stage K seeds; "
            f"{args.minimum_completed_seeds} are required."
        )

    targets = read_target_roles(args.targets, {TRAIN_SPLIT, VAL_SPLIT})
    training_targets = targets[targets["split"].eq(TRAIN_SPLIT)].copy()
    validation_targets = targets[targets["split"].eq(VAL_SPLIT)].copy()
    high_threshold = float(training_targets[PRIMARY_TARGET].quantile(0.75))
    training_median = float(training_targets[PRIMARY_TARGET].median())

    predictions, reproducibility = aggregate_seed_predictions(run_dirs)
    validation = predictions.merge(
        validation_targets[
            [
                "isic_id",
                "split",
                "group_id",
                PRIMARY_TARGET,
                SECONDARY_TARGET,
                "n_human_masks",
            ]
        ],
        on=["isic_id", "split"],
        how="inner",
        validate="one_to_one",
    )
    if len(validation) != len(validation_targets):
        raise ValueError(
            f"Prediction/target mismatch: {len(validation)} versus "
            f"{len(validation_targets)} validation images."
        )
    validation["constant_training_mean"] = float(training_targets[PRIMARY_TARGET].mean())
    validation["high_ambiguity"] = validation[PRIMARY_TARGET].ge(high_threshold)
    validation["ambiguity_burden"] = np.maximum(
        validation[PRIMARY_TARGET] - training_median, 0.0
    )

    metric_rows = []
    evaluated_predictors = [*PREDICTOR_COLUMNS, "constant_training_mean"]
    for predictor in evaluated_predictors:
        target_column = (
            SECONDARY_TARGET
            if predictor == "predicted_segmentation_disagreement_from_profiles"
            else PRIMARY_TARGET
        )
        threshold = (
            float(training_targets[SECONDARY_TARGET].quantile(0.75))
            if target_column == SECONDARY_TARGET
            else high_threshold
        )
        metric_rows.append(
            {
                "predictor": predictor,
                "target": target_column,
                **predictor_metrics(
                    validation[target_column].to_numpy(dtype=float),
                    validation[predictor].to_numpy(dtype=float),
                    threshold,
                ),
            }
        )
    metrics = pd.DataFrame(metric_rows)

    primary_bootstrap = bootstrap_predictor_metrics(
        validation,
        [PRIMARY_PREDICTOR, "predicted_boundary_disagreement_direct_head", "constant_training_mean"],
        PRIMARY_TARGET,
        high_threshold,
        args.bootstrap_replicates,
        args.seed,
    )
    all_case_allocation = bootstrap_allocation(
        validation,
        PRIMARY_PREDICTOR,
        "ambiguity_burden",
        "high_ambiguity",
        list(args.budgets),
        args.bootstrap_replicates,
        args.seed + 1,
        "all_validation_ambiguity_burden",
    )

    multimask = third_annotation_values(
        set(validation["isic_id"].astype(str)),
        args.seg_metadata,
        args.mask_dir,
        args.canvas_size,
    )
    multimask = multimask.merge(
        validation[["isic_id", "group_id", PRIMARY_PREDICTOR]],
        on="isic_id",
        how="inner",
        validate="one_to_one",
    )
    if multimask.empty:
        raise ValueError("No validation images with at least three human masks.")
    value_threshold = float(multimask["expected_third_annotation_value"].quantile(0.75))
    multimask["high_third_annotation_value"] = multimask[
        "expected_third_annotation_value"
    ].ge(value_threshold)
    multimask_allocation = bootstrap_allocation(
        multimask,
        PRIMARY_PREDICTOR,
        "expected_third_annotation_value",
        "high_third_annotation_value",
        list(args.budgets),
        args.bootstrap_replicates,
        args.seed + 2,
        "validation_empirical_third_annotation_value",
    )

    validation.to_csv(args.output_dir / "validation_predictions_ensemble.csv", index=False)
    reproducibility.to_csv(
        args.output_dir / "seed_prediction_reproducibility.csv", index=False
    )
    metrics.to_csv(args.output_dir / "predictor_metrics.csv", index=False)
    primary_bootstrap.to_csv(
        args.output_dir / "predictor_cluster_bootstrap_intervals.csv", index=False
    )
    all_case_allocation.to_csv(
        args.output_dir / "resource_allocation_all_validation.csv", index=False
    )
    multimask.to_csv(
        args.output_dir / "multimask_third_annotation_value.csv", index=False
    )
    multimask_allocation.to_csv(
        args.output_dir / "resource_allocation_multimask_validation.csv", index=False
    )
    write_report(
        args.output_dir,
        run_dirs,
        metrics,
        all_case_allocation,
        multimask,
        multimask_allocation,
        high_threshold,
    )

    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "run_directories": [str(path.resolve().relative_to(ROOT)) for path in run_dirs],
        "run_config_sha256": {
            str(path.resolve().relative_to(ROOT)): sha256_file(path / "run_config.json")
            for path in run_dirs
        },
        "targets": str(args.targets.resolve().relative_to(ROOT)),
        "target_sha256": sha256_file(args.targets),
        "roles_loaded_from_target_table": [TRAIN_SPLIT, VAL_SPLIT],
        "roles_explicitly_not_loaded": ["independent_calibration", "held_out_test"],
        "primary_target": PRIMARY_TARGET,
        "primary_predictor": PRIMARY_PREDICTOR,
        "training_high_ambiguity_threshold": high_threshold,
        "training_ambiguity_burden_reference_median": training_median,
        "multimask_value_threshold_validation_q75": value_threshold,
        "budgets": list(args.budgets),
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_unit": "frozen_group_id",
        "random_seed": args.seed,
        "canvas_size": args.canvas_size,
        "claim_boundary": (
            "Validation-only model-selection evidence. No confirmatory test or "
            "clinical workflow benefit claim is permitted."
        ),
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "README.md").write_text(
        "# Stage L — spatial ambiguity and annotation allocation\n\n"
        "This formal model-selection analysis aggregates completed Stage K seeds. "
        "It evaluates the primary spatial-distribution predictor against the "
        "resolution-invariant, training-rater-adjusted boundary target and simulates "
        "additional-annotation allocation. Only training and model-selection "
        "validation targets are read. Calibration and held-out test oracle targets "
        "remain outside this stage.\n",
        encoding="utf-8",
    )
    print(metrics.to_string(index=False))
    print(f"Output: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
