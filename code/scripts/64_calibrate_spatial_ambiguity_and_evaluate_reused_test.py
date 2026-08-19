"""Calibrate the spatial ambiguity score and evaluate the reused held-out test.

The Stage K model and Stage L model-selection analyses are already locked.
This script fits only score-scale calibration on the independent-calibration
role, then evaluates the unchanged three-seed image-only ensemble on the
historically opened held-out split.  Because that split was used by the earlier
study before this model redesign, every test result is explicitly exploratory
and cannot be called a new confirmatory test.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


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
DEFAULT_OUTPUT = (
    DATA_ROOT
    / "experiments"
    / "major_revision"
    / "stage_m_independent_score_calibration_exploratory_reused_test"
)
DEFAULT_SEG_METADATA = (
    DATA_ROOT / "raw" / "ima_plus_plus" / "seg_metadata_multiannotator_subset.csv"
)
DEFAULT_MASK_DIR = DATA_ROOT / "raw" / "ima_plus_plus" / "segs"
TRAIN_SPLIT = "training"
CAL_SPLIT = "independent_calibration"
TEST_SPLIT = "held_out_test"
TARGET = "rater_adjusted_boundary_disagreement"
RAW_SCORE = "predicted_boundary_disagreement_from_profiles"
DIRECT_SCORE = "predicted_boundary_disagreement_direct_head"


def load_stage_l_module():
    path = (
        ROOT
        / "code"
        / "scripts"
        / "62_evaluate_spatial_ambiguity_and_annotation_allocation.py"
    )
    spec = importlib.util.spec_from_file_location("stage_l_functions", path)
    if spec is None or spec.loader is None:
        raise ImportError(path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--seg-metadata", type=Path, default=DEFAULT_SEG_METADATA)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--bootstrap-replicates", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=20260731)
    parser.add_argument("--canvas-size", type=int, default=256)
    parser.add_argument(
        "--budgets", nargs="+", type=float, default=(0.10, 0.20, 0.30)
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def complete_run_dirs() -> list[Path]:
    runs = []
    for path in sorted(STAGE_K_ROOT.glob("seed_*")):
        if (path / "INCOMPLETE_DO_NOT_USE.md").exists():
            continue
        required = (
            "run_config.json",
            "calibration_image_only_predictions.csv",
            "held_out_test_image_only_predictions.csv",
        )
        if all((path / name).exists() for name in required):
            runs.append(path)
    if len(runs) != 3:
        raise RuntimeError(f"Expected exactly three completed Stage K runs, found {len(runs)}")
    return runs


def aggregate_predictions(run_dirs: list[Path], filename: str) -> pd.DataFrame:
    merged = None
    seeds = []
    columns = (
        RAW_SCORE,
        DIRECT_SCORE,
        "mean_spatial_probability_variance",
        "q95_spatial_probability_variance",
        "predicted_segmentation_disagreement_from_profiles",
    )
    for run_dir in run_dirs:
        config = json.loads((run_dir / "run_config.json").read_text(encoding="utf-8"))
        seed = int(config["seed"])
        seeds.append(seed)
        frame = pd.read_csv(run_dir / filename)
        frame = frame[["isic_id", "split", *columns]].rename(
            columns={column: f"{column}__seed_{seed}" for column in columns}
        )
        if merged is None:
            merged = frame
        else:
            merged = merged.merge(
                frame,
                on=["isic_id", "split"],
                how="inner",
                validate="one_to_one",
            )
    assert merged is not None
    for column in columns:
        merged[column] = merged[
            [f"{column}__seed_{seed}" for seed in seeds]
        ].mean(axis=1)
    return merged


def fit_isotonic_pava(
    predictors: np.ndarray, targets: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    order = np.argsort(predictors, kind="stable")
    x_sorted = predictors[order]
    y_sorted = targets[order]
    unique_x, inverse = np.unique(x_sorted, return_inverse=True)
    weights = np.bincount(inverse).astype(float)
    sums = np.bincount(inverse, weights=y_sorted)
    blocks = [
        {
            "weight": float(weight),
            "sum": float(total),
            "upper": float(value),
        }
        for value, weight, total in zip(unique_x, weights, sums)
    ]
    index = 0
    while index < len(blocks) - 1:
        left_mean = blocks[index]["sum"] / blocks[index]["weight"]
        right_mean = blocks[index + 1]["sum"] / blocks[index + 1]["weight"]
        if left_mean <= right_mean:
            index += 1
            continue
        blocks[index]["weight"] += blocks[index + 1]["weight"]
        blocks[index]["sum"] += blocks[index + 1]["sum"]
        blocks[index]["upper"] = blocks[index + 1]["upper"]
        del blocks[index + 1]
        if index > 0:
            index -= 1
    upper = np.asarray([block["upper"] for block in blocks], dtype=float)
    values = np.asarray(
        [block["sum"] / block["weight"] for block in blocks], dtype=float
    )
    return upper, np.clip(values, 0.0, 1.0)


def apply_isotonic(
    predictors: np.ndarray, upper: np.ndarray, values: np.ndarray
) -> np.ndarray:
    indices = np.searchsorted(upper, predictors, side="left")
    indices = np.clip(indices, 0, len(values) - 1)
    return values[indices]


def fit_affine(
    predictors: np.ndarray, targets: np.ndarray
) -> tuple[float, float]:
    design = np.column_stack((np.ones(len(predictors)), predictors))
    coefficients = np.linalg.lstsq(design, targets, rcond=None)[0]
    return float(coefficients[0]), float(coefficients[1])


def main() -> int:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage_l = load_stage_l_module()
    run_dirs = complete_run_dirs()

    target_frame = stage_l.read_target_roles(
        args.targets, {TRAIN_SPLIT, CAL_SPLIT, TEST_SPLIT}
    )
    training = target_frame[target_frame["split"].eq(TRAIN_SPLIT)].copy()
    calibration_targets = target_frame[target_frame["split"].eq(CAL_SPLIT)].copy()
    test_targets = target_frame[target_frame["split"].eq(TEST_SPLIT)].copy()
    calibration_predictions = aggregate_predictions(
        run_dirs, "calibration_image_only_predictions.csv"
    )
    test_predictions = aggregate_predictions(
        run_dirs, "held_out_test_image_only_predictions.csv"
    )
    calibration = calibration_predictions.merge(
        calibration_targets[["isic_id", "split", "group_id", TARGET]],
        on=["isic_id", "split"],
        how="inner",
        validate="one_to_one",
    )
    test = test_predictions.merge(
        test_targets[
            [
                "isic_id",
                "split",
                "group_id",
                TARGET,
                "n_human_masks",
            ]
        ],
        on=["isic_id", "split"],
        how="inner",
        validate="one_to_one",
    )
    if len(calibration) != 358 or len(test) != 239:
        raise ValueError(
            f"Frozen role mismatch: calibration={len(calibration)}, test={len(test)}"
        )

    upper, isotonic_values = fit_isotonic_pava(
        calibration[RAW_SCORE].to_numpy(dtype=float),
        calibration[TARGET].to_numpy(dtype=float),
    )
    affine_intercept, affine_slope = fit_affine(
        calibration[RAW_SCORE].to_numpy(dtype=float),
        calibration[TARGET].to_numpy(dtype=float),
    )
    calibration["isotonic_calibrated_spatial_score"] = apply_isotonic(
        calibration[RAW_SCORE].to_numpy(dtype=float), upper, isotonic_values
    )
    test["isotonic_calibrated_spatial_score"] = apply_isotonic(
        test[RAW_SCORE].to_numpy(dtype=float), upper, isotonic_values
    )
    test["affine_calibrated_spatial_score"] = np.clip(
        affine_intercept + affine_slope * test[RAW_SCORE].to_numpy(dtype=float),
        0.0,
        1.0,
    )

    high_threshold = float(training[TARGET].quantile(0.75))
    burden_reference = float(training[TARGET].median())
    test["high_ambiguity"] = test[TARGET].ge(high_threshold)
    test["ambiguity_burden"] = np.maximum(test[TARGET] - burden_reference, 0.0)
    predictors = [
        RAW_SCORE,
        "isotonic_calibrated_spatial_score",
        "affine_calibrated_spatial_score",
        DIRECT_SCORE,
    ]
    metric_rows = []
    for predictor in predictors:
        metric_rows.append(
            {
                "predictor": predictor,
                "target": TARGET,
                **stage_l.predictor_metrics(
                    test[TARGET].to_numpy(dtype=float),
                    test[predictor].to_numpy(dtype=float),
                    high_threshold,
                ),
            }
        )
    metrics = pd.DataFrame(metric_rows)
    intervals = stage_l.bootstrap_predictor_metrics(
        test,
        predictors,
        TARGET,
        high_threshold,
        args.bootstrap_replicates,
        args.seed,
    )
    allocation = stage_l.bootstrap_allocation(
        test,
        RAW_SCORE,
        "ambiguity_burden",
        "high_ambiguity",
        list(args.budgets),
        args.bootstrap_replicates,
        args.seed + 1,
        "exploratory_reused_test_ambiguity_burden",
    )

    multimask = stage_l.third_annotation_values(
        set(test["isic_id"].astype(str)),
        args.seg_metadata,
        args.mask_dir,
        args.canvas_size,
    )
    multimask = multimask.merge(
        test[["isic_id", "group_id", RAW_SCORE]],
        on="isic_id",
        how="inner",
        validate="one_to_one",
    )
    value_threshold = float(
        calibration_targets[
            calibration_targets["n_human_masks"].ge(3)
        ][TARGET].quantile(0.75)
    )
    multimask["high_third_annotation_value"] = multimask[
        "expected_third_annotation_value"
    ].ge(multimask["expected_third_annotation_value"].quantile(0.75))
    multimask_allocation = stage_l.bootstrap_allocation(
        multimask,
        RAW_SCORE,
        "expected_third_annotation_value",
        "high_third_annotation_value",
        list(args.budgets),
        args.bootstrap_replicates,
        args.seed + 2,
        "exploratory_reused_test_third_annotation_value",
    )

    knots = pd.DataFrame(
        {"raw_score_upper_bound": upper, "calibrated_value": isotonic_values}
    )
    metrics.to_csv(args.output_dir / "reused_test_predictor_metrics.csv", index=False)
    intervals.to_csv(
        args.output_dir / "reused_test_predictor_bootstrap_intervals.csv", index=False
    )
    calibration.to_csv(
        args.output_dir / "calibration_predictions_with_oracle.csv", index=False
    )
    test.to_csv(args.output_dir / "reused_test_predictions_with_oracle.csv", index=False)
    knots.to_csv(args.output_dir / "isotonic_calibration_knots.csv", index=False)
    allocation.to_csv(
        args.output_dir / "reused_test_resource_allocation.csv", index=False
    )
    multimask.to_csv(
        args.output_dir / "reused_test_multimask_annotation_value.csv", index=False
    )
    multimask_allocation.to_csv(
        args.output_dir / "reused_test_multimask_resource_allocation.csv", index=False
    )

    all_case_delta = allocation[
        allocation["strategy"].eq("model_minus_random")
        & allocation["metric"].eq("utility_captured_fraction")
    ]
    multimask_delta = multimask_allocation[
        multimask_allocation["strategy"].eq("model_minus_random")
        & multimask_allocation["metric"].eq("utility_captured_fraction")
    ]
    raw = metrics[metrics["predictor"].eq(RAW_SCORE)].iloc[0]
    calibrated = metrics[
        metrics["predictor"].eq("isotonic_calibrated_spatial_score")
    ].iloc[0]
    lines = [
        "# Stage M — exploratory reused held-out evaluation",
        "",
        "**This is not a new confirmatory test.** The held-out split had been opened "
        "for the previous model before the spatial-ambiguity redesign.",
        "",
        f"- Test images: {len(test)}",
        f"- Test images with at least three human masks: {len(multimask)}",
        f"- Raw spatial score: MAE {raw['mae']:.4f}, Spearman rho "
        f"{raw['spearman']:.4f}, high-ambiguity AUROC "
        f"{raw['high_disagreement_auroc']:.4f}.",
        f"- Independently isotonic-calibrated score: MAE {calibrated['mae']:.4f}, "
        f"Spearman rho {calibrated['spearman']:.4f}, R2 {calibrated['r2']:.4f}.",
        "",
        "## Ambiguity-burden allocation",
        "",
    ]
    for _, row in all_case_delta.iterrows():
        lines.append(
            f"- {100 * row['budget']:.0f}% budget: model minus random "
            f"{row['estimate']:.4f} (95% group-bootstrap CI "
            f"{row['ci_low']:.4f} to {row['ci_high']:.4f})."
        )
    lines.extend(["", "## Empirical third-annotation value", ""])
    for _, row in multimask_delta.iterrows():
        lines.append(
            f"- {100 * row['budget']:.0f}% budget: model minus random "
            f"{row['estimate']:.4f} (95% group-bootstrap CI "
            f"{row['ci_low']:.4f} to {row['ci_high']:.4f})."
        )
    lines.extend(
        [
            "",
            "These estimates are exploratory robustness evidence only. They do not "
            "restore an untouched test set, demonstrate prospective annotation-cost "
            "savings, or establish clinical workflow benefit.",
            "",
        ]
    )
    (args.output_dir / "analysis_report.md").write_text(
        "\n".join(lines), encoding="utf-8"
    )
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "stage_k_runs": [str(path.resolve().relative_to(ROOT)) for path in run_dirs],
        "roles_loaded": [TRAIN_SPLIT, CAL_SPLIT, TEST_SPLIT],
        "validation_oracle_loaded": False,
        "calibration_fit_role": CAL_SPLIT,
        "evaluation_role": TEST_SPLIT,
        "evaluation_status": "exploratory_reused_held_out",
        "primary_score": RAW_SCORE,
        "calibration_methods": ["isotonic_pava", "affine_least_squares"],
        "affine_intercept": affine_intercept,
        "affine_slope": affine_slope,
        "training_high_ambiguity_threshold": high_threshold,
        "training_burden_reference_median": burden_reference,
        "unused_calibration_multimask_boundary_q75": value_threshold,
        "bootstrap_replicates": args.bootstrap_replicates,
        "bootstrap_unit": "frozen_group_id",
        "claim_boundary": (
            "Exploratory reused-test robustness only; not a new confirmatory test "
            "and not evidence of prospective annotation-cost savings."
        ),
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    print(metrics.to_string(index=False))
    print(f"Output: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
