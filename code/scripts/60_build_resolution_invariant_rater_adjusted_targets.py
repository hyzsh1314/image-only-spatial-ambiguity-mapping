"""Build resolution-invariant, rater-adjusted IMA++ disagreement targets.

This redesign preserves the frozen four-way allocation.  Human masks are
letterboxed to a common canvas without aspect-ratio distortion.  Boundary
agreement is averaged over three diagonal-relative tolerances.  Crossed rater,
tool-pair, and skill-pair effects are estimated from *training pairs only* with
ridge shrinkage and removed from every observed pair before image aggregation.

The calibration and held-out-test masks are oracle outcomes only.  They do not
contribute to fitting the rater-effect model.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import os
import re
from concurrent.futures import ProcessPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image
from scipy import ndimage, stats


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data"
DEFAULT_SPLIT = (
    DATA_ROOT
    / "experiments"
    / "major_revision"
    / "stage_a_grouped_four_way_split"
    / "ima_four_way_split_manifest.csv"
)
DEFAULT_SEG_METADATA = DATA_ROOT / "raw" / "ima_plus_plus" / "seg_metadata_multiannotator_subset.csv"
DEFAULT_MASK_DIR = DATA_ROOT / "raw" / "ima_plus_plus" / "segs"
DEFAULT_OUTPUT = (
    DATA_ROOT
    / "experiments"
    / "major_revision"
    / "stage_j_resolution_invariant_rater_targets"
)
TRAIN_SPLIT = "training"
SPLITS = (
    "training",
    "model_selection_validation",
    "independent_calibration",
    "held_out_test",
)
HUMAN_ANNOTATOR = re.compile(r"^A\d+$")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--seg-metadata", type=Path, default=DEFAULT_SEG_METADATA)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--canvas-size", type=int, default=256)
    parser.add_argument(
        "--boundary-tolerance-fractions",
        type=float,
        nargs="+",
        default=(0.005, 0.01, 0.02),
        help="Boundary-Dice tolerances as fractions of the common-canvas diagonal.",
    )
    parser.add_argument("--ridge-penalty", type=float, default=10.0)
    parser.add_argument("--num-workers", type=int, default=min(4, os.cpu_count() or 1))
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


def load_inputs(
    split_path: Path, metadata_path: Path, mask_dir: Path
) -> tuple[pd.DataFrame, dict[str, list[dict[str, str]]]]:
    split = pd.read_csv(split_path, dtype=str).fillna("")
    required_split = {
        "isic_id",
        "split",
        "group_id",
        "group_level",
        "patient_id",
        "lesion_id",
        "image_path",
        "image_width",
        "image_height",
    }
    missing = sorted(required_split.difference(split.columns))
    if missing:
        raise ValueError(f"Split manifest missing columns: {missing}")
    if split["isic_id"].duplicated().any() or set(split["split"]) != set(SPLITS):
        raise ValueError("Frozen split is duplicated or lacks one of the four required roles.")

    metadata = pd.read_csv(metadata_path, dtype=str).fillna("")
    required_meta = {"ISIC_id", "seg_filename", "annotator", "tool", "skill_level"}
    missing = sorted(required_meta.difference(metadata.columns))
    if missing:
        raise ValueError(f"Segmentation metadata missing columns: {missing}")
    metadata = metadata[
        metadata["ISIC_id"].isin(set(split["isic_id"]))
        & metadata["annotator"].map(lambda value: bool(HUMAN_ANNOTATOR.fullmatch(value)))
    ].copy()
    metadata = metadata.drop_duplicates(["ISIC_id", "seg_filename"], keep="last")
    absent = [name for name in metadata["seg_filename"] if not (mask_dir / name).exists()]
    if absent:
        raise FileNotFoundError(f"Missing human mask files (first 10): {absent[:10]}")

    grouped: dict[str, list[dict[str, str]]] = {}
    for isic_id, frame in metadata.groupby("ISIC_id", sort=True):
        rows = frame.sort_values("seg_filename").to_dict("records")
        if len(rows) < 2:
            raise ValueError(f"{isic_id} has fewer than two human masks.")
        grouped[str(isic_id)] = [{key: str(value) for key, value in row.items()} for row in rows]
    missing_ids = sorted(set(split["isic_id"]).difference(grouped))
    if missing_ids:
        raise ValueError(f"Frozen images without at least two human masks: {missing_ids[:10]}")
    return split.sort_values("isic_id").reset_index(drop=True), grouped


def load_mask(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("L"), dtype=np.uint8) > 0


def letterbox_mask(mask: np.ndarray, canvas_size: int) -> np.ndarray:
    height, width = mask.shape
    scale = min(canvas_size / width, canvas_size / height)
    new_width = max(1, int(round(width * scale)))
    new_height = max(1, int(round(height * scale)))
    resized = Image.fromarray(mask.astype(np.uint8) * 255).resize(
        (new_width, new_height), Image.Resampling.NEAREST
    )
    canvas = np.zeros((canvas_size, canvas_size), dtype=np.uint8)
    x0 = (canvas_size - new_width) // 2
    y0 = (canvas_size - new_height) // 2
    canvas[y0 : y0 + new_height, x0 : x0 + new_width] = np.asarray(resized, dtype=np.uint8)
    return canvas > 0


def boundary(mask: np.ndarray) -> np.ndarray:
    if not mask.any():
        return np.zeros_like(mask, dtype=bool)
    eroded = ndimage.binary_erosion(
        mask, structure=np.ones((3, 3), dtype=bool), border_value=0
    )
    return mask & ~eroded


def dice(left: np.ndarray, right: np.ndarray) -> float:
    denominator = int(left.sum() + right.sum())
    if denominator == 0:
        return 1.0
    return float(2.0 * np.logical_and(left, right).sum() / denominator)


def boundary_and_surface_metrics(
    left: np.ndarray, right: np.ndarray, tolerances_px: tuple[float, ...]
) -> tuple[list[float], float, float]:
    left_boundary = boundary(left)
    right_boundary = boundary(right)
    if not left_boundary.any() and not right_boundary.any():
        return [1.0 for _ in tolerances_px], 0.0, 0.0
    if not left_boundary.any() or not right_boundary.any():
        diagonal = math.hypot(*left.shape)
        return [0.0 for _ in tolerances_px], 1.0, 1.0
    distance_to_right = ndimage.distance_transform_edt(~right_boundary)
    distance_to_left = ndimage.distance_transform_edt(~left_boundary)
    left_distances = distance_to_right[left_boundary]
    right_distances = distance_to_left[right_boundary]
    boundary_dice_values = [
        0.5
        * (
            float(np.mean(left_distances <= tolerance))
            + float(np.mean(right_distances <= tolerance))
        )
        for tolerance in tolerances_px
    ]
    pooled = np.concatenate((left_distances, right_distances))
    diagonal = math.hypot(left.shape[1], left.shape[0])
    normalized_assd = float(np.mean(pooled) / diagonal)
    normalized_hd95 = float(np.quantile(pooled, 0.95) / diagonal)
    return boundary_dice_values, normalized_assd, normalized_hd95


def pair_key(left: dict[str, str], right: dict[str, str], field: str) -> str:
    return "|".join(sorted((str(left[field]), str(right[field]))))


def process_case(
    task: tuple[str, str, list[dict[str, str]], Path, int, tuple[float, ...]]
) -> list[dict[str, object]]:
    isic_id, split, mask_rows, mask_dir, canvas_size, tolerance_fractions = task
    masks_native = [load_mask(mask_dir / row["seg_filename"]) for row in mask_rows]
    shapes = {mask.shape for mask in masks_native}
    if len(shapes) != 1:
        raise ValueError(f"{isic_id} has incompatible mask shapes: {sorted(shapes)}")
    masks_canvas = [letterbox_mask(mask, canvas_size) for mask in masks_native]
    diagonal = math.hypot(canvas_size, canvas_size)
    tolerances_px = tuple(fraction * diagonal for fraction in tolerance_fractions)
    rows: list[dict[str, object]] = []
    for left_index, right_index in itertools.combinations(range(len(mask_rows)), 2):
        left_row = mask_rows[left_index]
        right_row = mask_rows[right_index]
        native_dice = dice(masks_native[left_index], masks_native[right_index])
        boundary_dice_values, normalized_assd, normalized_hd95 = boundary_and_surface_metrics(
            masks_canvas[left_index], masks_canvas[right_index], tolerances_px
        )
        row: dict[str, object] = {
            "isic_id": isic_id,
            "split": split,
            "annotator_a": left_row["annotator"],
            "annotator_b": right_row["annotator"],
            "tool_a": left_row["tool"],
            "tool_b": right_row["tool"],
            "skill_a": left_row["skill_level"],
            "skill_b": right_row["skill_level"],
            "annotator_pair": pair_key(left_row, right_row, "annotator"),
            "tool_pair": pair_key(left_row, right_row, "tool"),
            "skill_pair": pair_key(left_row, right_row, "skill_level"),
            "mask_file_a": left_row["seg_filename"],
            "mask_file_b": right_row["seg_filename"],
            "segmentation_disagreement_raw": 1.0 - native_dice,
            "resolution_invariant_boundary_disagreement_raw": float(
                1.0 - np.mean(boundary_dice_values)
            ),
            "normalized_assd": normalized_assd,
            "normalized_hd95": normalized_hd95,
            "canvas_size": canvas_size,
            "original_width": masks_native[0].shape[1],
            "original_height": masks_native[0].shape[0],
        }
        for fraction, tolerance, value in zip(
            tolerance_fractions, tolerances_px, boundary_dice_values
        ):
            label = f"{100 * fraction:g}pct_diagonal"
            row[f"boundary_dice_{label}"] = value
            row[f"boundary_disagreement_{label}"] = 1.0 - value
            row[f"boundary_tolerance_px_{label}"] = tolerance
        rows.append(row)
    return rows


def categorical_design(
    frame: pd.DataFrame,
    annotators: list[str],
    tool_pairs: list[str],
    skill_pairs: list[str],
) -> tuple[np.ndarray, list[str]]:
    columns = [np.ones(len(frame), dtype=float)]
    names = ["intercept"]
    for annotator in annotators:
        columns.append(
            (
                frame["annotator_a"].eq(annotator).astype(float)
                + frame["annotator_b"].eq(annotator).astype(float)
            ).to_numpy()
        )
        names.append(f"annotator::{annotator}")
    for category in tool_pairs:
        columns.append(frame["tool_pair"].eq(category).astype(float).to_numpy())
        names.append(f"tool_pair::{category}")
    for category in skill_pairs:
        columns.append(frame["skill_pair"].eq(category).astype(float).to_numpy())
        names.append(f"skill_pair::{category}")
    return np.column_stack(columns), names


def adjust_metric(
    pair_frame: pd.DataFrame,
    metric: str,
    ridge_penalty: float,
    annotators: list[str],
    tool_pairs: list[str],
    skill_pairs: list[str],
) -> tuple[np.ndarray, pd.DataFrame, dict[str, float]]:
    design, names = categorical_design(pair_frame, annotators, tool_pairs, skill_pairs)
    training = pair_frame["split"].eq(TRAIN_SPLIT).to_numpy()
    x_train = design[training]
    y_train = pair_frame.loc[training, metric].to_numpy(dtype=float)
    penalty = np.eye(design.shape[1], dtype=float) * ridge_penalty
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(x_train.T @ x_train + penalty, x_train.T @ y_train)
    fitted = design @ coefficients
    reference = float(np.mean(fitted[training]))
    adjusted = np.clip(pair_frame[metric].to_numpy(dtype=float) - (fitted - reference), 0.0, 1.0)
    fitted_train = fitted[training]
    residual_sum = float(np.sum((y_train - fitted_train) ** 2))
    total_sum = float(np.sum((y_train - np.mean(y_train)) ** 2))
    metadata = {
        "training_pairs": int(training.sum()),
        "ridge_penalty": ridge_penalty,
        "training_rater_effect_r2": 1.0 - residual_sum / total_sum if total_sum > 0 else math.nan,
        "reference_mean_fitted_effect": reference,
    }
    coefficient_frame = pd.DataFrame(
        {
            "metric": metric,
            "feature": names,
            "coefficient": coefficients,
        }
    )
    return adjusted, coefficient_frame, metadata


def image_targets(pair_frame: pd.DataFrame, split: pd.DataFrame) -> pd.DataFrame:
    aggregate = (
        pair_frame.groupby(["isic_id", "split"], as_index=False)
        .agg(
            n_human_mask_pairs=("segmentation_disagreement_raw", "size"),
            n_unique_annotators=("annotator_a", lambda values: len(set(values))),
            segmentation_disagreement_raw=("segmentation_disagreement_raw", "mean"),
            rater_adjusted_segmentation_disagreement=(
                "rater_adjusted_segmentation_disagreement_pair",
                "mean",
            ),
            resolution_invariant_boundary_disagreement_raw=(
                "resolution_invariant_boundary_disagreement_raw",
                "mean",
            ),
            rater_adjusted_boundary_disagreement=(
                "rater_adjusted_boundary_disagreement_pair",
                "mean",
            ),
            normalized_assd=("normalized_assd", "mean"),
            normalized_hd95=("normalized_hd95", "mean"),
            adjusted_segmentation_pair_sd=(
                "rater_adjusted_segmentation_disagreement_pair",
                "std",
            ),
            adjusted_boundary_pair_sd=("rater_adjusted_boundary_disagreement_pair", "std"),
        )
    )
    aggregate["adjusted_segmentation_pair_sd"] = aggregate[
        "adjusted_segmentation_pair_sd"
    ].fillna(0.0)
    aggregate["adjusted_boundary_pair_sd"] = aggregate[
        "adjusted_boundary_pair_sd"
    ].fillna(0.0)
    aggregate["n_human_masks"] = (
        (1.0 + np.sqrt(1.0 + 8.0 * aggregate["n_human_mask_pairs"])) / 2.0
    ).round().astype(int)
    aggregate["target_precision_weight"] = np.sqrt(aggregate["n_human_mask_pairs"])
    keep = [
        "isic_id",
        "split",
        "group_id",
        "group_level",
        "patient_id",
        "lesion_id",
        "image_path",
        "image_width",
        "image_height",
        "target",
        "benign_malignant",
        "diagnostic_label_eligible",
    ]
    available = [column for column in keep if column in split.columns]
    return split[available].merge(aggregate, on=["isic_id", "split"], validate="one_to_one")


def audit_targets(targets: pd.DataFrame, pair_frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    diagonal = np.hypot(
        pd.to_numeric(targets["image_width"]), pd.to_numeric(targets["image_height"])
    )
    metrics = [
        "segmentation_disagreement_raw",
        "rater_adjusted_segmentation_disagreement",
        "resolution_invariant_boundary_disagreement_raw",
        "rater_adjusted_boundary_disagreement",
        "normalized_assd",
        "normalized_hd95",
    ]
    for split_name in ("all",) + SPLITS:
        subset = targets if split_name == "all" else targets[targets["split"] == split_name]
        subset_diagonal = diagonal.loc[subset.index]
        for metric in metrics:
            values = subset[metric].to_numpy(dtype=float)
            rho = stats.spearmanr(values, subset_diagonal).statistic if len(values) >= 3 else math.nan
            rows.append(
                {
                    "split": split_name,
                    "metric": metric,
                    "n": len(values),
                    "mean": float(np.mean(values)),
                    "sd": float(np.std(values, ddof=1)),
                    "q01": float(np.quantile(values, 0.01)),
                    "q25": float(np.quantile(values, 0.25)),
                    "median": float(np.quantile(values, 0.50)),
                    "q75": float(np.quantile(values, 0.75)),
                    "q99": float(np.quantile(values, 0.99)),
                    "fraction_at_or_below_0_01": float(np.mean(values <= 0.01)),
                    "fraction_at_or_above_0_99": float(np.mean(values >= 0.99)),
                    "spearman_with_original_diagonal": float(rho),
                }
            )
    pair_counts = pair_frame.groupby("isic_id").size()
    rows.append(
        {
            "split": "all",
            "metric": "images_with_one_observed_mask_pair",
            "n": int((pair_counts == 1).sum()),
            "mean": float((pair_counts == 1).mean()),
        }
    )
    return pd.DataFrame(rows)


def main() -> int:
    args = parse_args()
    if args.canvas_size < 128 or args.ridge_penalty < 0 or args.num_workers < 1:
        raise ValueError("Invalid canvas size, ridge penalty, or worker count.")
    tolerances = tuple(sorted(set(float(value) for value in args.boundary_tolerance_fractions)))
    if not tolerances or any(value <= 0 or value >= 0.1 for value in tolerances):
        raise ValueError("Boundary tolerance fractions must lie within (0, 0.1).")
    ensure_empty_output(args.output_dir)
    split, masks_by_image = load_inputs(args.split_manifest, args.seg_metadata, args.mask_dir)
    tasks = [
        (
            str(row["isic_id"]),
            str(row["split"]),
            masks_by_image[str(row["isic_id"])],
            args.mask_dir,
            args.canvas_size,
            tolerances,
        )
        for row in split.to_dict("records")
    ]
    print(f"Computing resolution-invariant metrics for {len(tasks)} images", flush=True)
    pair_rows: list[dict[str, object]] = []
    if args.num_workers == 1:
        iterator = map(process_case, tasks)
        for rows in iterator:
            pair_rows.extend(rows)
    else:
        with ProcessPoolExecutor(max_workers=args.num_workers) as executor:
            for index, rows in enumerate(executor.map(process_case, tasks), start=1):
                pair_rows.extend(rows)
                if index % 250 == 0:
                    print(f"processed {index}/{len(tasks)} images", flush=True)
    pair_frame = pd.DataFrame(pair_rows).sort_values(
        ["isic_id", "annotator_a", "annotator_b"]
    ).reset_index(drop=True)
    if len(pair_frame) != 3103:
        raise ValueError(f"Expected 3,103 human-human pairs; found {len(pair_frame)}.")

    annotators = sorted(set(pair_frame["annotator_a"]) | set(pair_frame["annotator_b"]))
    tool_pairs = sorted(set(pair_frame["tool_pair"]))
    skill_pairs = sorted(set(pair_frame["skill_pair"]))
    effect_tables: list[pd.DataFrame] = []
    effect_metadata: dict[str, object] = {}
    for raw_metric, adjusted_name in (
        (
            "segmentation_disagreement_raw",
            "rater_adjusted_segmentation_disagreement_pair",
        ),
        (
            "resolution_invariant_boundary_disagreement_raw",
            "rater_adjusted_boundary_disagreement_pair",
        ),
    ):
        adjusted, coefficients, metadata = adjust_metric(
            pair_frame,
            raw_metric,
            args.ridge_penalty,
            annotators,
            tool_pairs,
            skill_pairs,
        )
        pair_frame[adjusted_name] = adjusted
        effect_tables.append(coefficients)
        effect_metadata[raw_metric] = metadata

    targets = image_targets(pair_frame, split)
    audit = audit_targets(targets, pair_frame)
    effects = pd.concat(effect_tables, ignore_index=True)
    pair_frame.to_csv(args.output_dir / "pairwise_resolution_invariant_metrics.csv", index=False)
    targets.to_csv(args.output_dir / "image_level_rater_adjusted_targets.csv", index=False)
    effects.to_csv(args.output_dir / "training_only_rater_effect_coefficients.csv", index=False)
    audit.to_csv(args.output_dir / "target_learnability_audit.csv", index=False)

    overall = audit[audit["split"].eq("all")].set_index("metric")
    primary = overall.loc["rater_adjusted_segmentation_disagreement"]
    boundary_primary = overall.loc["rater_adjusted_boundary_disagreement"]
    readiness = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "split_manifest": str(args.split_manifest.resolve().relative_to(ROOT)),
        "split_manifest_sha256": sha256_file(args.split_manifest),
        "segmentation_metadata_sha256": sha256_file(args.seg_metadata),
        "canvas_size": args.canvas_size,
        "boundary_tolerance_fractions_of_canvas_diagonal": tolerances,
        "ridge_penalty": args.ridge_penalty,
        "rater_effect_fit_roles": [TRAIN_SPLIT],
        "calibration_or_test_outcomes_used_for_rater_effect_fit": False,
        "n_images": len(targets),
        "n_pairs": len(pair_frame),
        "n_annotators": len(annotators),
        "effect_fit": effect_metadata,
        "primary_scalar_target": "rater_adjusted_segmentation_disagreement",
        "primary_boundary_target": "rater_adjusted_boundary_disagreement",
        "primary_endpoint_saturation_fraction": float(
            primary["fraction_at_or_below_0_01"] + primary["fraction_at_or_above_0_99"]
        ),
        "boundary_endpoint_saturation_fraction": float(
            boundary_primary["fraction_at_or_below_0_01"]
            + boundary_primary["fraction_at_or_above_0_99"]
        ),
        "primary_spearman_with_original_diagonal": float(
            primary["spearman_with_original_diagonal"]
        ),
        "boundary_spearman_with_original_diagonal": float(
            boundary_primary["spearman_with_original_diagonal"]
        ),
        "readiness_rules": {
            "primary_endpoint_saturation_below_0_10": bool(
                primary["fraction_at_or_below_0_01"]
                + primary["fraction_at_or_above_0_99"]
                < 0.10
            ),
            "boundary_endpoint_saturation_below_0_10": bool(
                boundary_primary["fraction_at_or_below_0_01"]
                + boundary_primary["fraction_at_or_above_0_99"]
                < 0.10
            ),
            "absolute_primary_resolution_correlation_below_0_10": bool(
                abs(primary["spearman_with_original_diagonal"]) < 0.10
            ),
            "absolute_boundary_resolution_correlation_below_0_10": bool(
                abs(boundary_primary["spearman_with_original_diagonal"]) < 0.10
            ),
        },
    }
    (args.output_dir / "target_design_and_readiness.json").write_text(
        json.dumps(readiness, indent=2) + "\n", encoding="utf-8"
    )
    (args.output_dir / "README.md").write_text(
        "# Stage J — resolution-invariant, rater-adjusted disagreement targets\n\n"
        "Human masks were letterboxed to a common canvas without aspect-ratio distortion. "
        "Boundary Dice uses diagonal-relative tolerances of 0.5%, 1%, and 2%. "
        "Rater, tool-pair, and skill-pair effects were estimated with ridge shrinkage "
        "from training pairs only and removed before image-level aggregation. "
        "The primary scalar target is `rater_adjusted_segmentation_disagreement`; "
        "the primary boundary target is `rater_adjusted_boundary_disagreement`. "
        "Calibration and held-out outcomes did not fit the adjustment model.\n",
        encoding="utf-8",
    )
    print(f"Built {len(targets)} image targets from {len(pair_frame)} human-mask pairs.")
    print(json.dumps(readiness["readiness_rules"], indent=2))
    print(f"Output: {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
