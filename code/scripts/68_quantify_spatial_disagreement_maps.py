"""Quantitatively validate spatial disagreement maps on the frozen validation role.

The image-only prediction is completed before human masks are loaded. Human
masks are then used only as spatial reference labels. Metrics are macro-averaged
over cases within a resolution-invariant boundary band so background pixels
cannot dominate the result.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from PIL import Image
from scipy import ndimage, stats
from sklearn.metrics import average_precision_score, roc_auc_score
from torch.cuda.amp import autocast


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "data" / "experiments" / "major_revision"
DEFAULT_MANIFEST = (
    EXPERIMENT_ROOT
    / "stage_a_grouped_four_way_split"
    / "ima_four_way_split_manifest.csv"
)
DEFAULT_TARGETS = (
    EXPERIMENT_ROOT
    / "stage_j_resolution_invariant_rater_targets"
    / "image_level_rater_adjusted_targets.csv"
)
DEFAULT_METADATA = (
    ROOT / "data" / "raw" / "ima_plus_plus" / "seg_metadata_multiannotator_subset.csv"
)
DEFAULT_MASK_DIR = ROOT / "data" / "raw" / "ima_plus_plus" / "segs"
DEFAULT_RUNS = (
    EXPERIMENT_ROOT / "stage_k_rater_conditioned_probabilistic_segmentation"
)
FORMAL_RUNS = (
    "seed_20260727_formal_v4",
    "seed_20260728_formal_v1",
    "seed_20260729_formal_v1",
)
DEFAULT_OUTPUT = (
    EXPERIMENT_ROOT / "stage_p_quantitative_spatial_disagreement_validation"
)
VALIDATION_ROLE = "model_selection_validation"
IMAGE_SIZE = 256
BOUNDARY_BAND_FRACTION = 0.02
BOOTSTRAP_REPLICATES = 2000
BOOTSTRAP_SEED = 2026072402
INFERENCE_BATCH_SIZE = 8


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--seg-metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--runs-dir", type=Path, default=DEFAULT_RUNS)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def disk(radius: int) -> np.ndarray:
    coordinates = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(coordinates, coordinates, indexing="ij")
    return (xx * xx + yy * yy) <= radius * radius


def binary_boundary(mask: np.ndarray) -> np.ndarray:
    eroded = ndimage.binary_erosion(mask, structure=np.ones((3, 3), dtype=bool))
    return np.logical_xor(mask, eroded)


def load_training_module():
    script = (
        ROOT
        / "code"
        / "scripts"
        / "61_train_rater_conditioned_probabilistic_segmentation.py"
    )
    spec = importlib.util.spec_from_file_location("stage_k_training_for_spatial", script)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import training module: {script}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def finite_spearman(target: np.ndarray, score: np.ndarray) -> float:
    if len(target) < 3 or np.ptp(target) == 0 or np.ptp(score) == 0:
        return float("nan")
    return float(stats.spearmanr(target, score).statistic)


def top_mass_capture(target: np.ndarray, score: np.ndarray, fraction: float) -> float:
    total = float(target.sum())
    if total <= 0:
        return float("nan")
    count = max(1, int(math.ceil(fraction * len(score))))
    indices = np.argpartition(score, -count)[-count:]
    return float(target[indices].sum() / total)


def case_metrics(
    empirical: np.ndarray,
    score: np.ndarray,
    band: np.ndarray,
) -> dict[str, float]:
    target = empirical[band].astype(np.float64)
    prediction = score[band].astype(np.float64)
    labels = target > 0
    prevalence = float(labels.mean()) if len(labels) else float("nan")
    result = {
        "n_band_pixels": int(len(target)),
        "positive_pixel_fraction": prevalence,
        "spearman": finite_spearman(target, prediction),
        "top10_mass_capture": top_mass_capture(target, prediction, 0.10),
        "top20_mass_capture": top_mass_capture(target, prediction, 0.20),
    }
    if labels.any() and (~labels).any():
        result["average_precision"] = float(
            average_precision_score(labels.astype(int), prediction)
        )
        result["auroc"] = float(roc_auc_score(labels.astype(int), prediction))
        result["average_precision_lift"] = float(
            result["average_precision"] / prevalence
        )
    else:
        result["average_precision"] = float("nan")
        result["auroc"] = float("nan")
        result["average_precision_lift"] = float("nan")
    return result


def bootstrap_summary(
    case_frame: pd.DataFrame,
    metric: str,
    rng: np.random.Generator,
) -> tuple[float, float, float, int]:
    valid = case_frame[np.isfinite(case_frame[metric])].copy()
    point = float(valid[metric].mean())
    grouped = valid.groupby("group_id")[metric].agg(["sum", "count"])
    group_sums = grouped["sum"].to_numpy(dtype=float)
    group_counts = grouped["count"].to_numpy(dtype=float)
    n_groups = len(grouped)
    values = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = rng.integers(0, n_groups, size=n_groups)
        values[_] = float(
            group_sums[sampled].sum() / group_counts[sampled].sum()
        )
    return (
        point,
        float(np.quantile(values, 0.025)),
        float(np.quantile(values, 0.975)),
        len(valid),
    )


def paired_bootstrap_difference(
    frame: pd.DataFrame,
    metric: str,
    rng: np.random.Generator,
) -> tuple[float, float, float, float, int]:
    pivot = frame.pivot_table(
        index=["group_id", "isic_id"], columns="map_method", values=metric
    ).dropna(subset=["rater_conditioned_variance", "mean_probability_entropy"])
    difference = (
        pivot["rater_conditioned_variance"] - pivot["mean_probability_entropy"]
    )
    point = float(difference.mean())
    grouped = difference.groupby(level="group_id").agg(["sum", "count"])
    group_sums = grouped["sum"].to_numpy(dtype=float)
    group_counts = grouped["count"].to_numpy(dtype=float)
    n_groups = len(grouped)
    replicates = np.empty(BOOTSTRAP_REPLICATES, dtype=float)
    for _ in range(BOOTSTRAP_REPLICATES):
        sampled = rng.integers(0, n_groups, size=n_groups)
        replicates[_] = float(
            group_sums[sampled].sum() / group_counts[sampled].sum()
        )
    array = replicates
    p_value = float(
        min(1.0, 2.0 * min((array <= 0).mean(), (array >= 0).mean()))
    )
    return (
        point,
        float(np.quantile(array, 0.025)),
        float(np.quantile(array, 0.975)),
        p_value,
        len(difference),
    )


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


def main() -> int:
    args = parse_args()
    final_outputs = {
        "case_level_spatial_metrics.csv",
        "case_level_spatial_reference_audit.csv",
        "spatial_metric_bootstrap_summary.csv",
        "paired_spatial_method_contrasts.csv",
        "run_config.json",
        "README.md",
    }
    if args.output_dir.exists() and any(
        (args.output_dir / name).exists() for name in final_outputs
    ):
        raise FileExistsError(f"Refusing to overwrite completed output: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")

    training = load_training_module()
    manifest = pd.read_csv(args.manifest, dtype=str).fillna("")
    targets = pd.read_csv(args.targets)
    validation = manifest.loc[
        manifest["split"].eq(VALIDATION_ROLE),
        ["isic_id", "group_id", "image_path", "image_width", "image_height"],
    ].merge(
        targets[
            [
                "isic_id",
                "split",
                "rater_adjusted_boundary_disagreement",
                "n_human_masks",
            ]
        ],
        left_on="isic_id",
        right_on="isic_id",
        how="inner",
        validate="one_to_one",
    )
    validation = validation[validation["split"].eq(VALIDATION_ROLE)].copy()
    metadata = pd.read_csv(args.seg_metadata, dtype=str).fillna("")
    metadata = metadata[
        metadata["annotator"].str.match(r"^A\d+$")
        & metadata["ISIC_id"].isin(set(validation["isic_id"]))
    ].drop_duplicates(["ISIC_id", "seg_filename"], keep="last")
    masks_by_image = {
        image_id: frame.sort_values("seg_filename")["seg_filename"].tolist()
        for image_id, frame in metadata.groupby("ISIC_id", sort=True)
    }
    if set(validation["isic_id"]) - set(masks_by_image):
        raise ValueError("At least one validation image has no human masks.")

    models: list[tuple[torch.nn.Module, list[dict[str, object]], dict[str, object]]] = []
    checkpoint_records: list[dict[str, object]] = []
    for run_name in FORMAL_RUNS:
        checkpoint_path = args.runs_dir / run_name / "model_best.pt"
        checkpoint = torch.load(checkpoint_path, map_location=device)
        model = training.RaterConditionedUNet(
            len(checkpoint["annotator_map"]),
            len(checkpoint["tool_map"]),
            len(checkpoint["skill_map"]),
            0.20,
        ).to(device)
        model.load_state_dict(checkpoint["model_state"])
        model.eval()
        profiles = list(checkpoint["virtual_rater_profiles"])
        models.append((model, profiles, checkpoint))
        checkpoint_records.append(
            {
                "run": run_name,
                "path": str(checkpoint_path.relative_to(ROOT)),
                "sha256": sha256_file(checkpoint_path),
                "epoch": int(checkpoint["epoch"]),
                "n_virtual_profiles": len(profiles),
            }
        )

    radius = int(
        round(BOUNDARY_BAND_FRACTION * math.hypot(IMAGE_SIZE, IMAGE_SIZE))
    )
    structure = disk(radius)
    metric_progress_path = args.output_dir / "case_level_spatial_metrics.progress.csv"
    audit_progress_path = args.output_dir / "case_level_spatial_reference_audit.progress.csv"
    if metric_progress_path.exists() and audit_progress_path.exists():
        rows = pd.read_csv(metric_progress_path).to_dict("records")
        diagnostic_rows = pd.read_csv(audit_progress_path).to_dict("records")
        completed_ids = {str(row["isic_id"]) for row in diagnostic_rows}
        print(f"resuming after {len(completed_ids)} completed cases", flush=True)
    else:
        rows: list[dict[str, object]] = []
        diagnostic_rows: list[dict[str, object]] = []
        completed_ids: set[str] = set()
    validation_records = [
        record
        for record in validation.itertuples(index=False)
        if str(record.isic_id) not in completed_ids
    ]
    for batch_start in range(0, len(validation_records), INFERENCE_BATCH_SIZE):
        batch_records = validation_records[
            batch_start : batch_start + INFERENCE_BATCH_SIZE
        ]
        image_tensors: list[torch.Tensor] = []
        for row in batch_records:
            image_path = ROOT / str(row.image_path)
            with Image.open(image_path) as source:
                original = source.convert("RGB")
            canvas, _ = training.letterbox_image_and_mask(
                original, None, IMAGE_SIZE
            )
            image_tensors.append(training.image_tensor(canvas))
        images = torch.stack(image_tensors).to(device)

        # Image-only inference for the whole batch is completed before reference
        # masks from any case in that batch are opened.
        batch_probability_maps: list[torch.Tensor] = []
        with torch.no_grad():
            for model, profiles, _ in models:
                panel_size = len(profiles)
                annotators = torch.tensor(
                    [int(profile["annotator_index"]) for profile in profiles],
                    device=device,
                    dtype=torch.long,
                ).repeat(len(batch_records))
                tools = torch.tensor(
                    [int(profile["tool_index"]) for profile in profiles],
                    device=device,
                    dtype=torch.long,
                ).repeat(len(batch_records))
                skills = torch.tensor(
                    [int(profile["skill_index"]) for profile in profiles],
                    device=device,
                    dtype=torch.long,
                ).repeat(len(batch_records))
                expanded_images = (
                    images[:, None, :, :, :]
                    .expand(len(batch_records), panel_size, *images.shape[1:])
                    .reshape(
                        len(batch_records) * panel_size,
                        *images.shape[1:],
                    )
                )
                with autocast(enabled=device.type == "cuda"):
                    logits, _ = model(
                        expanded_images,
                        annotators,
                        tools,
                        skills,
                    )
                batch_probability_maps.append(
                    torch.sigmoid(logits[:, 0])
                    .float()
                    .reshape(
                        len(batch_records),
                        panel_size,
                        IMAGE_SIZE,
                        IMAGE_SIZE,
                    )
                    .cpu()
                )
        batch_stack = torch.cat(batch_probability_maps, dim=1)

        for within_batch, row in enumerate(batch_records):
            stack = batch_stack[within_batch]
            predicted_variance = stack.var(dim=0, unbiased=False).numpy()
            predicted_mean = stack.mean(dim=0).numpy()
            clipped = np.clip(predicted_mean, 1e-6, 1.0 - 1e-6)
            entropy = (
                -(
                    clipped * np.log(clipped)
                    + (1.0 - clipped) * np.log(1.0 - clipped)
                )
                / math.log(2.0)
            )

            human_masks: list[np.ndarray] = []
            for filename in masks_by_image[str(row.isic_id)]:
                with Image.open(args.mask_dir / filename) as source:
                    mask = source.convert("L")
                letterboxed = training.letterbox_mask_for_image_size(
                    mask,
                    int(row.image_width),
                    int(row.image_height),
                    IMAGE_SIZE,
                )
                human_masks.append(np.asarray(letterboxed, dtype=np.uint8) > 0)
            human_stack = np.stack(human_masks).astype(np.float32)
            human_mean = human_stack.mean(axis=0)
            empirical_variance = human_mean * (1.0 - human_mean)
            union_boundary = np.logical_or.reduce(
                [binary_boundary(mask) for mask in human_stack.astype(bool)]
            )
            boundary_band = ndimage.binary_dilation(
                union_boundary, structure=structure
            )
            if not boundary_band.any():
                raise ValueError(f"Empty boundary band for {row.isic_id}")

            diagnostic_rows.append(
                {
                    "isic_id": row.isic_id,
                    "group_id": row.group_id,
                    "n_human_masks_loaded": len(human_masks),
                    "n_human_masks_in_target_table": int(row.n_human_masks),
                    "n_boundary_band_pixels": int(boundary_band.sum()),
                    "n_disagreement_pixels_in_band": int(
                        np.logical_and(empirical_variance > 0, boundary_band).sum()
                    ),
                    "empirical_disagreement_mass": float(
                        empirical_variance[boundary_band].sum()
                    ),
                    "predicted_variance_mean_in_band": float(
                        predicted_variance[boundary_band].mean()
                    ),
                    "entropy_mean_in_band": float(entropy[boundary_band].mean()),
                    "manual_mask_read_during_image_only_inference": False,
                }
            )
            for method, score in (
                ("rater_conditioned_variance", predicted_variance),
                ("mean_probability_entropy", entropy),
            ):
                metrics = case_metrics(empirical_variance, score, boundary_band)
                rows.append(
                    {
                        "isic_id": row.isic_id,
                        "group_id": row.group_id,
                        "map_method": method,
                        **metrics,
                    }
                )
        del images, batch_stack, batch_probability_maps
        pd.DataFrame(rows).to_csv(metric_progress_path, index=False)
        pd.DataFrame(diagnostic_rows).to_csv(audit_progress_path, index=False)
        completed = len(completed_ids) + min(
            batch_start + INFERENCE_BATCH_SIZE, len(validation_records)
        )
        print(
            f"quantified {completed}/{len(validation)} validation cases",
            flush=True,
        )

    case_frame = pd.DataFrame(rows)
    diagnostic_frame = pd.DataFrame(diagnostic_rows)
    case_frame.to_csv(args.output_dir / "case_level_spatial_metrics.csv", index=False)
    diagnostic_frame.to_csv(
        args.output_dir / "case_level_spatial_reference_audit.csv", index=False
    )

    metrics = [
        "spearman",
        "average_precision",
        "auroc",
        "average_precision_lift",
        "top10_mass_capture",
        "top20_mass_capture",
    ]
    summary_rows: list[dict[str, object]] = []
    for method, frame in case_frame.groupby("map_method", sort=True):
        for metric_index, metric in enumerate(metrics):
            point, low, high, n_cases = bootstrap_summary(
                frame,
                metric,
                np.random.default_rng(BOOTSTRAP_SEED + 100 * metric_index),
            )
            summary_rows.append(
                {
                    "map_method": method,
                    "metric": metric,
                    "macro_mean": point,
                    "ci_low": low,
                    "ci_high": high,
                    "n_evaluable_cases": n_cases,
                    "bootstrap_unit": "frozen_group_id",
                }
            )
    pd.DataFrame(summary_rows).to_csv(
        args.output_dir / "spatial_metric_bootstrap_summary.csv", index=False
    )

    contrast_rows: list[dict[str, object]] = []
    for metric_index, metric in enumerate(metrics):
        difference, low, high, p_value, n_pairs = paired_bootstrap_difference(
            case_frame,
            metric,
            np.random.default_rng(BOOTSTRAP_SEED + 1000 + metric_index),
        )
        contrast_rows.append(
            {
                "contrast": "rater_conditioned_variance-minus-mean_probability_entropy",
                "metric": metric,
                "mean_paired_difference": difference,
                "ci_low": low,
                "ci_high": high,
                "p_value": p_value,
                "n_paired_cases": n_pairs,
            }
        )
    adjusted = holm_adjust([row["p_value"] for row in contrast_rows])
    for row, value in zip(contrast_rows, adjusted):
        row["holm_adjusted_p_value"] = value
    pd.DataFrame(contrast_rows).to_csv(
        args.output_dir / "paired_spatial_method_contrasts.csv", index=False
    )

    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256_file(Path(__file__)),
        "analysis_role": VALIDATION_ROLE,
        "role_status": (
            "internal quantitative validation; not an untouched confirmatory test"
        ),
        "device": str(device),
        "image_size": IMAGE_SIZE,
        "boundary_band_fraction_of_canvas_diagonal": BOUNDARY_BAND_FRACTION,
        "boundary_band_radius_pixels": radius,
        "empirical_map": "pixelwise variance across all unique human binary masks",
        "primary_aggregation": "macro mean of per-case metrics",
        "bootstrap_replicates": BOOTSTRAP_REPLICATES,
        "bootstrap_unit": "frozen_group_id",
        "checkpoints": checkpoint_records,
        "manual_masks_read_during_image_only_inference": False,
        "manual_masks_read_after_inference_for_reference_metrics": True,
        "input_hashes": {
            str(path.relative_to(ROOT)): sha256_file(path)
            for path in (args.manifest, args.targets, args.seg_metadata)
        },
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (args.output_dir / "README.md").write_text(
        """# Quantitative spatial disagreement-map validation

The three completed formal rater-conditioned models were applied to every
model-selection validation image with the fixed virtual-rater panel. No manual
mask was opened until image-only probability maps had been generated.

The empirical reference map is the pixelwise variance across all unique human
masks. Metrics are computed only within a 2%-of-canvas-diagonal dilation of the
union of human boundaries, then macro-averaged across cases. The entropy of the
ensemble mean segmentation is the locked within-model comparator. This stage is
an internal quantitative validation and is not described as an untouched test.
""",
        encoding="utf-8",
    )
    print(f"Wrote quantitative spatial validation to {args.output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
