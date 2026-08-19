"""Freeze the spatial-map, ablation, and grouped nested OOF protocol.

This script is intentionally result-blind.  It creates immutable outer/inner
group assignments from the non-test cohort and records the endpoints and model
comparisons before any new model is fitted.
"""

from __future__ import annotations

import hashlib
import json
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "data" / "experiments" / "major_revision"
SPLIT_PATH = (
    EXPERIMENT_ROOT
    / "stage_a_grouped_four_way_split"
    / "ima_four_way_split_manifest.csv"
)
TARGET_PATH = (
    EXPERIMENT_ROOT
    / "stage_j_resolution_invariant_rater_targets"
    / "image_level_rater_adjusted_targets.csv"
)
DUPLICATE_PATH = (
    EXPERIMENT_ROOT
    / "stage_a_grouped_four_way_split"
    / "ima_duplicate_pairs.csv"
)
OUTPUT_DIR = (
    EXPERIMENT_ROOT
    / "stage_o_frozen_spatial_ablation_grouped_nested_oof_protocol"
)

TEST_ROLE = "held_out_test"
NON_TEST_ROLES = (
    "training",
    "model_selection_validation",
    "independent_calibration",
)
TARGET = "rater_adjusted_boundary_disagreement"
OUTER_FOLDS = 3
INNER_VALIDATION_FRACTION = 0.20
SEED = 2026072401


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_empty_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite frozen protocol: {path}")
    path.mkdir(parents=True, exist_ok=True)


def round_robin_assign(
    groups: pd.DataFrame,
    strata_column: str,
    n_bins: int,
    rng: np.random.Generator,
) -> dict[str, int]:
    assignment: dict[str, int] = {}
    bin_images = np.zeros(n_bins, dtype=int)
    for _, stratum in groups.groupby(strata_column, sort=True):
        records = stratum.to_dict("records")
        rng.shuffle(records)
        records.sort(key=lambda row: int(row["n_images"]), reverse=True)
        for row in records:
            candidates = np.flatnonzero(bin_images == bin_images.min())
            chosen = int(rng.choice(candidates))
            assignment[str(row["group_id"])] = chosen
            bin_images[chosen] += int(row["n_images"])
    return assignment


def duplicate_crossing_count(
    duplicate_frame: pd.DataFrame,
    image_to_role: dict[str, str],
) -> int:
    if "near_duplicate_decision" in duplicate_frame.columns:
        duplicate_frame = duplicate_frame[
            duplicate_frame["near_duplicate_decision"].eq("merged_high_confidence")
        ]
    columns = list(duplicate_frame.columns)
    left_candidates = [
        column for column in columns if column.lower() in {"isic_id_a", "left_isic_id", "image_a"}
    ]
    right_candidates = [
        column for column in columns if column.lower() in {"isic_id_b", "right_isic_id", "image_b"}
    ]
    if not left_candidates or not right_candidates:
        return -1
    left_column, right_column = left_candidates[0], right_candidates[0]
    crossings = 0
    for left, right in duplicate_frame[[left_column, right_column]].itertuples(
        index=False, name=None
    ):
        left_role = image_to_role.get(str(left))
        right_role = image_to_role.get(str(right))
        if left_role and right_role and left_role != right_role:
            crossings += 1
    return crossings


def main() -> int:
    require_empty_output(OUTPUT_DIR)
    split = pd.read_csv(SPLIT_PATH, dtype=str).fillna("")
    targets = pd.read_csv(TARGET_PATH)
    required = {"isic_id", "split", "group_id", "file_sha256", "phash_hex"}
    missing = sorted(required.difference(split.columns))
    if missing:
        raise ValueError(f"Split manifest missing columns: {missing}")
    target_required = {"isic_id", "split", TARGET, "n_human_masks"}
    missing = sorted(target_required.difference(targets.columns))
    if missing:
        raise ValueError(f"Target table missing columns: {missing}")

    split_columns = [
        "isic_id",
        "split",
        "group_id",
        "image_path",
        "file_sha256",
        "phash_hex",
    ]
    cohort = split.loc[split["split"].isin(NON_TEST_ROLES), split_columns].merge(
        targets[["isic_id", "split", TARGET, "n_human_masks"]],
        on=["isic_id", "split"],
        how="inner",
        validate="one_to_one",
    )
    if len(cohort) != int(split["split"].isin(NON_TEST_ROLES).sum()):
        raise ValueError("Non-test images and target rows are not one-to-one.")
    if cohort["group_id"].eq("").any():
        raise ValueError("Every image must have a frozen group_id.")

    cohort["target_quartile"] = pd.qcut(
        cohort[TARGET].rank(method="first"),
        q=4,
        labels=["q1", "q2", "q3", "q4"],
    ).astype(str)
    cohort["mask_bin"] = np.select(
        [cohort["n_human_masks"].eq(2), cohort["n_human_masks"].eq(3)],
        ["2", "3"],
        default="4+",
    )
    group_frame = (
        cohort.groupby("group_id", as_index=False)
        .agg(
            n_images=("isic_id", "size"),
            target_mean=(TARGET, "mean"),
            original_split=("split", lambda x: "|".join(sorted(set(x)))),
            target_quartile=("target_quartile", lambda x: x.mode().iloc[0]),
            mask_bin=("mask_bin", lambda x: x.mode().iloc[0]),
        )
    )
    if group_frame["original_split"].str.contains(r"\|").any():
        raise ValueError("A frozen group crosses original four-way roles.")
    group_frame["outer_stratum"] = (
        group_frame["original_split"]
        + "|"
        + group_frame["target_quartile"]
        + "|"
        + group_frame["mask_bin"]
    )

    rng = np.random.default_rng(SEED)
    outer_assignment = round_robin_assign(
        group_frame, "outer_stratum", OUTER_FOLDS, rng
    )
    cohort["outer_fold"] = cohort["group_id"].map(outer_assignment).astype(int)

    for outer_fold in range(OUTER_FOLDS):
        role_column = f"outer_{outer_fold}_role"
        cohort[role_column] = "outer_training"
        cohort.loc[cohort["outer_fold"].eq(outer_fold), role_column] = "outer_test"
        eligible_groups = group_frame[
            ~group_frame["group_id"].map(outer_assignment).eq(outer_fold)
        ].copy()
        eligible_groups["inner_stratum"] = (
            eligible_groups["original_split"]
            + "|"
            + eligible_groups["target_quartile"]
            + "|"
            + eligible_groups["mask_bin"]
        )
        n_inner_bins = int(round(1.0 / INNER_VALIDATION_FRACTION))
        inner_assignment = round_robin_assign(
            eligible_groups,
            "inner_stratum",
            n_inner_bins,
            np.random.default_rng(SEED + 100 + outer_fold),
        )
        inner_validation_groups = {
            group_id for group_id, bin_index in inner_assignment.items() if bin_index == 0
        }
        cohort.loc[
            cohort["group_id"].isin(inner_validation_groups), role_column
        ] = "inner_validation"

    fold_rows: list[dict[str, object]] = []
    audit_rows: list[dict[str, object]] = []
    duplicate_frame = pd.read_csv(DUPLICATE_PATH, dtype=str).fillna("")
    for outer_fold in range(OUTER_FOLDS):
        role_column = f"outer_{outer_fold}_role"
        for role, frame in cohort.groupby(role_column, sort=True):
            fold_rows.append(
                {
                    "outer_fold": outer_fold,
                    "nested_role": role,
                    "n_images": len(frame),
                    "n_groups": frame["group_id"].nunique(),
                    "n_masks": int(frame["n_human_masks"].sum()),
                    "target_mean": float(frame[TARGET].mean()),
                    "target_sd": float(frame[TARGET].std(ddof=1)),
                    "high_target_fraction": float(
                        frame[TARGET].ge(cohort[TARGET].quantile(0.75)).mean()
                    ),
                }
            )
        group_role_counts = cohort.groupby("group_id")[role_column].nunique()
        sha_role_counts = cohort.groupby("file_sha256")[role_column].nunique()
        image_to_role = dict(zip(cohort["isic_id"], cohort[role_column]))
        audit_rows.extend(
            [
                {
                    "outer_fold": outer_fold,
                    "audit": "groups_crossing_nested_roles",
                    "value": int(group_role_counts.gt(1).sum()),
                    "pass": bool(not group_role_counts.gt(1).any()),
                },
                {
                    "outer_fold": outer_fold,
                    "audit": "exact_image_hashes_crossing_nested_roles",
                    "value": int(sha_role_counts.gt(1).sum()),
                    "pass": bool(not sha_role_counts.gt(1).any()),
                },
                {
                    "outer_fold": outer_fold,
                    "audit": "known_duplicate_pairs_crossing_nested_roles",
                    "value": duplicate_crossing_count(duplicate_frame, image_to_role),
                    "pass": duplicate_crossing_count(duplicate_frame, image_to_role) == 0,
                },
            ]
        )

    audit = pd.DataFrame(audit_rows)
    if not audit["pass"].all():
        raise RuntimeError(f"Nested split leakage audit failed:\n{audit}")
    if set(split.loc[split["split"].eq(TEST_ROLE), "isic_id"]) & set(cohort["isic_id"]):
        raise RuntimeError("Held-out test images entered the nested OOF cohort.")

    output_columns = [
        "isic_id",
        "group_id",
        "split",
        "image_path",
        "file_sha256",
        "phash_hex",
        TARGET,
        "n_human_masks",
        "target_quartile",
        "mask_bin",
        "outer_fold",
    ] + [f"outer_{fold}_role" for fold in range(OUTER_FOLDS)]
    cohort[output_columns].sort_values(["outer_fold", "group_id", "isic_id"]).to_csv(
        OUTPUT_DIR / "non_test_grouped_nested_oof_manifest.csv", index=False
    )
    pd.DataFrame(fold_rows).to_csv(OUTPUT_DIR / "fold_balance.csv", index=False)
    audit.to_csv(OUTPUT_DIR / "leakage_audit.csv", index=False)

    protocol = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "status": "frozen_before_new_training_or_spatial_map_evaluation",
        "cohort": {
            "included_original_roles": list(NON_TEST_ROLES),
            "excluded_original_role": TEST_ROLE,
            "n_images": int(len(cohort)),
            "n_groups": int(cohort["group_id"].nunique()),
            "rationale": (
                "The previously opened held-out test is excluded. All predictions are "
                "generated out-of-fold under an outer group split; early stopping uses "
                "only the corresponding inner validation groups."
            ),
        },
        "split_design": {
            "outer_folds": OUTER_FOLDS,
            "inner_validation_fraction_of_outer_development_groups": (
                INNER_VALIDATION_FRACTION
            ),
            "group_key": "stage_a frozen group_id",
            "stratification": [
                "original non-test role",
                "global target quartile",
                "human-mask count category (2, 3, 4+)",
            ],
            "seed": SEED,
        },
        "target": {
            "case_level_primary": TARGET,
            "spatial_reference": (
                "pixelwise variance of letterboxed human binary masks; evaluated within "
                "the 2%-of-diagonal dilated union-of-human-boundaries band"
            ),
        },
        "models": {
            "rater_conditioned_full": (
                "ResNet18 U-Net conditioned on annotator, tool, and skill; virtual-rater "
                "probability variance is the spatial map"
            ),
            "rater_conditioned_annotator_only_ablation": (
                "same architecture and optimization, annotator conditioning only"
            ),
            "unconditioned_mc_dropout_segmentation": (
                "same U-Net backbone without rater conditioning; MC-dropout samples form "
                "the probabilistic segmentation baseline"
            ),
            "direct_image_regression": (
                "ResNet18 image-only scalar regressor trained directly on the frozen "
                "rater-adjusted boundary disagreement target"
            ),
        },
        "training": {
            "image_size": 256,
            "maximum_epochs": 24,
            "early_stopping_patience": 6,
            "batch_size": 16,
            "learning_rate": 3e-4,
            "weight_decay": 1e-4,
            "dropout": 0.20,
            "pretrained_encoder": "data/pretrained/resnet18-f37072fd.pth",
            "one_fixed_seed_per_outer_fold": [2026072411, 2026072412, 2026072413],
            "selection_endpoint": "inner-validation total supervised loss",
        },
        "spatial_endpoints": {
            "primary": [
                "within-boundary-band pixelwise Spearman correlation",
                "within-boundary-band pixelwise average precision for any human-mask disagreement",
            ],
            "secondary": [
                "within-boundary-band AUROC",
                "top-20%-predicted-uncertainty capture of empirical disagreement mass",
                "top-10%-predicted-uncertainty capture of empirical disagreement mass",
            ],
            "comparators": [
                "mean-segmentation predictive entropy",
                "unconditioned MC-dropout probability variance",
            ],
        },
        "case_level_endpoints": {
            "primary": "Spearman correlation with frozen case-level target",
            "secondary": [
                "MAE",
                "R-squared",
                "AUROC and average precision for top-quartile target",
                "annotation-allocation target enrichment at 10%, 20%, and 30% budgets",
            ],
        },
        "inference": {
            "virtual_rater_panel": "derived from outer-training masks only",
            "mc_dropout_passes": 27,
            "manual_masks_read_at_test_time": False,
            "oracle_case_metadata_read_at_test_time": False,
        },
        "statistics": {
            "resampling_unit": "frozen group_id",
            "bootstrap_replicates": 2000,
            "confidence_level": 0.95,
            "paired_method_contrasts": True,
            "multiplicity": "Holm adjustment within spatial and case-level endpoint families",
        },
        "claim_rule": (
            "If the full rater-conditioned model does not improve spatial localization "
            "and case-level ranking over both direct regression and probabilistic "
            "segmentation baselines, the manuscript will describe it as a feasibility "
            "comparison rather than a superior allocation method."
        ),
    }
    (OUTPUT_DIR / "frozen_protocol.json").write_text(
        json.dumps(protocol, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    hashes = {
        str(path.relative_to(ROOT)): sha256_file(path)
        for path in (SPLIT_PATH, TARGET_PATH, DUPLICATE_PATH, Path(__file__))
    }
    (OUTPUT_DIR / "input_hashes.json").write_text(
        json.dumps(hashes, indent=2), encoding="utf-8"
    )
    readme = f"""# Frozen spatial validation, ablation, and grouped nested OOF protocol

This directory was created before the new model fits and quantitative spatial-map
analysis. It contains {len(cohort):,} non-test images in
{cohort['group_id'].nunique():,} frozen groups. The previously opened held-out test
role is excluded.

For each of {OUTER_FOLDS} outer folds, every group appears exactly once as outer
test. Early stopping is restricted to the fold-specific inner-validation groups.
`leakage_audit.csv` must contain only passing rows before training begins.

The protocol and method-comparison claim rule are immutable. Any later deviation
must be written to a new stage, never edited into this frozen stage.
"""
    (OUTPUT_DIR / "README.md").write_text(readme, encoding="utf-8")
    print(f"Frozen protocol written to {OUTPUT_DIR}")
    print(pd.DataFrame(fold_rows).to_string(index=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
