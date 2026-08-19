"""Build a frozen, leakage-audited four-way IMA++ split manifest.

This major-revision script replaces use of the IMA++ package's original
train/validation/test labels for inferential modelling.  It creates one fixed
cohort partition with four mutually exclusive roles:

* training;
* model-selection validation;
* independent calibration; and
* held-out test.

The grouping unit is a conservative connected component of the available
patient and lesion identifiers.  When both identifiers are unavailable, the
image identifier is an explicit fallback group. Exact file-byte matches and
high-confidence perceptual near duplicates are added to the same
connected-component graph before splitting.  This is deliberately more
conservative than the legacy IMA++ source split, which is not patient-safe.

The script writes only beneath ``data/experiments/major_revision`` and refuses
to replace an existing non-empty output directory unless ``--overwrite`` is
specified.  It does not modify the legacy manifests or pilot outputs.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
import random
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd
from PIL import Image


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data"
DEFAULT_PAIR_MANIFEST = DATA_ROOT / "processed" / "manifests" / "ima_softmask_training_pairs.csv"
DEFAULT_IMAGE_METADATA = DATA_ROOT / "raw" / "ima_plus_plus" / "img_metadata.csv"
DEFAULT_OUT_DIR = DATA_ROOT / "experiments" / "major_revision" / "stage_a_grouped_four_way_split"

SPLITS = (
    "training",
    "model_selection_validation",
    "independent_calibration",
    "held_out_test",
)
DEFAULT_RATIOS = {
    "training": 0.60,
    "model_selection_validation": 0.15,
    "independent_calibration": 0.15,
    "held_out_test": 0.10,
}
DISAGREEMENT_STRATA = ("low", "middle", "high")


@dataclass
class ImageHashRecord:
    """Content fingerprints and a small grayscale thumbnail for one image."""

    isic_id: str
    file_sha256: str
    thumbnail_sha256: str
    phash: int
    dhash: int
    thumbnail: np.ndarray
    width: int
    height: int


class UnionFind:
    """Small deterministic union-find implementation for identity components."""

    def __init__(self) -> None:
        self.parent: dict[str, str] = {}
        self.rank: dict[str, int] = {}

    def add(self, item: str) -> None:
        if item not in self.parent:
            self.parent[item] = item
            self.rank[item] = 0

    def find(self, item: str) -> str:
        self.add(item)
        root = item
        while self.parent[root] != root:
            root = self.parent[root]
        while self.parent[item] != item:
            next_item = self.parent[item]
            self.parent[item] = root
            item = next_item
        return root

    def union(self, left: str, right: str) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


class BKTree:
    """BK-tree over 64-bit perceptual hashes for bounded Hamming searches."""

    def __init__(self) -> None:
        self.root: tuple[int, list[int], dict[int, object]] | None = None

    @staticmethod
    def _distance(left: int, right: int) -> int:
        return (left ^ right).bit_count()

    def add(self, value: int, index: int) -> None:
        if self.root is None:
            self.root = (value, [index], {})
            return
        node = self.root
        while True:
            node_value, node_indices, children = node
            distance = self._distance(value, node_value)
            if distance == 0:
                node_indices.append(index)
                return
            if distance not in children:
                children[distance] = (value, [index], {})
                return
            node = children[distance]  # type: ignore[assignment]

    def query(self, value: int, maximum_distance: int) -> list[int]:
        if self.root is None:
            return []
        matches: list[int] = []
        stack: list[tuple[int, list[int], dict[int, object]]] = [self.root]
        while stack:
            node_value, node_indices, children = stack.pop()
            distance = self._distance(value, node_value)
            if distance <= maximum_distance:
                matches.extend(node_indices)
            lower = distance - maximum_distance
            upper = distance + maximum_distance
            for edge_distance, child in children.items():
                if lower <= edge_distance <= upper:
                    stack.append(child)  # type: ignore[arg-type]
        return matches


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pair-manifest", type=Path, default=DEFAULT_PAIR_MANIFEST)
    parser.add_argument("--image-metadata", type=Path, default=DEFAULT_IMAGE_METADATA)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--seed", type=int, default=20260723)
    parser.add_argument(
        "--ratios",
        type=float,
        nargs=4,
        metavar=("TRAIN", "VAL", "CAL", "TEST"),
        default=tuple(DEFAULT_RATIOS[split] for split in SPLITS),
        help="Four split proportions in training, validation, calibration, test order.",
    )
    parser.add_argument(
        "--candidate-phash-distance",
        type=int,
        default=12,
        help="Broad pHash pre-screen threshold for near-duplicate auditing.",
    )
    parser.add_argument(
        "--near-phash-distance",
        type=int,
        default=6,
        help="Maximum pHash Hamming distance for a merged near-duplicate pair.",
    )
    parser.add_argument(
        "--near-dhash-distance",
        type=int,
        default=8,
        help="Maximum dHash Hamming distance for a merged near-duplicate pair.",
    )
    parser.add_argument(
        "--near-correlation", type=float, default=0.985, help="Minimum thumbnail correlation for merge."
    )
    parser.add_argument(
        "--near-mae", type=float, default=0.050, help="Maximum grayscale thumbnail MAE for merge."
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace a prior stage-A output directory. Use only for a deliberate rerun.",
    )
    return parser.parse_args()


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def dct_matrix(size: int) -> np.ndarray:
    positions = np.arange(size, dtype=np.float32)
    frequencies = positions[:, None]
    matrix = np.cos(np.pi / size * (positions + 0.5) * frequencies).astype(np.float32)
    matrix[0, :] *= np.sqrt(1.0 / size)
    matrix[1:, :] *= np.sqrt(2.0 / size)
    return matrix


DCT32 = dct_matrix(32)


def boolean_hash_to_int(bits: np.ndarray) -> int:
    value = 0
    for bit in bits.astype(bool).ravel().tolist():
        value = (value << 1) | int(bit)
    return value


def compute_image_hashes(isic_id: str, path: Path) -> ImageHashRecord:
    file_sha = sha256_file(path)
    with Image.open(path) as image:
        width, height = image.size
        gray = image.convert("L")
        gray32 = np.asarray(gray.resize((32, 32), Image.Resampling.LANCZOS), dtype=np.float32)
        dct = DCT32 @ gray32 @ DCT32.T
        low_frequency = dct[:8, :8].copy().ravel()
        median = float(np.median(low_frequency[1:]))
        phash = boolean_hash_to_int((dct[:8, :8].ravel()[1:] > median))
        # Add a deterministic zero bit so all hashes have a 64-bit textual form.
        phash = (phash << 1) & ((1 << 64) - 1)
        gray9x8 = np.asarray(gray.resize((9, 8), Image.Resampling.LANCZOS), dtype=np.float32)
        dhash = boolean_hash_to_int(gray9x8[:, 1:] > gray9x8[:, :-1])
        thumbnail_uint8 = np.asarray(gray.resize((64, 64), Image.Resampling.LANCZOS), dtype=np.uint8)
        thumbnail_sha = hashlib.sha256(thumbnail_uint8.tobytes()).hexdigest()
        thumbnail = thumbnail_uint8.astype(np.float32) / 255.0
    return ImageHashRecord(
        isic_id=isic_id,
        file_sha256=file_sha,
        thumbnail_sha256=thumbnail_sha,
        phash=phash,
        dhash=dhash,
        thumbnail=thumbnail,
        width=width,
        height=height,
    )


def thumbnail_similarity(left: np.ndarray, right: np.ndarray) -> tuple[float, float]:
    """Return Pearson correlation and mean absolute error for 64-by-64 grayscale thumbnails."""

    left_flat = left.ravel()
    right_flat = right.ravel()
    left_centered = left_flat - left_flat.mean()
    right_centered = right_flat - right_flat.mean()
    denominator = float(np.linalg.norm(left_centered) * np.linalg.norm(right_centered))
    correlation = float(np.dot(left_centered, right_centered) / denominator) if denominator else 0.0
    mae = float(np.mean(np.abs(left_flat - right_flat)))
    return correlation, mae


def hamming_distance(left: int, right: int) -> int:
    return (left ^ right).bit_count()


def read_and_validate_inputs(pair_manifest: Path, image_metadata: Path) -> pd.DataFrame:
    if not pair_manifest.exists():
        raise FileNotFoundError(f"Pair manifest not found: {pair_manifest}")
    if not image_metadata.exists():
        raise FileNotFoundError(f"Image metadata not found: {image_metadata}")

    pairs = pd.read_csv(pair_manifest, dtype=str).fillna("")
    required_pair_columns = {
        "isic_id",
        "image_path",
        "soft_mask_path",
        "pair_status",
        "image_status",
        "benign_malignant",
        "diagnosis_3",
        "uncertainty_index",
        "boundary_disagreement_index",
        "n_human_masks",
        "split_source",
    }
    missing_pair_columns = sorted(required_pair_columns.difference(pairs.columns))
    if missing_pair_columns:
        raise ValueError(f"Pair manifest lacks required columns: {missing_pair_columns}")

    pairs = pairs[(pairs["pair_status"] == "ready") & (pairs["image_status"] == "exists")].copy()
    if pairs.empty:
        raise ValueError("No ready IMA++ image/soft-mask pairs were found.")
    if pairs["isic_id"].duplicated().any():
        duplicate_ids = pairs.loc[pairs["isic_id"].duplicated(keep=False), "isic_id"].unique().tolist()
        raise ValueError(f"Ready pair manifest has non-unique image IDs: {duplicate_ids[:10]}")

    metadata = pd.read_csv(image_metadata, dtype=str).fillna("")
    required_metadata_columns = {"isic_id", "patient_id", "lesion_id"}
    missing_metadata_columns = sorted(required_metadata_columns.difference(metadata.columns))
    if missing_metadata_columns:
        raise ValueError(f"Image metadata lacks required grouping columns: {missing_metadata_columns}")
    metadata = metadata.drop_duplicates("isic_id", keep="last")
    metadata = metadata[["isic_id", "patient_id", "lesion_id"]]

    cohort = pairs.merge(metadata, on="isic_id", how="left", validate="one_to_one").fillna("")
    if cohort["patient_id"].isna().any() or cohort["lesion_id"].isna().any():
        raise AssertionError("Metadata join unexpectedly produced missing values after fillna.")
    cohort["patient_id"] = cohort["patient_id"].astype(str).str.strip()
    cohort["lesion_id"] = cohort["lesion_id"].astype(str).str.strip()
    cohort["benign_malignant"] = cohort["benign_malignant"].astype(str).str.strip().str.lower()
    cohort["target"] = np.where(
        cohort["benign_malignant"].eq("malignant"),
        1,
        np.where(cohort["benign_malignant"].eq("benign"), 0, np.nan),
    )
    cohort["diagnostic_label_eligible"] = cohort["target"].notna()
    cohort["inter_annotator_segmentation_disagreement"] = pd.to_numeric(
        cohort["uncertainty_index"], errors="coerce"
    )
    cohort["legacy_boundary_disagreement_index"] = pd.to_numeric(
        cohort["boundary_disagreement_index"], errors="coerce"
    )
    cohort["n_human_masks"] = pd.to_numeric(cohort["n_human_masks"], errors="coerce")
    if cohort["inter_annotator_segmentation_disagreement"].isna().any():
        bad_ids = cohort.loc[cohort["inter_annotator_segmentation_disagreement"].isna(), "isic_id"].tolist()
        raise ValueError(f"Missing segmentation-disagreement target for ready images: {bad_ids[:10]}")
    if cohort["image_path"].eq("").any():
        raise ValueError("One or more ready pairs do not have an image path.")
    missing_images = [str(ROOT / path) for path in cohort["image_path"] if not (ROOT / path).exists()]
    if missing_images:
        raise FileNotFoundError(f"Ready pair image files are missing (first 10): {missing_images[:10]}")
    return cohort.sort_values("isic_id").reset_index(drop=True)


def assign_disagreement_strata(cohort: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, float]]:
    values = cohort["inter_annotator_segmentation_disagreement"].to_numpy(dtype=float)
    low_cut, high_cut = np.quantile(values, [1 / 3, 2 / 3], method="linear")
    cohort = cohort.copy()
    cohort["disagreement_stratum"] = np.select(
        [values <= low_cut, values <= high_cut],
        ["low", "middle"],
        default="high",
    )
    return cohort, {"low_to_middle_cut": float(low_cut), "middle_to_high_cut": float(high_cut)}


def add_image_hashes(cohort: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, ImageHashRecord]]:
    records: dict[str, ImageHashRecord] = {}
    for index, row in cohort.iterrows():
        image_path = ROOT / str(row["image_path"])
        try:
            records[str(row["isic_id"])] = compute_image_hashes(str(row["isic_id"]), image_path)
        except Exception as exc:  # noqa: BLE001 - report the image ID that breaks an audit.
            raise RuntimeError(f"Could not fingerprint {row['isic_id']} at {image_path}: {exc}") from exc
        if (index + 1) % 250 == 0 or index + 1 == len(cohort):
            print(f"Fingerprinted {index + 1}/{len(cohort)} images", flush=True)
    cohort = cohort.copy()
    cohort["file_sha256"] = cohort["isic_id"].map(lambda item: records[item].file_sha256)
    cohort["thumbnail_sha256"] = cohort["isic_id"].map(lambda item: records[item].thumbnail_sha256)
    cohort["phash_hex"] = cohort["isic_id"].map(lambda item: f"{records[item].phash:016x}")
    cohort["dhash_hex"] = cohort["isic_id"].map(lambda item: f"{records[item].dhash:016x}")
    return cohort, records


def add_edge(
    edge_map: dict[tuple[str, str], set[str]], left: str, right: str, reason: str
) -> None:
    if left == right:
        return
    key = tuple(sorted((left, right)))
    edge_map[key].add(reason)


def find_duplicate_edges(
    cohort: pd.DataFrame,
    hashes: dict[str, ImageHashRecord],
    args: argparse.Namespace,
) -> tuple[pd.DataFrame, dict[tuple[str, str], set[str]]]:
    """Find exact and conservative near-duplicate pairs, retaining rejected candidates too."""

    edge_map: dict[tuple[str, str], set[str]] = defaultdict(set)
    rows: list[dict[str, object]] = []
    ids = cohort["isic_id"].astype(str).tolist()
    index_by_id = {isic_id: index for index, isic_id in enumerate(ids)}

    for hash_column, reason in (("file_sha256", "exact_file_sha256"),):
        for _, hash_group in cohort.groupby(hash_column, sort=True):
            member_ids = hash_group["isic_id"].astype(str).tolist()
            if len(member_ids) < 2:
                continue
            for left, right in itertools.combinations(sorted(member_ids), 2):
                add_edge(edge_map, left, right, reason)

    tree = BKTree()
    pair_metrics: dict[tuple[str, str], tuple[int, int, float, float]] = {}
    for current_index, isic_id in enumerate(ids):
        current = hashes[isic_id]
        for prior_index in tree.query(current.phash, args.candidate_phash_distance):
            prior_id = ids[prior_index]
            prior = hashes[prior_id]
            phash_distance = hamming_distance(current.phash, prior.phash)
            dhash_distance = hamming_distance(current.dhash, prior.dhash)
            correlation, mae = thumbnail_similarity(current.thumbnail, prior.thumbnail)
            pair_metrics[tuple(sorted((prior_id, isic_id)))] = (
                phash_distance,
                dhash_distance,
                correlation,
                mae,
            )
        tree.add(current.phash, current_index)

    for pair, metrics in sorted(pair_metrics.items()):
        phash_distance, dhash_distance, correlation, mae = metrics
        merged_near = (
            phash_distance <= args.near_phash_distance
            and dhash_distance <= args.near_dhash_distance
            and correlation >= args.near_correlation
            and mae <= args.near_mae
        )
        if merged_near:
            add_edge(edge_map, pair[0], pair[1], "high_confidence_near_duplicate")
        rows.append(
            {
                "isic_id_a": pair[0],
                "isic_id_b": pair[1],
                "phash_hamming_distance": phash_distance,
                "dhash_hamming_distance": dhash_distance,
                "thumbnail_correlation": correlation,
                "thumbnail_mae": mae,
                "candidate_scope": "pHash_pre_screen",
                "near_duplicate_decision": "merged_high_confidence" if merged_near else "not_merged_candidate",
            }
        )

    for pair, reasons in sorted(edge_map.items()):
        if pair in pair_metrics:
            continue
        left, right = pair
        current = hashes[left]
        prior = hashes[right]
        correlation, mae = thumbnail_similarity(current.thumbnail, prior.thumbnail)
        rows.append(
            {
                "isic_id_a": left,
                "isic_id_b": right,
                "phash_hamming_distance": hamming_distance(current.phash, prior.phash),
                "dhash_hamming_distance": hamming_distance(current.dhash, prior.dhash),
                "thumbnail_correlation": correlation,
                "thumbnail_mae": mae,
                "candidate_scope": "+".join(sorted(reasons)),
                "near_duplicate_decision": "merged_exact_duplicate",
            }
        )
    duplicate_pairs = pd.DataFrame(
        rows,
        columns=[
            "isic_id_a",
            "isic_id_b",
            "phash_hamming_distance",
            "dhash_hamming_distance",
            "thumbnail_correlation",
            "thumbnail_mae",
            "candidate_scope",
            "near_duplicate_decision",
        ],
    )
    duplicate_pairs = duplicate_pairs.sort_values(["isic_id_a", "isic_id_b"], kind="stable").reset_index(drop=True)
    return duplicate_pairs, edge_map


def build_group_components(
    cohort: pd.DataFrame, duplicate_edges: dict[tuple[str, str], set[str]]
) -> tuple[pd.DataFrame, pd.DataFrame]:
    union_find = UnionFind()
    for _, row in cohort.iterrows():
        image_node = f"image:{row['isic_id']}"
        union_find.add(image_node)
        patient_id = str(row["patient_id"]).strip()
        lesion_id = str(row["lesion_id"]).strip()
        if patient_id:
            union_find.union(image_node, f"patient:{patient_id}")
        if lesion_id:
            union_find.union(image_node, f"lesion:{lesion_id}")
    for (left, right), _reasons in duplicate_edges.items():
        union_find.union(f"image:{left}", f"image:{right}")

    component_ids: dict[str, list[str]] = defaultdict(list)
    for isic_id in cohort["isic_id"].astype(str):
        component_ids[union_find.find(f"image:{isic_id}")].append(isic_id)

    component_to_group: dict[str, str] = {}
    for root, members in component_ids.items():
        stable_key = "|".join(sorted(members))
        component_to_group[root] = f"grp_{hashlib.sha256(stable_key.encode('utf-8')).hexdigest()[:16]}"

    cohort = cohort.copy()
    cohort["group_id"] = cohort["isic_id"].map(
        lambda isic_id: component_to_group[union_find.find(f"image:{isic_id}")]
    )
    group_rows: list[dict[str, object]] = []
    edge_members = {member for pair in duplicate_edges for member in pair}
    for group_id, group in cohort.groupby("group_id", sort=True):
        patient_ids = sorted({item for item in group["patient_id"].astype(str) if item})
        lesion_ids = sorted({item for item in group["lesion_id"].astype(str) if item})
        member_ids = sorted(group["isic_id"].astype(str).tolist())
        if patient_ids:
            group_level = "patient_component"
        elif lesion_ids:
            group_level = "lesion_component"
        elif any(item in edge_members for item in member_ids) and len(member_ids) > 1:
            group_level = "duplicate_image_component"
        else:
            group_level = "image_fallback"
        cohort.loc[group.index, "group_level"] = group_level
        cohort.loc[group.index, "group_member_count"] = len(member_ids)
        group_rows.append(
            {
                "group_id": group_id,
                "group_level": group_level,
                "n_images": len(member_ids),
                "n_patient_ids": len(patient_ids),
                "n_lesion_ids": len(lesion_ids),
                "patient_ids_joined": ";".join(patient_ids),
                "lesion_ids_joined": ";".join(lesion_ids),
                "image_ids_joined": ";".join(member_ids),
            }
        )
    cohort["group_member_count"] = cohort["group_member_count"].astype(int)
    group_manifest = pd.DataFrame(group_rows).sort_values("group_id").reset_index(drop=True)
    return cohort, group_manifest


def _joint_stratum(row: pd.Series) -> str:
    class_label = row["benign_malignant"] if bool(row["diagnostic_label_eligible"]) else "nonbinary"
    return f"{class_label}|{row['disagreement_stratum']}"


def allocation_objective(
    assigned_counts: dict[str, Counter[str]],
    assigned_sizes: dict[str, int],
    target_counts: dict[str, dict[str, float]],
    target_sizes: dict[str, float],
) -> float:
    score = 0.0
    all_cells = sorted({cell for by_split in target_counts.values() for cell in by_split})
    for split in SPLITS:
        for cell in all_cells:
            target = target_counts[split].get(cell, 0.0)
            observed = assigned_counts[split].get(cell, 0)
            score += 2.0 * ((observed - target) ** 2) / (target + 1.0)
        target_size = target_sizes[split]
        score += 0.5 * ((assigned_sizes[split] - target_size) ** 2) / (target_size + 1.0)
    return score


def assign_groups_to_splits(cohort: pd.DataFrame, seed: int, ratios: dict[str, float]) -> pd.DataFrame:
    cohort = cohort.copy()
    cohort["_split_stratification_cell"] = cohort.apply(_joint_stratum, axis=1)
    total_cell_counts = Counter(cohort["_split_stratification_cell"].tolist())
    group_records: list[dict[str, object]] = []
    for group_id, group in cohort.groupby("group_id", sort=True):
        counts = Counter(group["_split_stratification_cell"].tolist())
        group_records.append(
            {
                "group_id": str(group_id),
                "n_images": int(len(group)),
                "cell_counts": counts,
                "rarity": min(total_cell_counts[cell] for cell in counts),
            }
        )
    target_counts = {
        split: {cell: count * ratios[split] for cell, count in total_cell_counts.items()} for split in SPLITS
    }
    target_sizes = {split: len(cohort) * ratios[split] for split in SPLITS}
    rng = random.Random(seed)
    rng.shuffle(group_records)
    group_records.sort(key=lambda record: (-int(record["n_images"]), int(record["rarity"]), str(record["group_id"])))

    assigned_counts = {split: Counter() for split in SPLITS}
    assigned_sizes = {split: 0 for split in SPLITS}
    assignment: dict[str, str] = {}
    split_order = {split: index for index, split in enumerate(SPLITS)}

    for record in group_records:
        best_split = ""
        best_score = math.inf
        for split in SPLITS:
            trial_counts = {name: Counter(values) for name, values in assigned_counts.items()}
            trial_sizes = dict(assigned_sizes)
            trial_counts[split].update(record["cell_counts"])
            trial_sizes[split] += int(record["n_images"])
            trial_score = allocation_objective(trial_counts, trial_sizes, target_counts, target_sizes)
            if (trial_score, split_order[split]) < (best_score, split_order.get(best_split, math.inf)):
                best_score = trial_score
                best_split = split
        assignment[str(record["group_id"])] = best_split
        assigned_counts[best_split].update(record["cell_counts"])
        assigned_sizes[best_split] += int(record["n_images"])

    # Deterministic single-group moves improve balance without ever breaking a group.
    current_score = allocation_objective(assigned_counts, assigned_sizes, target_counts, target_sizes)
    # Greedy allocation does most of the work. A short deterministic move pass
    # tightens balance while keeping this full-image audit practical on CPU-only
    # machines; exhaustive local search is unnecessary with mostly singleton groups.
    max_iterations = min(25, len(group_records))
    for _ in range(max_iterations):
        improved = False
        for record in group_records:
            group_id = str(record["group_id"])
            source = assignment[group_id]
            if assigned_sizes[source] - int(record["n_images"]) <= 0:
                continue
            for destination in SPLITS:
                if destination == source:
                    continue
                trial_counts = {name: Counter(values) for name, values in assigned_counts.items()}
                trial_sizes = dict(assigned_sizes)
                trial_counts[source].subtract(record["cell_counts"])
                trial_counts[destination].update(record["cell_counts"])
                trial_sizes[source] -= int(record["n_images"])
                trial_sizes[destination] += int(record["n_images"])
                trial_score = allocation_objective(trial_counts, trial_sizes, target_counts, target_sizes)
                if trial_score + 1e-12 < current_score:
                    assignment[group_id] = destination
                    assigned_counts = trial_counts
                    assigned_sizes = trial_sizes
                    current_score = trial_score
                    improved = True
                    break
            if improved:
                break
        if not improved:
            break

    result = cohort.copy()
    result["split"] = result["group_id"].map(assignment)
    if result["split"].isna().any():
        raise AssertionError("At least one group was not assigned to a split.")
    return result.drop(columns=["_split_stratification_cell"])


def make_summary(cohort: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    ordered_classes = ("all", "benign", "malignant", "nonbinary")
    ordered_strata = ("all",) + DISAGREEMENT_STRATA
    for split in SPLITS:
        split_rows = cohort[cohort["split"] == split]
        for class_label in ordered_classes:
            if class_label == "all":
                class_rows = split_rows
            elif class_label == "nonbinary":
                class_rows = split_rows[~split_rows["diagnostic_label_eligible"]]
            else:
                class_rows = split_rows[split_rows["benign_malignant"] == class_label]
            for stratum in ordered_strata:
                subset = class_rows if stratum == "all" else class_rows[class_rows["disagreement_stratum"] == stratum]
                patient_ids = {item for item in subset["patient_id"].astype(str) if item}
                lesion_ids = {item for item in subset["lesion_id"].astype(str) if item}
                rows.append(
                    {
                        "split": split,
                        "class_label": class_label,
                        "disagreement_stratum": stratum,
                        "n_images": int(len(subset)),
                        "n_groups": int(subset["group_id"].nunique()),
                        "n_unique_patient_ids": len(patient_ids),
                        "n_unique_lesion_ids": len(lesion_ids),
                        "n_image_fallback_rows": int(subset["group_level"].eq("image_fallback").sum()),
                        "n_diagnostic_label_eligible": int(subset["diagnostic_label_eligible"].sum()),
                        "n_malignant": int((subset["target"] == 1).sum()),
                        "n_benign": int((subset["target"] == 0).sum()),
                    }
                )
    return pd.DataFrame(rows)


def cross_split_group_count(cohort: pd.DataFrame, column: str) -> tuple[int, int]:
    valid = cohort[cohort[column].astype(str).ne("")]
    collisions = valid.groupby(column)["split"].nunique()
    collision_ids = collisions[collisions > 1]
    return int(len(collision_ids)), int(valid[valid[column].isin(collision_ids.index)].shape[0])


def run_leakage_audit(
    cohort: pd.DataFrame,
    duplicate_pairs: pd.DataFrame,
    group_manifest: pd.DataFrame,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []

    def add(check: str, count: int, detail: str, pass_when_zero: bool = True) -> None:
        status = "PASS" if (count == 0 if pass_when_zero else count > 0) else "FAIL"
        rows.append({"audit_check": check, "status": status, "count": int(count), "detail": detail})

    add(
        "duplicate_image_id_rows",
        int(cohort["isic_id"].duplicated().sum()),
        "Ready IMA++ cohort must contain one row per ISIC image identifier.",
    )
    group_collisions = int((cohort.groupby("group_id")["split"].nunique() > 1).sum())
    add(
        "group_component_cross_split",
        group_collisions,
        "Each patient/lesion/duplicate connected component must occur in exactly one split.",
    )
    patient_count, patient_images = cross_split_group_count(cohort, "patient_id")
    add(
        "patient_id_cross_split",
        patient_count,
        f"Patient IDs observed in >1 split; affected image rows={patient_images}.",
    )
    lesion_count, lesion_images = cross_split_group_count(cohort, "lesion_id")
    add(
        "lesion_id_cross_split",
        lesion_count,
        f"Lesion IDs observed in >1 split; affected image rows={lesion_images}.",
    )
    for column, label in (("file_sha256", "exact_file_sha256_cross_split"),):
        duplicate_hashes = cohort.groupby(column)["split"].nunique()
        add(
            label,
            int((duplicate_hashes > 1).sum()),
            f"Exact {column} duplicate clusters must not span splits.",
        )
    accepted = duplicate_pairs[
        duplicate_pairs["near_duplicate_decision"].isin(
            ["merged_exact_duplicate", "merged_high_confidence"]
        )
    ].copy()
    split_by_id = cohort.set_index("isic_id")["split"].to_dict()
    accepted["cross_split"] = accepted.apply(
        lambda row: split_by_id[str(row["isic_id_a"])] != split_by_id[str(row["isic_id_b"])], axis=1
    ) if not accepted.empty else pd.Series(dtype=bool)
    add(
        "accepted_near_duplicate_cross_split",
        int(accepted["cross_split"].sum()) if not accepted.empty else 0,
        "All exact or high-confidence near-duplicate pairs were merged before split allocation.",
    )
    split_counts = cohort["split"].value_counts().reindex(SPLITS, fill_value=0)
    add(
        "empty_split",
        int((split_counts == 0).sum()),
        "Each named role must contain at least one image.",
    )
    diagnostic_counts = cohort[cohort["diagnostic_label_eligible"]].groupby("split")["target"].nunique()
    missing_binary_classes = int(sum(diagnostic_counts.get(split, 0) < 2 for split in SPLITS))
    add(
        "split_missing_binary_diagnostic_class",
        missing_binary_classes,
        "Each split must include benign and malignant label-eligible cases for downstream analysis.",
    )
    fallback_count = int(cohort["group_level"].eq("image_fallback").sum())
    rows.append(
        {
            "audit_check": "image_fallback_group_rows",
            "status": "LIMITATION",
            "count": fallback_count,
            "detail": "Rows without usable patient or lesion metadata; isolated by image ID and protected by image duplicate audit.",
        }
    )
    rows.append(
        {
            "audit_check": "group_components_total",
            "status": "INFO",
            "count": int(len(group_manifest)),
            "detail": "Number of connected grouping components allocated as indivisible units.",
        }
    )
    return pd.DataFrame(rows)


def write_csv(frame: pd.DataFrame, path: Path) -> None:
    frame.to_csv(path, index=False, lineterminator="\n")


def write_readme(
    out_dir: Path,
    cohort: pd.DataFrame,
    summary: pd.DataFrame,
    audit: pd.DataFrame,
    thresholds: dict[str, float],
    args: argparse.Namespace,
) -> None:
    all_rows = summary[(summary["class_label"] == "all") & (summary["disagreement_stratum"] == "all")]
    split_lines = [f"- `{row.split}`: {row.n_images} images, {row.n_groups} grouping components" for row in all_rows.itertuples()]
    failed = audit[audit["status"] == "FAIL"]
    lines = [
        "# Stage A — grouped four-way split and leakage audit",
        "",
        "This directory is the frozen, major-revision split artifact for the IMA++ cohort. It supersedes the legacy IMA++ source train/val/test labels for all future final-model experiments. It does not alter historical pilot outputs.",
        "",
        "## Split roles",
        "",
        "- `training`: model fitting only.",
        "- `model_selection_validation`: early stopping and architecture/hyperparameter selection only.",
        "- `independent_calibration`: Platt scaling and conformal quantile estimation only.",
        "- `held_out_test`: one-time final evaluation only.",
        "",
        "## Grouping and leakage control",
        "",
        "Images were allocated as patient/lesion connected components. A component joins any image sharing an available patient ID or lesion ID. Exact file-byte duplicates and high-confidence perceptual near duplicates were also joined before allocation. Rows lacking both patient and lesion metadata use an explicit image-level fallback and are counted in the audit; this limitation must be reported in the manuscript.",
        "",
        "The legacy `split_source` field is retained for provenance only and must not be used as a new-model split assignment.",
        "",
        "## Oracle disagreement strata",
        "",
        "The low/middle/high strata in this stage are derived from the multi-annotator Dice-based inter-annotator segmentation-disagreement target. They are split-construction and retrospective evaluation labels, not test-time model inputs. The legacy normalized boundary-disagreement field is retained only for provenance until the later multi-metric target rebuild is complete.",
        "",
        f"- Low/middle cut: {thresholds['low_to_middle_cut']:.8f}",
        f"- Middle/high cut: {thresholds['middle_to_high_cut']:.8f}",
        "",
        "## Split totals",
        "",
        *split_lines,
        "",
        "## Files",
        "",
        "- `ima_four_way_split_manifest.csv`: one row per ready IMA++ image with frozen split, patient/lesion IDs, component ID, oracle targets, and image fingerprints.",
        "- `ima_group_manifest.csv`: grouping-component provenance.",
        "- `ima_image_hashes.csv`: exact-file, canonical-thumbnail, and perceptual image hashes used by the audit.",
        "- `ima_duplicate_pairs.csv`: exact-duplicate and pHash-screen candidate pairs plus merge decision.",
        "- `ima_four_way_split_summary.csv`: counts by split, diagnostic class, and disagreement stratum.",
        "- `ima_cross_split_leakage_audit.csv`: pass/fail audit checks and metadata-coverage limitation.",
        "- `split_design.json`: input hashes, thresholds, seed, split ratios, code hash, and output hash.",
        "",
        "## Audit result",
        "",
        "All hard leakage checks passed." if failed.empty else f"Hard leakage checks failed: {', '.join(failed['audit_check'].tolist())}.",
        "",
        "## Reproduction",
        "",
        "```powershell",
        "C:\\Software\\Miniconda\\python.exe code\\scripts\\51_build_grouped_four_way_splits.py",
        "```",
        "",
        f"Frozen with seed `{args.seed}` and ratios `{args.ratios}`.",
    ]
    (out_dir / "README.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def ensure_output_dir(out_dir: Path, overwrite: bool) -> None:
    if out_dir.exists() and any(out_dir.iterdir()) and not overwrite:
        raise FileExistsError(
            f"Refusing to overwrite non-empty output directory: {out_dir}. "
            "Choose a new directory or pass --overwrite for a deliberate rerun."
        )
    out_dir.mkdir(parents=True, exist_ok=True)


def main() -> int:
    args = parse_args()
    if len(args.ratios) != 4 or any(ratio <= 0 for ratio in args.ratios) or not math.isclose(sum(args.ratios), 1.0):
        raise ValueError("--ratios must contain four positive values that sum to 1.0")
    if args.candidate_phash_distance < args.near_phash_distance:
        raise ValueError("candidate pHash distance must be at least the near-duplicate pHash distance")
    ratios = dict(zip(SPLITS, args.ratios, strict=True))
    ensure_output_dir(args.output_dir, args.overwrite)

    print("Loading and validating source manifests", flush=True)
    cohort = read_and_validate_inputs(args.pair_manifest, args.image_metadata)
    cohort, stratum_thresholds = assign_disagreement_strata(cohort)
    print("Fingerprinting source images", flush=True)
    cohort, hashes = add_image_hashes(cohort)
    print("Searching exact and perceptual near duplicates", flush=True)
    duplicate_pairs, duplicate_edges = find_duplicate_edges(cohort, hashes, args)
    print("Building patient/lesion/duplicate grouping components", flush=True)
    cohort, group_manifest = build_group_components(cohort, duplicate_edges)
    print("Allocating grouping components to four fixed splits", flush=True)
    cohort = assign_groups_to_splits(cohort, args.seed, ratios)
    print("Running cross-split leakage audit", flush=True)
    summary = make_summary(cohort)
    audit = run_leakage_audit(cohort, duplicate_pairs, group_manifest)

    hard_failures = audit[audit["status"] == "FAIL"]
    if not hard_failures.empty:
        raise RuntimeError(f"Leakage audit failed: {hard_failures['audit_check'].tolist()}")

    output_columns = [
        "dataset_id",
        "isic_id",
        "split",
        "group_id",
        "group_level",
        "group_member_count",
        "patient_id",
        "lesion_id",
        "diagnostic_label_eligible",
        "target",
        "benign_malignant",
        "diagnosis_3",
        "disagreement_stratum",
        "inter_annotator_segmentation_disagreement",
        "legacy_boundary_disagreement_index",
        "n_human_masks",
        "image_path",
        "soft_mask_path",
        "image_width",
        "image_height",
        "legacy_split_source",
        "file_sha256",
        "thumbnail_sha256",
        "phash_hex",
        "dhash_hex",
    ]
    cohort = cohort.rename(columns={"split_source": "legacy_split_source"})
    write_csv(cohort[output_columns].sort_values("isic_id"), args.output_dir / "ima_four_way_split_manifest.csv")
    write_csv(group_manifest, args.output_dir / "ima_group_manifest.csv")
    write_csv(
        cohort[["isic_id", "image_path", "file_sha256", "thumbnail_sha256", "phash_hex", "dhash_hex"]].sort_values("isic_id"),
        args.output_dir / "ima_image_hashes.csv",
    )
    write_csv(duplicate_pairs, args.output_dir / "ima_duplicate_pairs.csv")
    write_csv(summary, args.output_dir / "ima_four_way_split_summary.csv")
    write_csv(audit, args.output_dir / "ima_cross_split_leakage_audit.csv")

    manifest_path = args.output_dir / "ima_four_way_split_manifest.csv"
    design = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "seed": args.seed,
        "split_ratios": ratios,
        "input_pair_manifest": str(args.pair_manifest.resolve().relative_to(ROOT)),
        "input_pair_manifest_sha256": sha256_file(args.pair_manifest),
        "input_image_metadata": str(args.image_metadata.resolve().relative_to(ROOT)),
        "input_image_metadata_sha256": sha256_file(args.image_metadata),
        "output_split_manifest_sha256": sha256_file(manifest_path),
        "n_ready_images": int(len(cohort)),
        "n_binary_diagnostic_images": int(cohort["diagnostic_label_eligible"].sum()),
        "n_group_components": int(len(group_manifest)),
        "disagreement_stratum_thresholds": stratum_thresholds,
        "near_duplicate_policy": {
            "candidate_phash_distance": args.candidate_phash_distance,
            "near_phash_distance": args.near_phash_distance,
            "near_dhash_distance": args.near_dhash_distance,
            "near_correlation": args.near_correlation,
            "near_mae": args.near_mae,
            "merged_edges": int(len(duplicate_edges)),
        },
        "hard_audit_status": "PASS",
    }
    (args.output_dir / "split_design.json").write_text(json.dumps(design, indent=2) + "\n", encoding="utf-8")
    write_readme(args.output_dir, cohort, summary, audit, stratum_thresholds, args)

    totals = summary[(summary["class_label"] == "all") & (summary["disagreement_stratum"] == "all")]
    print("Frozen four-way split created:")
    for row in totals.itertuples():
        print(f"  {row.split}: {row.n_images} images, {row.n_groups} groups")
    print(f"Leakage audit: PASS ({len(audit[audit['status'] == 'PASS'])} hard checks)")
    print(f"Output: {args.output_dir}")
    return 0


if __name__ == "__main__":  # pragma: no cover - command-line entry point
    raise SystemExit(main())
