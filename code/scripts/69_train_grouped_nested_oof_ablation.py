"""Train one frozen grouped-nested-OOF ablation model and infer its outer fold.

Methods:
  * rater_conditioned_full
  * rater_conditioned_annotator_only
  * unconditioned_mc_dropout_segmentation
  * direct_image_regression

Rater-effect coefficients are re-estimated from outer-training pairs only for
each fold. The outer-test target therefore does not leak into target adjustment,
model fitting, early stopping, or virtual-rater panel construction.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import random
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image, ImageEnhance
from scipy import ndimage
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
EXPERIMENT_ROOT = ROOT / "data" / "experiments" / "major_revision"
PROTOCOL_DIR = (
    EXPERIMENT_ROOT
    / "stage_o_frozen_spatial_ablation_grouped_nested_oof_protocol"
)
DEFAULT_MANIFEST = PROTOCOL_DIR / "non_test_grouped_nested_oof_manifest.csv"
DEFAULT_PAIR_TARGETS = (
    EXPERIMENT_ROOT
    / "stage_j_resolution_invariant_rater_targets"
    / "pairwise_resolution_invariant_metrics.csv"
)
DEFAULT_METADATA = (
    ROOT / "data" / "raw" / "ima_plus_plus" / "seg_metadata_multiannotator_subset.csv"
)
DEFAULT_MASK_DIR = ROOT / "data" / "raw" / "ima_plus_plus" / "segs"
DEFAULT_PRETRAINED = ROOT / "data" / "pretrained" / "resnet18-f37072fd.pth"
DEFAULT_OUTPUT_BASE = (
    EXPERIMENT_ROOT / "stage_q_grouped_nested_oof_ablation_models"
)
METHODS = (
    "rater_conditioned_full",
    "rater_conditioned_annotator_only",
    "unconditioned_mc_dropout_segmentation",
    "direct_image_regression",
)
FOLD_SEEDS = (2026072411, 2026072412, 2026072413)
TARGET_COLUMN = "rater_adjusted_boundary_disagreement"
RAW_PAIR_TARGET = "resolution_invariant_boundary_disagreement_raw"
IMAGE_SIZE = 256
MAX_EPOCHS = 24
PATIENCE = 6
BATCH_SIZE = 16
LEARNING_RATE = 3e-4
WEIGHT_DECAY = 1e-4
DROPOUT = 0.20
SCALAR_WEIGHT = 0.25
MC_PASSES = 27
MINIMUM_PROFILE_MASKS = 20
RIDGE_PENALTY = 10.0
BOUNDARY_BAND_FRACTION = 0.02


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer-fold", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument("--method", choices=METHODS, required=True)
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--pair-targets", type=Path, default=DEFAULT_PAIR_TARGETS)
    parser.add_argument("--seg-metadata", type=Path, default=DEFAULT_METADATA)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--pretrained", type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--num-workers", type=int, default=0)
    return parser.parse_args()


def import_script(name: str, filename: str):
    path = ROOT / "code" / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def require_empty_output(path: Path) -> None:
    if path.exists() and any(path.iterdir()):
        raise FileExistsError(f"Refusing to overwrite model run: {path}")
    path.mkdir(parents=True, exist_ok=True)


def build_fold_specific_targets(
    cohort: pd.DataFrame,
    pair_path: Path,
    role_column: str,
    stage60,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, object]]:
    pairs = pd.read_csv(pair_path)
    pairs = pairs[pairs["isic_id"].isin(set(cohort["isic_id"]))].copy()
    role_map = dict(zip(cohort["isic_id"], cohort[role_column]))
    pairs["nested_role"] = pairs["isic_id"].map(role_map)
    training_pairs = pairs["nested_role"].eq("outer_training")
    if not training_pairs.any():
        raise ValueError("No outer-training mask pairs.")
    training_frame = pairs[training_pairs]
    annotators = sorted(
        set(training_frame["annotator_a"]) | set(training_frame["annotator_b"])
    )
    tool_pairs = sorted(training_frame["tool_pair"].unique())
    skill_pairs = sorted(training_frame["skill_pair"].unique())
    design, names = stage60.categorical_design(
        pairs, annotators, tool_pairs, skill_pairs
    )
    x_train = design[training_pairs.to_numpy()]
    y_train = training_frame[RAW_PAIR_TARGET].to_numpy(dtype=float)
    penalty = np.eye(design.shape[1], dtype=float) * RIDGE_PENALTY
    penalty[0, 0] = 0.0
    coefficients = np.linalg.solve(
        x_train.T @ x_train + penalty, x_train.T @ y_train
    )
    fitted = design @ coefficients
    reference = float(fitted[training_pairs.to_numpy()].mean())
    adjusted = np.clip(
        pairs[RAW_PAIR_TARGET].to_numpy(dtype=float) - (fitted - reference),
        0.0,
        1.0,
    )
    pairs[TARGET_COLUMN] = adjusted
    targets = (
        pairs.groupby("isic_id", as_index=False)
        .agg(
            rater_adjusted_boundary_disagreement=(TARGET_COLUMN, "mean"),
            n_human_mask_pairs=(TARGET_COLUMN, "size"),
            raw_boundary_disagreement=(RAW_PAIR_TARGET, "mean"),
        )
        .merge(
            cohort[["isic_id", "group_id", role_column]],
            on="isic_id",
            validate="one_to_one",
        )
    )
    coefficient_frame = pd.DataFrame(
        {"feature": names, "coefficient": coefficients}
    )
    fitted_train = fitted[training_pairs.to_numpy()]
    residual_sum = float(np.square(y_train - fitted_train).sum())
    total_sum = float(np.square(y_train - y_train.mean()).sum())
    metadata = {
        "training_pairs": int(training_pairs.sum()),
        "training_images": int(
            cohort[cohort[role_column].eq("outer_training")]["isic_id"].nunique()
        ),
        "ridge_penalty": RIDGE_PENALTY,
        "training_rater_effect_r2": (
            1.0 - residual_sum / total_sum if total_sum > 0 else float("nan")
        ),
        "reference_mean_fitted_effect": reference,
        "annotator_features": len(annotators),
        "tool_pair_features": len(tool_pairs),
        "skill_pair_features": len(skill_pairs),
        "outer_test_pair_outcomes_used_for_fit": False,
        "inner_validation_pair_outcomes_used_for_fit": False,
    }
    return targets, coefficient_frame, metadata


def build_frames(
    manifest_path: Path,
    metadata_path: Path,
    mask_dir: Path,
    fold: int,
    fold_targets: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    cohort = pd.read_csv(manifest_path, dtype=str).fillna("")
    role_column = f"outer_{fold}_role"
    image_frame = cohort[
        ["isic_id", "group_id", "image_path", "split", role_column]
    ].merge(
        fold_targets[
            ["isic_id", "rater_adjusted_boundary_disagreement"]
        ],
        on="isic_id",
        how="inner",
        validate="one_to_one",
    )
    image_frame = image_frame.rename(
        columns={role_column: "nested_role", "split": "original_split"}
    )
    image_frame["split"] = image_frame["nested_role"]
    metadata = pd.read_csv(metadata_path, dtype=str).fillna("")
    metadata = metadata[
        metadata["annotator"].str.match(r"^A\d+$")
        & metadata["ISIC_id"].isin(set(image_frame["isic_id"]))
    ].drop_duplicates(["ISIC_id", "seg_filename"], keep="last")
    metadata = metadata.rename(columns={"ISIC_id": "isic_id"})
    mask_frame = image_frame.merge(
        metadata[
            ["isic_id", "seg_filename", "annotator", "tool", "skill_level"]
        ],
        on="isic_id",
        how="inner",
        validate="one_to_many",
    )
    missing = [
        name for name in mask_frame["seg_filename"] if not (mask_dir / name).exists()
    ]
    if missing:
        raise FileNotFoundError(f"Missing masks: {missing[:5]}")
    return image_frame, mask_frame


def conditioning_maps(
    training_masks: pd.DataFrame,
    method: str,
) -> tuple[dict[str, int], dict[str, int], dict[str, int]]:
    if method == "rater_conditioned_full":
        annotators = sorted(training_masks["annotator"].unique())
        tools = sorted(training_masks["tool"].unique())
        skills = sorted(training_masks["skill_level"].unique())
    elif method == "rater_conditioned_annotator_only":
        annotators = sorted(training_masks["annotator"].unique())
        tools, skills = [], []
    elif method == "unconditioned_mc_dropout_segmentation":
        annotators, tools, skills = [], [], []
    else:
        raise ValueError(method)
    return (
        {"<UNK>": 0, **{value: index + 1 for index, value in enumerate(annotators)}},
        {"<UNK>": 0, **{value: index + 1 for index, value in enumerate(tools)}},
        {"<UNK>": 0, **{value: index + 1 for index, value in enumerate(skills)}},
    )


def make_profiles(
    training_masks: pd.DataFrame,
    method: str,
    annotator_map: dict[str, int],
    tool_map: dict[str, int],
    skill_map: dict[str, int],
    training,
) -> list[dict[str, object]]:
    if method == "rater_conditioned_full":
        return training.virtual_rater_profiles(
            training_masks,
            annotator_map,
            tool_map,
            skill_map,
            MINIMUM_PROFILE_MASKS,
        )
    if method == "rater_conditioned_annotator_only":
        counts = training_masks.groupby("annotator").size().sort_values(ascending=False)
        profiles = []
        for annotator, count in counts.items():
            if int(count) >= MINIMUM_PROFILE_MASKS:
                profiles.append(
                    {
                        "annotator": str(annotator),
                        "annotator_index": annotator_map[str(annotator)],
                        "tool": "<UNK>",
                        "tool_index": 0,
                        "skill_level": "<UNK>",
                        "skill_index": 0,
                        "training_masks_for_annotator": int(count),
                    }
                )
        if len(profiles) < 3:
            raise ValueError("Too few annotator-only virtual profiles.")
        return profiles
    if method == "unconditioned_mc_dropout_segmentation":
        return [
            {
                "annotator": "<UNK>",
                "annotator_index": 0,
                "tool": "<UNK>",
                "tool_index": 0,
                "skill_level": "<UNK>",
                "skill_index": 0,
            }
        ]
    raise ValueError(method)


class DirectImageDataset(Dataset):
    def __init__(self, frame: pd.DataFrame, training_mode: bool, training_module):
        self.frame = frame.reset_index(drop=True)
        self.training_mode = training_mode
        self.training_module = training_module
        self.cache: dict[str, Image.Image] = {}
        for image_path in sorted(self.frame["image_path"].astype(str).unique()):
            with Image.open(ROOT / image_path) as source:
                image = source.convert("RGB")
            image, _ = training_module.letterbox_image_and_mask(
                image, None, IMAGE_SIZE
            )
            self.cache[image_path] = image

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.frame.iloc[index]
        image = self.cache[str(row["image_path"])].copy()
        if self.training_mode:
            rng = random.Random(random.randrange(2**31) + index)
            if rng.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
            if rng.random() < 0.5:
                image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
            turns = rng.randrange(4)
            if turns:
                image = image.rotate(90 * turns)
            image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.90, 1.10))
            image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.90, 1.10))
            image = ImageEnhance.Color(image).enhance(rng.uniform(0.90, 1.10))
        return {
            "image": self.training_module.image_tensor(image),
            "target": torch.tensor(
                float(row[TARGET_COLUMN]), dtype=torch.float32
            ),
            "isic_id": str(row["isic_id"]),
            "group_id": str(row["group_id"]),
        }


class DirectRegressor(nn.Module):
    def __init__(self, training_module) -> None:
        super().__init__()
        self.encoder = training_module.ResNet18Encoder()
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(DROPOUT),
            nn.Linear(512, 1),
        )

    def forward(self, images: torch.Tensor) -> torch.Tensor:
        *_, layer4 = self.encoder(images)
        return torch.sigmoid(self.head(layer4).squeeze(1))


def load_encoder_weights(encoder: nn.Module, path: Path) -> dict[str, object]:
    with path.open("rb") as handle:
        state = torch.load(handle, map_location="cpu")
    selected = {
        key: value
        for key, value in state.items()
        if key.startswith(("conv1", "bn1", "layer1", "layer2", "layer3", "layer4"))
    }
    result = encoder.load_state_dict(selected, strict=True)
    return {
        "loaded_tensors": len(selected),
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
    }


def run_direct_epoch(
    model: DirectRegressor,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: GradScaler,
) -> dict[str, float]:
    training_mode = optimizer is not None
    model.train(training_mode)
    total_loss = 0.0
    total_mae = 0.0
    count = 0
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        targets = batch["target"].to(device, non_blocking=True)
        if training_mode:
            optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=device.type == "cuda"):
            predictions = model(images)
            loss = F.smooth_l1_loss(predictions, targets, beta=0.10)
        if training_mode:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        batch_size = len(images)
        total_loss += float(loss.item()) * batch_size
        total_mae += float(torch.abs(predictions - targets).sum().item())
        count += batch_size
    return {"loss": total_loss / count, "mae": total_mae / count, "n": count}


def train_direct(
    image_frame: pd.DataFrame,
    training,
    device: torch.device,
    seed: int,
    output_dir: Path,
    pretrained: Path,
) -> tuple[DirectRegressor, list[dict[str, object]], dict[str, object]]:
    train_frame = image_frame[image_frame["nested_role"].eq("outer_training")]
    validation_frame = image_frame[
        image_frame["nested_role"].eq("inner_validation")
    ]
    train_loader = DataLoader(
        DirectImageDataset(train_frame, True, training),
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        DirectImageDataset(validation_frame, False, training),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model = DirectRegressor(training).to(device)
    preload = load_encoder_weights(model.encoder, pretrained)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=LEARNING_RATE,
        weight_decay=WEIGHT_DECAY,
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )
    scaler = GradScaler(enabled=device.type == "cuda")
    history: list[dict[str, object]] = []
    best_loss = float("inf")
    best_epoch = 0
    no_improvement = 0
    checkpoint_path = output_dir / "model_best.pt"
    for epoch in range(1, MAX_EPOCHS + 1):
        train_metrics = run_direct_epoch(
            model, train_loader, device, optimizer, scaler
        )
        validation_metrics = run_direct_epoch(
            model, validation_loader, device, None, scaler
        )
        scheduler.step(validation_metrics["loss"])
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **{f"training_{key}": value for key, value in train_metrics.items()},
            **{
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            },
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if validation_metrics["loss"] + 1e-8 < best_loss:
            best_loss = float(validation_metrics["loss"])
            best_epoch = epoch
            no_improvement = 0
            with checkpoint_path.open("wb") as handle:
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "epoch": epoch,
                        "validation_loss": best_loss,
                    },
                    handle,
                )
        else:
            no_improvement += 1
            if no_improvement >= PATIENCE:
                break
    with checkpoint_path.open("rb") as handle:
        checkpoint = torch.load(handle, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    return model, history, {
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "pretrained_encoder": preload,
    }


def train_segmentation(
    mask_frame: pd.DataFrame,
    method: str,
    training,
    device: torch.device,
    seed: int,
    output_dir: Path,
    mask_dir: Path,
    pretrained: Path,
    num_workers: int,
):
    training_masks = mask_frame[mask_frame["nested_role"].eq("outer_training")].copy()
    validation_masks = mask_frame[
        mask_frame["nested_role"].eq("inner_validation")
    ].copy()
    annotator_map, tool_map, skill_map = conditioning_maps(
        training_masks, method
    )
    profiles = make_profiles(
        training_masks,
        method,
        annotator_map,
        tool_map,
        skill_map,
        training,
    )
    train_dataset = training.MultiRaterMaskDataset(
        training_masks,
        IMAGE_SIZE,
        True,
        annotator_map,
        tool_map,
        skill_map,
        seed,
        mask_dir,
        True,
    )
    validation_dataset = training.MultiRaterMaskDataset(
        validation_masks,
        IMAGE_SIZE,
        False,
        annotator_map,
        tool_map,
        skill_map,
        seed,
        mask_dir,
        True,
    )
    train_loader = DataLoader(
        train_dataset,
        batch_size=BATCH_SIZE,
        shuffle=True,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    validation_loader = DataLoader(
        validation_dataset,
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )
    model = training.RaterConditionedUNet(
        len(annotator_map),
        len(tool_map),
        len(skill_map),
        DROPOUT,
    ).to(device)
    preload = training.load_pretrained_encoder(model, pretrained)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=LEARNING_RATE, weight_decay=WEIGHT_DECAY
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2, min_lr=1e-6
    )
    scaler = GradScaler(enabled=device.type == "cuda")
    scalar_weight = (
        SCALAR_WEIGHT
        if method
        in {"rater_conditioned_full", "rater_conditioned_annotator_only"}
        else 0.0
    )
    history: list[dict[str, object]] = []
    best_loss = float("inf")
    best_epoch = 0
    no_improvement = 0
    checkpoint_path = output_dir / "model_best.pt"
    for epoch in range(1, MAX_EPOCHS + 1):
        train_metrics = training.run_epoch(
            model, train_loader, device, optimizer, scaler, scalar_weight
        )
        validation_metrics = training.run_epoch(
            model, validation_loader, device, None, scaler, scalar_weight
        )
        scheduler.step(validation_metrics["loss"])
        record = {
            "epoch": epoch,
            "learning_rate": optimizer.param_groups[0]["lr"],
            **{f"training_{key}": value for key, value in train_metrics.items()},
            **{
                f"validation_{key}": value
                for key, value in validation_metrics.items()
            },
        }
        history.append(record)
        print(json.dumps(record), flush=True)
        if validation_metrics["loss"] + 1e-8 < best_loss:
            best_loss = float(validation_metrics["loss"])
            best_epoch = epoch
            no_improvement = 0
            with checkpoint_path.open("wb") as handle:
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "epoch": epoch,
                        "validation_loss": best_loss,
                        "annotator_map": annotator_map,
                        "tool_map": tool_map,
                        "skill_map": skill_map,
                        "virtual_rater_profiles": profiles,
                        "method": method,
                    },
                    handle,
                )
        else:
            no_improvement += 1
            if no_improvement >= PATIENCE:
                break
    with checkpoint_path.open("rb") as handle:
        checkpoint = torch.load(handle, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    pd.DataFrame(profiles).to_csv(output_dir / "virtual_rater_panel.csv", index=False)
    return model, profiles, {
        "best_epoch": best_epoch,
        "best_validation_loss": best_loss,
        "pretrained_encoder": preload,
        "n_virtual_profiles": len(profiles),
        "scalar_loss_weight": scalar_weight,
    }


def enable_mc_dropout(model: nn.Module) -> None:
    model.eval()
    for module in model.modules():
        if isinstance(module, (nn.Dropout, nn.Dropout2d, nn.Dropout3d)):
            module.train()


def disk(radius: int) -> np.ndarray:
    coordinates = np.arange(-radius, radius + 1)
    yy, xx = np.meshgrid(coordinates, coordinates, indexing="ij")
    return (xx * xx + yy * yy) <= radius * radius


def infer_direct(
    model: DirectRegressor,
    outer_test: pd.DataFrame,
    training,
    device: torch.device,
) -> pd.DataFrame:
    loader = DataLoader(
        DirectImageDataset(outer_test, False, training),
        batch_size=BATCH_SIZE,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    model.eval()
    rows: list[dict[str, object]] = []
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            with autocast(enabled=device.type == "cuda"):
                predictions = model(images)
            for image_id, group_id, prediction in zip(
                batch["isic_id"], batch["group_id"], predictions.cpu().tolist()
            ):
                rows.append(
                    {
                        "isic_id": image_id,
                        "group_id": group_id,
                        "method": "direct_image_regression",
                        "predicted_disagreement": float(prediction),
                    }
                )
    return pd.DataFrame(rows)


def infer_segmentation(
    model: nn.Module,
    profiles: list[dict[str, object]],
    method: str,
    outer_test: pd.DataFrame,
    metadata_path: Path,
    mask_dir: Path,
    training,
    spatial,
    device: torch.device,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    loader = DataLoader(
        training.ImageOnlyDataset(
            outer_test.assign(split="outer_test"),
            IMAGE_SIZE,
            True,
        ),
        batch_size=4,
        shuffle=False,
        num_workers=0,
        pin_memory=device.type == "cuda",
    )
    metadata = pd.read_csv(metadata_path, dtype=str).fillna("")
    metadata = metadata[
        metadata["annotator"].str.match(r"^A\d+$")
        & metadata["ISIC_id"].isin(set(outer_test["isic_id"]))
    ].drop_duplicates(["ISIC_id", "seg_filename"], keep="last")
    mask_files = {
        image_id: frame.sort_values("seg_filename")["seg_filename"].tolist()
        for image_id, frame in metadata.groupby("ISIC_id", sort=True)
    }
    image_lookup = outer_test.set_index("isic_id")
    radius = int(round(BOUNDARY_BAND_FRACTION * math.hypot(IMAGE_SIZE, IMAGE_SIZE)))
    structure = disk(radius)
    if method == "unconditioned_mc_dropout_segmentation":
        enable_mc_dropout(model)
        panel = [
            {
                "annotator_index": 0,
                "tool_index": 0,
                "skill_index": 0,
            }
            for _ in range(MC_PASSES)
        ]
    else:
        model.eval()
        panel = profiles
    panel_size = len(panel)
    profile_annotators = torch.tensor(
        [int(profile["annotator_index"]) for profile in panel],
        device=device,
        dtype=torch.long,
    )
    profile_tools = torch.tensor(
        [int(profile["tool_index"]) for profile in panel],
        device=device,
        dtype=torch.long,
    )
    profile_skills = torch.tensor(
        [int(profile["skill_index"]) for profile in panel],
        device=device,
        dtype=torch.long,
    )
    prediction_rows: list[dict[str, object]] = []
    spatial_rows: list[dict[str, object]] = []
    completed = 0
    with torch.no_grad():
        for batch in loader:
            images = batch["image"].to(device)
            batch_size = len(images)
            expanded = (
                images[:, None]
                .expand(batch_size, panel_size, *images.shape[1:])
                .reshape(batch_size * panel_size, *images.shape[1:])
            )
            with autocast(enabled=device.type == "cuda"):
                logits, scalar = model(
                    expanded,
                    profile_annotators.repeat(batch_size),
                    profile_tools.repeat(batch_size),
                    profile_skills.repeat(batch_size),
                )
            probabilities = torch.sigmoid(logits[:, 0]).reshape(
                batch_size, panel_size, IMAGE_SIZE, IMAGE_SIZE
            )
            scalar = scalar.reshape(batch_size, panel_size).mean(dim=1)
            for batch_index, image_id in enumerate(batch["isic_id"]):
                maps = probabilities[batch_index]
                _, boundary_score = training.profile_distribution_disagreement(
                    (maps > 0.5).cpu()
                )
                group_id = str(image_lookup.loc[image_id, "group_id"])
                prediction_rows.append(
                    {
                        "isic_id": image_id,
                        "group_id": group_id,
                        "method": method,
                        "predicted_disagreement": boundary_score,
                        "auxiliary_scalar_prediction": float(
                            scalar[batch_index].item()
                        ),
                        "distribution_maps": panel_size,
                    }
                )
                variance_map = maps.var(dim=0, unbiased=False).float().cpu().numpy()
                mean_map = maps.mean(dim=0).float().cpu().numpy()
                clipped = np.clip(mean_map, 1e-6, 1.0 - 1e-6)
                entropy_map = -(
                    clipped * np.log(clipped)
                    + (1.0 - clipped) * np.log(1.0 - clipped)
                ) / math.log(2.0)

                case = image_lookup.loc[image_id]
                if "image_width" in case.index and "image_height" in case.index:
                    image_width = int(case["image_width"])
                    image_height = int(case["image_height"])
                else:
                    with Image.open(ROOT / str(case["image_path"])) as source:
                        image_width, image_height = source.size
                human_masks: list[np.ndarray] = []
                for filename in mask_files[image_id]:
                    with Image.open(mask_dir / filename) as source:
                        mask = source.convert("L")
                    letterboxed = training.letterbox_mask_for_image_size(
                        mask,
                        image_width,
                        image_height,
                        IMAGE_SIZE,
                    )
                    human_masks.append(np.asarray(letterboxed, dtype=np.uint8) > 0)
                human_stack = np.stack(human_masks).astype(np.float32)
                human_mean = human_stack.mean(axis=0)
                empirical = human_mean * (1.0 - human_mean)
                union_boundary = np.logical_or.reduce(
                    [
                        spatial.binary_boundary(mask)
                        for mask in human_stack.astype(bool)
                    ]
                )
                band = ndimage.binary_dilation(union_boundary, structure=structure)
                method_maps = [(method, variance_map)]
                if method == "rater_conditioned_full":
                    method_maps.append(
                        ("rater_conditioned_full_mean_entropy", entropy_map)
                    )
                for map_method, score_map in method_maps:
                    spatial_rows.append(
                        {
                            "isic_id": image_id,
                            "group_id": group_id,
                            "map_method": map_method,
                            **spatial.case_metrics(empirical, score_map, band),
                        }
                    )
            completed += batch_size
            print(
                f"outer inference {method}: {completed}/{len(outer_test)}",
                flush=True,
            )
    return pd.DataFrame(prediction_rows), pd.DataFrame(spatial_rows)


def main() -> int:
    args = parse_args()
    output_dir = args.output_dir or (
        DEFAULT_OUTPUT_BASE / f"outer_fold_{args.outer_fold}" / args.method
    )
    require_empty_output(output_dir)
    device = (
        torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if args.device == "auto"
        else torch.device(args.device)
    )
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA requested but unavailable.")
    seed = FOLD_SEEDS[args.outer_fold]
    training = import_script(
        "stage_k_training_for_oof",
        "61_train_rater_conditioned_probabilistic_segmentation.py",
    )
    stage60 = import_script(
        "stage_j_targets_for_oof",
        "60_build_resolution_invariant_rater_adjusted_targets.py",
    )
    spatial = import_script(
        "stage_p_metrics_for_oof",
        "68_quantify_spatial_disagreement_maps.py",
    )
    training.set_seed(seed)
    cohort = pd.read_csv(args.manifest, dtype=str).fillna("")
    role_column = f"outer_{args.outer_fold}_role"
    fold_targets, coefficients, target_metadata = build_fold_specific_targets(
        cohort, args.pair_targets, role_column, stage60
    )
    fold_targets.to_csv(output_dir / "fold_specific_targets.csv", index=False)
    coefficients.to_csv(
        output_dir / "outer_training_rater_effect_coefficients.csv", index=False
    )
    image_frame, mask_frame = build_frames(
        args.manifest,
        args.seg_metadata,
        args.mask_dir,
        args.outer_fold,
        fold_targets,
    )
    outer_test = image_frame[image_frame["nested_role"].eq("outer_test")].copy()
    if args.method == "direct_image_regression":
        model, history, training_metadata = train_direct(
            image_frame,
            training,
            device,
            seed,
            output_dir,
            args.pretrained,
        )
        predictions = infer_direct(model, outer_test, training, device)
        predictions = predictions.merge(
            fold_targets[
                ["isic_id", "rater_adjusted_boundary_disagreement"]
            ],
            on="isic_id",
            validate="one_to_one",
        )
        predictions.to_csv(output_dir / "outer_test_predictions.csv", index=False)
        spatial_metrics = pd.DataFrame()
    else:
        model, profiles, training_metadata = train_segmentation(
            mask_frame,
            args.method,
            training,
            device,
            seed,
            output_dir,
            args.mask_dir,
            args.pretrained,
            args.num_workers,
        )
        predictions, spatial_metrics = infer_segmentation(
            model,
            profiles,
            args.method,
            outer_test,
            args.seg_metadata,
            args.mask_dir,
            training,
            spatial,
            device,
        )
        predictions = predictions.merge(
            fold_targets[
                ["isic_id", "rater_adjusted_boundary_disagreement"]
            ],
            on="isic_id",
            validate="one_to_one",
        )
        predictions.to_csv(output_dir / "outer_test_predictions.csv", index=False)
        spatial_metrics.to_csv(
            output_dir / "outer_test_spatial_metrics.csv", index=False
        )
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256_file(Path(__file__)),
        "frozen_protocol_sha256": sha256_file(
            PROTOCOL_DIR / "frozen_protocol.json"
        ),
        "outer_fold": args.outer_fold,
        "method": args.method,
        "seed": seed,
        "device": str(device),
        "cohort_counts": image_frame.groupby("nested_role")["isic_id"]
        .nunique()
        .to_dict(),
        "target_adjustment": target_metadata,
        "training": {
            "image_size": IMAGE_SIZE,
            "maximum_epochs": MAX_EPOCHS,
            "patience": PATIENCE,
            "batch_size": BATCH_SIZE,
            "learning_rate": LEARNING_RATE,
            "weight_decay": WEIGHT_DECAY,
            "dropout": DROPOUT,
        },
        "training_result": training_metadata,
        "outer_test_manual_masks_used_for_model_inference": False,
        "outer_test_manual_masks_used_after_inference_for_spatial_metrics": (
            args.method != "direct_image_regression"
        ),
        "outer_test_target_used_for_rater_effect_fit": False,
        "outer_test_target_used_for_model_selection": False,
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(f"completed {args.method}, outer fold {args.outer_fold}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
