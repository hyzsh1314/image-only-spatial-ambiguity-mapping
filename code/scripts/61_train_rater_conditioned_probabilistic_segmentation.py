"""Train an image-only rater-conditioned probabilistic segmentation model.

The model is supervised by every human IMA++ mask in the frozen training role.
Annotator, tool, and skill embeddings condition a shared ResNet-18 U-Net during
training.  At image-only inference, a fixed virtual rater panel derived from
training metadata is applied to every image; no case-specific annotator data,
manual mask, diagnosis, or oracle disagreement is read.

The distribution of virtual-rater segmentations yields a spatial ambiguity map
and case-level segmentation/boundary disagreement scores.  A secondary scalar
head predicts the training-only rater-adjusted boundary target directly.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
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
from torch.cuda.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Dataset


ROOT = Path(__file__).resolve().parents[2]
DATA_ROOT = ROOT / "data"
DEFAULT_SPLIT = (
    DATA_ROOT
    / "experiments"
    / "major_revision"
    / "stage_a_grouped_four_way_split"
    / "ima_four_way_split_manifest.csv"
)
DEFAULT_TARGETS = (
    DATA_ROOT
    / "experiments"
    / "major_revision"
    / "stage_j_resolution_invariant_rater_targets"
    / "image_level_rater_adjusted_targets.csv"
)
DEFAULT_SEG_METADATA = DATA_ROOT / "raw" / "ima_plus_plus" / "seg_metadata_multiannotator_subset.csv"
DEFAULT_MASK_DIR = DATA_ROOT / "raw" / "ima_plus_plus" / "segs"
DEFAULT_PRETRAINED = DATA_ROOT / "pretrained" / "resnet18-f37072fd.pth"
DEFAULT_OUTPUT_BASE = (
    DATA_ROOT
    / "experiments"
    / "major_revision"
    / "stage_k_rater_conditioned_probabilistic_segmentation"
)
TRAIN_SPLIT = "training"
VAL_SPLIT = "model_selection_validation"
CAL_SPLIT = "independent_calibration"
TEST_SPLIT = "held_out_test"
TARGET_COLUMN = "rater_adjusted_boundary_disagreement"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--split-manifest", type=Path, default=DEFAULT_SPLIT)
    parser.add_argument("--targets", type=Path, default=DEFAULT_TARGETS)
    parser.add_argument("--seg-metadata", type=Path, default=DEFAULT_SEG_METADATA)
    parser.add_argument("--mask-dir", type=Path, default=DEFAULT_MASK_DIR)
    parser.add_argument("--pretrained-weights", type=Path, default=DEFAULT_PRETRAINED)
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--image-size", type=int, default=256)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--patience", type=int, default=7)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--scalar-loss-weight", type=float, default=0.25)
    parser.add_argument("--dropout", type=float, default=0.20)
    parser.add_argument("--minimum-profile-masks", type=int, default=20)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--no-preload-cache",
        action="store_false",
        dest="preload_cache",
        help=(
            "Disable in-memory caching of letterboxed images and masks. "
            "Caching is enabled by default to avoid repeated high-resolution I/O."
        ),
    )
    parser.set_defaults(preload_cache=True)
    parser.add_argument("--seed", type=int, default=20260727)
    parser.add_argument("--device", default="auto", choices=("auto", "cuda", "cpu"))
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


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def select_device(requested: str) -> torch.device:
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested but is unavailable.")
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def letterbox_image_and_mask(
    image: Image.Image, mask: Image.Image | None, size: int
) -> tuple[Image.Image, Image.Image | None]:
    width, height = image.size
    scale = min(size / width, size / height)
    new_size = (max(1, int(round(width * scale))), max(1, int(round(height * scale))))
    image_resized = image.resize(new_size, Image.Resampling.BILINEAR)
    image_canvas = Image.new("RGB", (size, size), color=(124, 116, 104))
    offset = ((size - new_size[0]) // 2, (size - new_size[1]) // 2)
    image_canvas.paste(image_resized, offset)
    if mask is None:
        return image_canvas, None
    mask_resized = mask.resize(new_size, Image.Resampling.NEAREST)
    mask_canvas = Image.new("L", (size, size), color=0)
    mask_canvas.paste(mask_resized, offset)
    return image_canvas, mask_canvas


def letterbox_mask_for_image_size(
    mask: Image.Image,
    image_width: int,
    image_height: int,
    size: int,
) -> Image.Image:
    scale = min(size / image_width, size / image_height)
    new_size = (
        max(1, int(round(image_width * scale))),
        max(1, int(round(image_height * scale))),
    )
    mask_resized = mask.resize(new_size, Image.Resampling.NEAREST)
    mask_canvas = Image.new("L", (size, size), color=0)
    offset = ((size - new_size[0]) // 2, (size - new_size[1]) // 2)
    mask_canvas.paste(mask_resized, offset)
    return mask_canvas


def apply_joint_augmentation(
    image: Image.Image, mask: Image.Image, rng: random.Random
) -> tuple[Image.Image, Image.Image]:
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
        mask = mask.transpose(Image.Transpose.FLIP_LEFT_RIGHT)
    if rng.random() < 0.5:
        image = image.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
        mask = mask.transpose(Image.Transpose.FLIP_TOP_BOTTOM)
    turns = rng.randrange(4)
    if turns:
        image = image.rotate(90 * turns)
        mask = mask.rotate(90 * turns)
    image = ImageEnhance.Brightness(image).enhance(rng.uniform(0.90, 1.10))
    image = ImageEnhance.Contrast(image).enhance(rng.uniform(0.90, 1.10))
    image = ImageEnhance.Color(image).enhance(rng.uniform(0.90, 1.10))
    return image, mask


def image_tensor(image: Image.Image) -> torch.Tensor:
    array = np.asarray(image, dtype=np.float32) / 255.0
    mean = np.asarray([0.485, 0.456, 0.406], dtype=np.float32)
    std = np.asarray([0.229, 0.224, 0.225], dtype=np.float32)
    array = (array - mean) / std
    return torch.from_numpy(array.transpose(2, 0, 1).copy())


def mask_tensor(mask: Image.Image) -> torch.Tensor:
    array = (np.asarray(mask, dtype=np.uint8) > 0).astype(np.float32)
    return torch.from_numpy(array[None, :, :])


class MultiRaterMaskDataset(Dataset):
    def __init__(
        self,
        frame: pd.DataFrame,
        image_size: int,
        training: bool,
        annotator_map: dict[str, int],
        tool_map: dict[str, int],
        skill_map: dict[str, int],
        seed: int,
        mask_dir: Path,
        preload_cache: bool,
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.image_size = image_size
        self.training = training
        self.annotator_map = annotator_map
        self.tool_map = tool_map
        self.skill_map = skill_map
        self.seed = seed
        self.mask_dir = mask_dir
        self.preload_cache = preload_cache
        self.image_cache: dict[str, Image.Image] = {}
        self.mask_cache: dict[str, Image.Image] = {}
        if self.preload_cache:
            image_sizes: dict[str, tuple[int, int]] = {}
            for image_path in sorted(self.frame["image_path"].astype(str).unique()):
                with Image.open(ROOT / image_path) as source:
                    image = source.convert("RGB")
                image_sizes[image_path] = image.size
                image_canvas, _ = letterbox_image_and_mask(
                    image, None, self.image_size
                )
                self.image_cache[image_path] = image_canvas
            for row in self.frame.itertuples(index=False):
                image_path = str(row.image_path)
                filename = str(row.seg_filename)
                if filename in self.mask_cache:
                    continue
                with Image.open(self.mask_dir / filename) as source:
                    mask = source.convert("L")
                width, height = image_sizes[image_path]
                self.mask_cache[filename] = letterbox_mask_for_image_size(
                    mask, width, height, self.image_size
                )

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.frame.iloc[index]
        if self.preload_cache:
            image = self.image_cache[str(row["image_path"])].copy()
            mask = self.mask_cache[str(row["seg_filename"])].copy()
        else:
            with Image.open(ROOT / str(row["image_path"])) as source:
                image = source.convert("RGB")
            with Image.open(self.mask_dir / str(row["seg_filename"])) as source:
                mask = source.convert("L")
            image, mask = letterbox_image_and_mask(image, mask, self.image_size)
            assert mask is not None
        if self.training:
            worker = torch.utils.data.get_worker_info()
            worker_seed = 0 if worker is None else int(worker.seed)
            rng = random.Random(self.seed + worker_seed + index + random.randrange(1_000_000))
            image, mask = apply_joint_augmentation(image, mask, rng)
        return {
            "image": image_tensor(image),
            "mask": mask_tensor(mask),
            "annotator": torch.tensor(self.annotator_map.get(str(row["annotator"]), 0)),
            "tool": torch.tensor(self.tool_map.get(str(row["tool"]), 0)),
            "skill": torch.tensor(self.skill_map.get(str(row["skill_level"]), 0)),
            "ambiguity_target": torch.tensor(float(row[TARGET_COLUMN]), dtype=torch.float32),
            "isic_id": str(row["isic_id"]),
        }


class ImageOnlyDataset(Dataset):
    def __init__(
        self, frame: pd.DataFrame, image_size: int, preload_cache: bool
    ) -> None:
        self.frame = frame.reset_index(drop=True)
        self.image_size = image_size
        self.preload_cache = preload_cache
        self.image_cache: dict[str, Image.Image] = {}
        if self.preload_cache:
            for image_path in sorted(self.frame["image_path"].astype(str).unique()):
                with Image.open(ROOT / image_path) as source:
                    image = source.convert("RGB")
                image, _ = letterbox_image_and_mask(image, None, self.image_size)
                self.image_cache[image_path] = image

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, object]:
        row = self.frame.iloc[index]
        if self.preload_cache:
            image = self.image_cache[str(row["image_path"])].copy()
        else:
            with Image.open(ROOT / str(row["image_path"])) as source:
                image = source.convert("RGB")
            image, _ = letterbox_image_and_mask(image, None, self.image_size)
        return {
            "image": image_tensor(image),
            "isic_id": str(row["isic_id"]),
            "split": str(row["split"]),
        }


class BasicBlock(nn.Module):
    expansion = 1

    def __init__(self, in_channels: int, channels: int, stride: int = 1) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(
            in_channels, channels, kernel_size=3, stride=stride, padding=1, bias=False
        )
        self.bn1 = nn.BatchNorm2d(channels)
        self.relu = nn.ReLU(inplace=True)
        self.conv2 = nn.Conv2d(channels, channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(channels)
        if stride != 1 or in_channels != channels:
            self.downsample = nn.Sequential(
                nn.Conv2d(in_channels, channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(channels),
            )
        else:
            self.downsample = nn.Identity()

    def forward(self, inputs: torch.Tensor) -> torch.Tensor:
        residual = self.downsample(inputs)
        outputs = self.relu(self.bn1(self.conv1(inputs)))
        outputs = self.bn2(self.conv2(outputs))
        return self.relu(outputs + residual)


class ResNet18Encoder(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.in_channels = 64
        self.conv1 = nn.Conv2d(3, 64, 7, stride=2, padding=3, bias=False)
        self.bn1 = nn.BatchNorm2d(64)
        self.relu = nn.ReLU(inplace=True)
        self.maxpool = nn.MaxPool2d(3, stride=2, padding=1)
        self.layer1 = self._layer(64, 2, 1)
        self.layer2 = self._layer(128, 2, 2)
        self.layer3 = self._layer(256, 2, 2)
        self.layer4 = self._layer(512, 2, 2)

    def _layer(self, channels: int, blocks: int, stride: int) -> nn.Sequential:
        layers = [BasicBlock(self.in_channels, channels, stride)]
        self.in_channels = channels
        layers.extend(BasicBlock(self.in_channels, channels) for _ in range(1, blocks))
        return nn.Sequential(*layers)

    def forward(
        self, inputs: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        stem = self.relu(self.bn1(self.conv1(inputs)))
        layer1 = self.layer1(self.maxpool(stem))
        layer2 = self.layer2(layer1)
        layer3 = self.layer3(layer2)
        layer4 = self.layer4(layer3)
        return stem, layer1, layer2, layer3, layer4


class DecoderBlock(nn.Module):
    def __init__(self, in_channels: int, skip_channels: int, out_channels: int, dropout: float) -> None:
        super().__init__()
        self.conv = nn.Sequential(
            nn.Conv2d(in_channels + skip_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
            nn.Dropout2d(dropout),
            nn.Conv2d(out_channels, out_channels, 3, padding=1, bias=False),
            nn.BatchNorm2d(out_channels),
            nn.ReLU(inplace=True),
        )

    def forward(self, inputs: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        outputs = F.interpolate(inputs, size=skip.shape[-2:], mode="bilinear", align_corners=False)
        return self.conv(torch.cat((outputs, skip), dim=1))


class RaterConditionedUNet(nn.Module):
    def __init__(
        self,
        n_annotators: int,
        n_tools: int,
        n_skills: int,
        dropout: float,
    ) -> None:
        super().__init__()
        self.encoder = ResNet18Encoder()
        self.annotator_embedding = nn.Embedding(n_annotators, 8)
        self.tool_embedding = nn.Embedding(n_tools, 4)
        self.skill_embedding = nn.Embedding(n_skills, 4)
        self.film = nn.Linear(16, 1024)
        self.bottleneck_dropout = nn.Dropout2d(dropout)
        self.up4 = DecoderBlock(512, 256, 256, dropout)
        self.up3 = DecoderBlock(256, 128, 128, dropout)
        self.up2 = DecoderBlock(128, 64, 64, dropout)
        self.up1 = DecoderBlock(64, 64, 32, dropout)
        self.final = nn.Sequential(
            nn.Upsample(scale_factor=2, mode="bilinear", align_corners=False),
            nn.Conv2d(32, 16, 3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(16, 1, 1),
        )
        self.scalar_head = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Dropout(dropout),
            nn.Linear(512, 1),
        )

    def forward(
        self,
        images: torch.Tensor,
        annotators: torch.Tensor,
        tools: torch.Tensor,
        skills: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        stem, layer1, layer2, layer3, layer4 = self.encoder(images)
        condition = torch.cat(
            (
                self.annotator_embedding(annotators),
                self.tool_embedding(tools),
                self.skill_embedding(skills),
            ),
            dim=1,
        )
        gamma, beta = self.film(condition).chunk(2, dim=1)
        conditioned = layer4 * (1.0 + gamma[:, :, None, None]) + beta[:, :, None, None]
        conditioned = self.bottleneck_dropout(conditioned)
        outputs = self.up4(conditioned, layer3)
        outputs = self.up3(outputs, layer2)
        outputs = self.up2(outputs, layer1)
        outputs = self.up1(outputs, stem)
        logits = self.final(outputs)
        scalar = torch.sigmoid(self.scalar_head(layer4).squeeze(1))
        return logits, scalar


def load_pretrained_encoder(model: RaterConditionedUNet, path: Path) -> dict[str, object]:
    if not path.exists():
        raise FileNotFoundError(
            f"Required ImageNet ResNet-18 weights not found: {path}. "
            "Training will not silently fall back to random initialization."
        )
    with path.open("rb") as handle:
        state = torch.load(handle, map_location="cpu")
    encoder_state = {
        key: value
        for key, value in state.items()
        if key.startswith(("conv1", "bn1", "layer1", "layer2", "layer3", "layer4"))
    }
    result = model.encoder.load_state_dict(encoder_state, strict=True)
    return {
        "missing_keys": list(result.missing_keys),
        "unexpected_keys": list(result.unexpected_keys),
        "loaded_parameter_tensors": len(encoder_state),
    }


def dice_loss(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
    probabilities = torch.sigmoid(logits)
    numerator = 2.0 * torch.sum(probabilities * targets, dim=(1, 2, 3)) + 1.0
    denominator = (
        torch.sum(probabilities, dim=(1, 2, 3))
        + torch.sum(targets, dim=(1, 2, 3))
        + 1.0
    )
    return torch.mean(1.0 - numerator / denominator)


def run_epoch(
    model: RaterConditionedUNet,
    loader: DataLoader,
    device: torch.device,
    optimizer: torch.optim.Optimizer | None,
    scaler: GradScaler,
    scalar_weight: float,
) -> dict[str, float]:
    training = optimizer is not None
    model.train(training)
    totals = {"loss": 0.0, "segmentation_loss": 0.0, "scalar_loss": 0.0, "n": 0}
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        masks = batch["mask"].to(device, non_blocking=True)
        annotators = batch["annotator"].to(device, non_blocking=True)
        tools = batch["tool"].to(device, non_blocking=True)
        skills = batch["skill"].to(device, non_blocking=True)
        targets = batch["ambiguity_target"].to(device, non_blocking=True)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with autocast(enabled=device.type == "cuda"):
            logits, scalar = model(images, annotators, tools, skills)
            segmentation = 0.5 * F.binary_cross_entropy_with_logits(logits, masks) + 0.5 * dice_loss(
                logits, masks
            )
            scalar_loss = F.smooth_l1_loss(scalar, targets, beta=0.10)
            loss = segmentation + scalar_weight * scalar_loss
        if training:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            scaler.step(optimizer)
            scaler.update()
        n = len(images)
        totals["loss"] += float(loss.item()) * n
        totals["segmentation_loss"] += float(segmentation.item()) * n
        totals["scalar_loss"] += float(scalar_loss.item()) * n
        totals["n"] += n
    output = {
        key: value / totals["n"] for key, value in totals.items() if key != "n"
    }
    output["n"] = float(totals["n"])
    return output


def disk_kernel(tolerance: float, device: torch.device) -> torch.Tensor:
    radius = int(math.ceil(tolerance))
    coordinates = torch.arange(-radius, radius + 1, device=device)
    rows, columns = torch.meshgrid(coordinates, coordinates, indexing="ij")
    kernel = (rows.float().square() + columns.float().square() <= tolerance**2).float()
    return kernel[None, None, :, :]


def profile_distribution_disagreement(
    masks: torch.Tensor,
) -> tuple[float, float]:
    """Mean pairwise disagreement using exact discrete Euclidean tolerances."""
    masks = masks.bool()
    mask_float = masks[:, None, :, :].float()
    neighbor_count = F.conv2d(
        mask_float,
        torch.ones((1, 1, 3, 3), device=masks.device),
        padding=1,
    )
    boundaries = masks & ~(neighbor_count[:, 0] == 9)
    diagonal = math.hypot(masks.shape[-2], masks.shape[-1])
    dilated_boundaries = []
    for fraction in (0.005, 0.01, 0.02):
        tolerance = fraction * diagonal
        kernel = disk_kernel(tolerance, masks.device)
        padding = kernel.shape[-1] // 2
        dilated_boundaries.append(
            F.conv2d(boundaries[:, None].float(), kernel, padding=padding)[:, 0] > 0
        )

    segmentation_values = []
    boundary_values = []
    for left_index, right_index in itertools.combinations(range(len(masks)), 2):
        left = masks[left_index]
        right = masks[right_index]
        denominator = float(left.sum().item() + right.sum().item())
        if denominator == 0:
            segmentation_values.append(0.0)
        else:
            intersection = float(torch.logical_and(left, right).sum().item())
            segmentation_values.append(1.0 - 2.0 * intersection / denominator)

        left_boundary = boundaries[left_index]
        right_boundary = boundaries[right_index]
        left_count = int(left_boundary.sum().item())
        right_count = int(right_boundary.sum().item())
        if left_count == 0 and right_count == 0:
            boundary_values.append(0.0)
        elif left_count == 0 or right_count == 0:
            boundary_values.append(1.0)
        else:
            tolerance_scores = []
            for dilated in dilated_boundaries:
                left_match = float(
                    dilated[right_index][left_boundary].float().mean().item()
                )
                right_match = float(
                    dilated[left_index][right_boundary].float().mean().item()
                )
                tolerance_scores.append(0.5 * (left_match + right_match))
            boundary_values.append(
                1.0 - float(sum(tolerance_scores) / len(tolerance_scores))
            )
    return (
        float(sum(segmentation_values) / len(segmentation_values)),
        float(sum(boundary_values) / len(boundary_values)),
    )


def pearson_correlation(left: list[float], right: list[float]) -> float:
    if len(left) < 3:
        return float("nan")
    left_mean = sum(left) / len(left)
    right_mean = sum(right) / len(right)
    left_centered = [value - left_mean for value in left]
    right_centered = [value - right_mean for value in right]
    numerator = sum(
        left_value * right_value
        for left_value, right_value in zip(left_centered, right_centered)
    )
    left_norm = math.sqrt(sum(value * value for value in left_centered))
    right_norm = math.sqrt(sum(value * value for value in right_centered))
    if left_norm == 0 or right_norm == 0:
        return float("nan")
    return float(numerator / (left_norm * right_norm))


def average_ranks(values: list[float]) -> list[float]:
    order = sorted(range(len(values)), key=lambda index: values[index])
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = 0.5 * ((start + 1) + end)
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    return ranks


def spearman_correlation(left: list[float], right: list[float]) -> float:
    left_rank = average_ranks(left)
    right_rank = average_ranks(right)
    return pearson_correlation(left_rank, right_rank)


def virtual_rater_profiles(
    training_masks: pd.DataFrame,
    annotator_map: dict[str, int],
    tool_map: dict[str, int],
    skill_map: dict[str, int],
    minimum_masks: int,
) -> list[dict[str, object]]:
    counts = (
        training_masks.groupby(["annotator", "tool", "skill_level"])
        .size()
        .reset_index(name="n_masks")
        .sort_values(["annotator", "n_masks"], ascending=[True, False])
    )
    profiles: list[dict[str, object]] = []
    for annotator, frame in counts.groupby("annotator", sort=True):
        best = frame.iloc[0]
        total = int(frame["n_masks"].sum())
        if total < minimum_masks:
            continue
        profiles.append(
            {
                "annotator": str(annotator),
                "tool": str(best["tool"]),
                "skill_level": str(best["skill_level"]),
                "training_masks_for_annotator": total,
                "profile_masks": int(best["n_masks"]),
                "annotator_index": annotator_map[str(annotator)],
                "tool_index": tool_map[str(best["tool"])],
                "skill_index": skill_map[str(best["skill_level"])],
            }
        )
    if len(profiles) < 3:
        raise ValueError("Fewer than three sufficiently represented virtual raters.")
    return profiles


@torch.no_grad()
def infer_image_only_distribution(
    model: RaterConditionedUNet,
    loader: DataLoader,
    device: torch.device,
    profiles: list[dict[str, object]],
) -> pd.DataFrame:
    model.eval()
    rows: list[dict[str, object]] = []
    profile_annotators = torch.tensor(
        [int(profile["annotator_index"]) for profile in profiles],
        device=device,
        dtype=torch.long,
    )
    profile_tools = torch.tensor(
        [int(profile["tool_index"]) for profile in profiles],
        device=device,
        dtype=torch.long,
    )
    profile_skills = torch.tensor(
        [int(profile["skill_index"]) for profile in profiles],
        device=device,
        dtype=torch.long,
    )
    for batch in loader:
        images = batch["image"].to(device, non_blocking=True)
        batch_size = len(images)
        panel_size = len(profiles)
        expanded_images = (
            images[:, None, :, :, :]
            .expand(batch_size, panel_size, *images.shape[1:])
            .reshape(batch_size * panel_size, *images.shape[1:])
        )
        annotators = profile_annotators.repeat(batch_size)
        tools = profile_tools.repeat(batch_size)
        skills = profile_skills.repeat(batch_size)
        with autocast(enabled=device.type == "cuda"):
            logits, scalar = model(expanded_images, annotators, tools, skills)
            probabilities = torch.sigmoid(logits)
        probabilities = probabilities.reshape(
            batch_size, panel_size, probabilities.shape[-2], probabilities.shape[-1]
        ).float()
        scalar = scalar.reshape(batch_size, panel_size)
        for index in range(batch_size):
            profile_probability_tensor = probabilities[index]
            profile_masks = profile_probability_tensor >= 0.5
            segmentation_value, boundary_value = profile_distribution_disagreement(
                profile_masks
            )
            spatial_variance = torch.var(
                profile_probability_tensor, dim=0, unbiased=False
            )
            rows.append(
                {
                    "isic_id": str(batch["isic_id"][index]),
                    "split": str(batch["split"][index]),
                    "virtual_rater_panel_size": panel_size,
                    "predicted_segmentation_disagreement_from_profiles": segmentation_value,
                    "predicted_boundary_disagreement_from_profiles": boundary_value,
                    "predicted_boundary_disagreement_direct_head": float(
                        scalar[index].float().mean().item()
                    ),
                    "mean_spatial_probability_variance": float(
                        spatial_variance.mean().item()
                    ),
                    "q95_spatial_probability_variance": float(
                        torch.quantile(spatial_variance, 0.95).item()
                    ),
                    "mean_consensus_foreground_fraction": float(
                        (
                            profile_masks.float().mean(dim=0) >= 0.5
                        ).float().mean().item()
                    ),
                }
            )
    return pd.DataFrame(rows)


def load_frames(
    split_path: Path,
    targets_path: Path,
    metadata_path: Path,
    mask_dir: Path,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    split = pd.read_csv(split_path, dtype=str).fillna("")
    target_chunks: list[pd.DataFrame] = []
    for chunk in pd.read_csv(
        targets_path,
        usecols=[
            "isic_id",
            "split",
            "rater_adjusted_segmentation_disagreement",
            TARGET_COLUMN,
        ],
        chunksize=512,
    ):
        selected = chunk[chunk["split"].isin([TRAIN_SPLIT, VAL_SPLIT])]
        if not selected.empty:
            target_chunks.append(selected)
    targets = pd.concat(target_chunks, ignore_index=True)
    target_columns = {"isic_id", "split", TARGET_COLUMN}
    if missing := sorted(target_columns.difference(targets.columns)):
        raise ValueError(f"Target file missing columns: {missing}")
    image_frame = split[["isic_id", "split", "image_path", "group_id"]].merge(
        targets[
            [
                "isic_id",
                "split",
                "rater_adjusted_segmentation_disagreement",
                TARGET_COLUMN,
            ]
        ],
        on=["isic_id", "split"],
        how="left",
        validate="one_to_one",
    )
    metadata = pd.read_csv(metadata_path, dtype=str).fillna("")
    metadata = metadata[
        metadata["annotator"].str.match(r"^A\d+$")
        & metadata["ISIC_id"].isin(
            set(image_frame[image_frame["split"].isin([TRAIN_SPLIT, VAL_SPLIT])]["isic_id"])
        )
    ].copy()
    metadata = metadata.rename(columns={"ISIC_id": "isic_id"})
    mask_frame = image_frame[
        image_frame["split"].isin([TRAIN_SPLIT, VAL_SPLIT])
    ].merge(
        metadata[["isic_id", "seg_filename", "annotator", "tool", "skill_level"]],
        on="isic_id",
        how="inner",
        validate="one_to_many",
    )
    missing_masks = [
        name for name in mask_frame["seg_filename"] if not (mask_dir / str(name)).exists()
    ]
    if missing_masks:
        raise FileNotFoundError(f"Missing mask files: {missing_masks[:10]}")
    return image_frame, mask_frame, targets


def main() -> int:
    args = parse_args()
    if args.image_size % 32 or args.image_size < 128:
        raise ValueError("Image size must be at least 128 and divisible by 32.")
    if args.epochs < 1 or args.patience < 1 or args.batch_size < 1:
        raise ValueError("Invalid training duration or batch size.")
    output_dir = args.output_dir or (DEFAULT_OUTPUT_BASE / f"seed_{args.seed}")
    ensure_empty_output(output_dir)
    set_seed(args.seed)
    device = select_device(args.device)
    image_frame, mask_frame, targets = load_frames(
        args.split_manifest, args.targets, args.seg_metadata, args.mask_dir
    )
    training_masks = mask_frame[mask_frame["split"].eq(TRAIN_SPLIT)].copy()
    validation_masks = mask_frame[mask_frame["split"].eq(VAL_SPLIT)].copy()
    if training_masks.empty or validation_masks.empty:
        raise ValueError("Training or validation mask records are empty.")

    training_annotators = sorted(training_masks["annotator"].unique())
    training_tools = sorted(training_masks["tool"].unique())
    training_skills = sorted(training_masks["skill_level"].unique())
    annotator_map = {"<UNK>": 0, **{value: i + 1 for i, value in enumerate(training_annotators)}}
    tool_map = {"<UNK>": 0, **{value: i + 1 for i, value in enumerate(training_tools)}}
    skill_map = {"<UNK>": 0, **{value: i + 1 for i, value in enumerate(training_skills)}}
    profiles = virtual_rater_profiles(
        training_masks,
        annotator_map,
        tool_map,
        skill_map,
        args.minimum_profile_masks,
    )

    pin_memory = device.type == "cuda"
    print(
        "Preparing in-memory letterbox cache for training and validation"
        if args.preload_cache
        else "Using on-demand image and mask loading",
        flush=True,
    )
    train_dataset = MultiRaterMaskDataset(
            training_masks,
            args.image_size,
            True,
            annotator_map,
            tool_map,
            skill_map,
            args.seed,
            args.mask_dir,
            args.preload_cache,
        )
    validation_dataset = MultiRaterMaskDataset(
            validation_masks,
            args.image_size,
            False,
            annotator_map,
            tool_map,
            skill_map,
            args.seed,
            args.mask_dir,
            args.preload_cache,
        )
    print("Dataset cache ready", flush=True)
    train_loader = DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )
    val_loader = DataLoader(
        validation_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        pin_memory=pin_memory,
        persistent_workers=args.num_workers > 0,
    )
    model = RaterConditionedUNet(
        len(annotator_map), len(tool_map), len(skill_map), args.dropout
    ).to(device)
    pretrained_load = load_pretrained_encoder(model, args.pretrained_weights)
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="min", factor=0.5, patience=2
    )
    scaler = GradScaler(enabled=device.type == "cuda")
    checkpoint_path = output_dir / "model_best.pt"
    progress_path = output_dir / "progress.jsonl"
    history: list[dict[str, object]] = []
    best_validation_loss = math.inf
    best_epoch = 0
    no_improvement = 0
    print(
        f"Training seed={args.seed} on {len(training_masks)} masks; "
        f"validation={len(validation_masks)} masks; virtual panel={len(profiles)}",
        flush=True,
    )
    for epoch in range(1, args.epochs + 1):
        training_metrics = run_epoch(
            model,
            train_loader,
            device,
            optimizer,
            scaler,
            args.scalar_loss_weight,
        )
        validation_metrics = run_epoch(
            model,
            val_loader,
            device,
            None,
            scaler,
            args.scalar_loss_weight,
        )
        scheduler.step(validation_metrics["loss"])
        history.append(
            {
                "epoch": epoch,
                "learning_rate": float(optimizer.param_groups[0]["lr"]),
                **{f"training_{key}": value for key, value in training_metrics.items()},
                **{f"validation_{key}": value for key, value in validation_metrics.items()},
            }
        )
        with progress_path.open("a", encoding="utf-8") as progress_handle:
            progress_handle.write(json.dumps(history[-1]) + "\n")
        print(
            f"epoch {epoch}/{args.epochs}: train={training_metrics['loss']:.5f}; "
            f"validation={validation_metrics['loss']:.5f}",
            flush=True,
        )
        if validation_metrics["loss"] + 1e-8 < best_validation_loss:
            best_validation_loss = validation_metrics["loss"]
            best_epoch = epoch
            no_improvement = 0
            with checkpoint_path.open("wb") as handle:
                torch.save(
                    {
                        "model_state": model.state_dict(),
                        "epoch": epoch,
                        "validation_loss": best_validation_loss,
                        "annotator_map": annotator_map,
                        "tool_map": tool_map,
                        "skill_map": skill_map,
                        "virtual_rater_profiles": profiles,
                    },
                    handle,
                )
        else:
            no_improvement += 1
            if no_improvement >= args.patience:
                print(f"Early stopping at epoch {epoch}; best epoch={best_epoch}", flush=True)
                break

    with checkpoint_path.open("rb") as handle:
        checkpoint = torch.load(handle, map_location=device)
    model.load_state_dict(checkpoint["model_state"])
    pd.DataFrame(history).to_csv(output_dir / "training_history.csv", index=False)
    pd.DataFrame(profiles).to_csv(output_dir / "virtual_rater_panel.csv", index=False)

    prediction_frames: list[pd.DataFrame] = []
    for split_name, filename in (
        (VAL_SPLIT, "validation_image_only_predictions.csv"),
        (CAL_SPLIT, "calibration_image_only_predictions.csv"),
        (TEST_SPLIT, "held_out_test_image_only_predictions.csv"),
    ):
        frame = image_frame[image_frame["split"].eq(split_name)][
            ["isic_id", "split", "image_path"]
        ].copy()
        loader = DataLoader(
            ImageOnlyDataset(frame, args.image_size, args.preload_cache),
            batch_size=max(1, args.batch_size // 2),
            shuffle=False,
            num_workers=args.num_workers,
            pin_memory=pin_memory,
            persistent_workers=args.num_workers > 0,
        )
        predictions = infer_image_only_distribution(model, loader, device, profiles)
        predictions.to_csv(output_dir / filename, index=False)
        prediction_frames.append(predictions)

    validation_predictions = prediction_frames[0].merge(
        targets[
            targets["split"].eq(VAL_SPLIT)
        ][
            [
                "isic_id",
                "rater_adjusted_segmentation_disagreement",
                "rater_adjusted_boundary_disagreement",
            ]
        ],
        on="isic_id",
        how="left",
        validate="one_to_one",
    )
    validation_metrics = {}
    for prediction_column, target_column in (
        (
            "predicted_boundary_disagreement_from_profiles",
            "rater_adjusted_boundary_disagreement",
        ),
        (
            "predicted_boundary_disagreement_direct_head",
            "rater_adjusted_boundary_disagreement",
        ),
        (
            "predicted_segmentation_disagreement_from_profiles",
            "rater_adjusted_segmentation_disagreement",
        ),
    ):
        prediction = [
            float(value) for value in validation_predictions[prediction_column].tolist()
        ]
        target = [
            float(value) for value in validation_predictions[target_column].tolist()
        ]
        residual_sum = sum(
            (prediction_value - target_value) ** 2
            for prediction_value, target_value in zip(prediction, target)
        )
        target_mean = sum(target) / len(target)
        target_sum_squares = sum((value - target_mean) ** 2 for value in target)
        validation_metrics[prediction_column] = {
            "target": target_column,
            "mae": float(
                sum(
                    abs(prediction_value - target_value)
                    for prediction_value, target_value in zip(prediction, target)
                )
                / len(target)
            ),
            "rmse": float(math.sqrt(residual_sum / len(target))),
            "spearman": spearman_correlation(prediction, target),
            "pearson": pearson_correlation(prediction, target),
            "r2": float(1.0 - residual_sum / target_sum_squares),
        }
    validation_predictions.to_csv(
        output_dir / "validation_predictions_with_oracle.csv", index=False
    )
    config = {
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "script": str(Path(__file__).resolve().relative_to(ROOT)),
        "script_sha256": sha256_file(Path(__file__).resolve()),
        "seed": args.seed,
        "device": str(device),
        "model": "imagenet_resnet18_rater_conditioned_unet",
        "probabilistic_mechanism": "fixed training-derived virtual-rater mixture",
        "image_size": args.image_size,
        "training_masks": len(training_masks),
        "training_images": int(training_masks["isic_id"].nunique()),
        "validation_masks": len(validation_masks),
        "validation_images": int(validation_masks["isic_id"].nunique()),
        "virtual_rater_panel_size": len(profiles),
        "minimum_profile_masks": args.minimum_profile_masks,
        "preload_cache": args.preload_cache,
        "pretrained_weights": str(args.pretrained_weights.resolve().relative_to(ROOT)),
        "pretrained_sha256": sha256_file(args.pretrained_weights),
        "pretrained_load": pretrained_load,
        "best_epoch": best_epoch,
        "best_validation_composite_loss": best_validation_loss,
        "validation_image_only_metrics": validation_metrics,
        "test_masks_or_targets_read_during_training_or_inference": False,
        "calibration_masks_or_targets_read_during_training_or_inference": False,
        "args": {
            key: str(value) if isinstance(value, Path) else value
            for key, value in vars(args).items()
        },
    }
    (output_dir / "run_config.json").write_text(
        json.dumps(config, indent=2) + "\n", encoding="utf-8"
    )
    (output_dir / "README.md").write_text(
        "# Stage K — rater-conditioned probabilistic segmentation\n\n"
        "The model is trained on all human masks in the frozen training role. "
        "At inference it receives an RGB image and a fixed panel of virtual-rater "
        "profiles learned from training metadata; no case-specific rater data or "
        "manual mask is read. Variation across profile-conditioned segmentation "
        "probabilities produces the spatial ambiguity map and case-level disagreement. "
        "Validation masks and Stage-J targets are used only for model selection and "
        "validation reporting. Calibration and held-out outputs are image-only.\n",
        encoding="utf-8",
    )
    print(json.dumps(validation_metrics, indent=2))
    print(f"Output: {output_dir}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
