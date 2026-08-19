"""Resume outer-fold inference from a completed segmentation checkpoint.

This is used only when training and checkpoint selection completed but outer
inference failed. It never retrains or reselects a model.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import shutil
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
import torch


ROOT = Path(__file__).resolve().parents[2]


def import_script(name: str, filename: str):
    path = ROOT / "code" / "scripts" / filename
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Could not import {path}")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--outer-fold", type=int, choices=(0, 1, 2), required=True)
    parser.add_argument(
        "--method",
        choices=(
            "rater_conditioned_full",
            "rater_conditioned_annotator_only",
            "unconditioned_mc_dropout_segmentation",
        ),
        required=True,
    )
    parser.add_argument("--source-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if args.output_dir.exists() and any(args.output_dir.iterdir()):
        raise FileExistsError(f"Refusing to overwrite: {args.output_dir}")
    args.output_dir.mkdir(parents=True, exist_ok=True)
    stage69 = import_script(
        "stage_q_training_resume", "69_train_grouped_nested_oof_ablation.py"
    )
    training = import_script(
        "stage_k_training_resume",
        "61_train_rater_conditioned_probabilistic_segmentation.py",
    )
    spatial = import_script(
        "stage_p_metrics_resume", "68_quantify_spatial_disagreement_maps.py"
    )
    device = torch.device(args.device)
    seed = stage69.FOLD_SEEDS[args.outer_fold]
    training.set_seed(seed)

    fold_targets = pd.read_csv(args.source_dir / "fold_specific_targets.csv")
    image_frame, _ = stage69.build_frames(
        stage69.DEFAULT_MANIFEST,
        stage69.DEFAULT_METADATA,
        stage69.DEFAULT_MASK_DIR,
        args.outer_fold,
        fold_targets,
    )
    outer_test = image_frame[image_frame["nested_role"].eq("outer_test")].copy()
    checkpoint_path = args.source_dir / "model_best.pt"
    with checkpoint_path.open("rb") as handle:
        checkpoint = torch.load(handle, map_location=device)
    if checkpoint.get("method") != args.method:
        raise ValueError("Checkpoint method does not match requested method.")
    model = training.RaterConditionedUNet(
        len(checkpoint["annotator_map"]),
        len(checkpoint["tool_map"]),
        len(checkpoint["skill_map"]),
        stage69.DROPOUT,
    ).to(device)
    model.load_state_dict(checkpoint["model_state"])
    profiles = list(checkpoint["virtual_rater_profiles"])
    predictions, spatial_metrics = stage69.infer_segmentation(
        model,
        profiles,
        args.method,
        outer_test,
        stage69.DEFAULT_METADATA,
        stage69.DEFAULT_MASK_DIR,
        training,
        spatial,
        device,
    )
    predictions = predictions.merge(
        fold_targets[["isic_id", "rater_adjusted_boundary_disagreement"]],
        on="isic_id",
        validate="one_to_one",
    )
    predictions.to_csv(args.output_dir / "outer_test_predictions.csv", index=False)
    spatial_metrics.to_csv(
        args.output_dir / "outer_test_spatial_metrics.csv", index=False
    )
    for filename in (
        "fold_specific_targets.csv",
        "model_best.pt",
        "outer_training_rater_effect_coefficients.csv",
        "training_history.csv",
        "virtual_rater_panel.csv",
    ):
        shutil.copy2(args.source_dir / filename, args.output_dir / filename)
    source_config_path = args.source_dir / "run_config.json"
    source_config = (
        json.loads(source_config_path.read_text(encoding="utf-8"))
        if source_config_path.exists()
        else {}
    )
    config = {
        **source_config,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "resume_script": str(Path(__file__).resolve().relative_to(ROOT)),
        "outer_fold": args.outer_fold,
        "method": args.method,
        "source_completed_checkpoint_directory": str(
            args.source_dir.relative_to(ROOT)
        ),
        "training_repeated": False,
        "checkpoint_reselected": False,
        "boundary_pair_scoring_device": "cpu",
        "outer_test_predictions": len(predictions),
        "outer_test_spatial_metric_rows": len(spatial_metrics),
        "outer_test_manual_masks_used_for_model_inference": False,
        "outer_test_manual_masks_used_after_inference_for_spatial_metrics": True,
        "outer_test_target_used_for_model_selection": False,
    }
    (args.output_dir / "run_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    print(
        f"resumed inference complete: fold={args.outer_fold}, "
        f"method={args.method}, cases={len(predictions)}",
        flush=True,
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
