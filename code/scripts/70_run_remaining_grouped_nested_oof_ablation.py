"""Run the remaining frozen grouped nested OOF ablation tasks sequentially.

Completed runs with a run_config.json and outer_test_predictions.csv are
verified and skipped. Every new task writes to its own immutable formal_v1
directory and a sibling log file.
"""

from __future__ import annotations

import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
SCRIPT = ROOT / "code" / "scripts" / "69_train_grouped_nested_oof_ablation.py"
BASE = (
    ROOT
    / "data"
    / "experiments"
    / "major_revision"
    / "stage_q_grouped_nested_oof_ablation_models"
)
METHODS = (
    "direct_image_regression",
    "rater_conditioned_full",
    "rater_conditioned_annotator_only",
    "unconditioned_mc_dropout_segmentation",
)
EXPECTED_CASES = {0: 718, 1: 718, 2: 719}


def completed(output: Path, expected: int) -> bool:
    config = output / "run_config.json"
    predictions = output / "outer_test_predictions.csv"
    if not config.exists() or not predictions.exists():
        return False
    return len(pd.read_csv(predictions, usecols=["isic_id"])) == expected


def main() -> int:
    tasks = [(fold, method) for fold in (1, 2) for method in METHODS]
    for task_index, (fold, method) in enumerate(tasks, start=1):
        version = (
            "formal_v2"
            if fold in (1, 2)
            and method == "unconditioned_mc_dropout_segmentation"
            else "formal_v1"
        )
        output = BASE / f"outer_fold_{fold}" / f"{method}_{version}"
        log_path = BASE / f"outer_fold_{fold}" / f"{method}_formal_v1.log"
        if completed(output, EXPECTED_CASES[fold]):
            print(
                f"[{task_index}/{len(tasks)}] verified and skipped: "
                f"fold={fold}, method={method}",
                flush=True,
            )
            continue
        if output.exists() and any(output.iterdir()):
            raise RuntimeError(
                f"Partial non-empty run requires a new version, refusing: {output}"
            )
        output.parent.mkdir(parents=True, exist_ok=True)
        command = [
            sys.executable,
            "-u",
            str(SCRIPT),
            "--outer-fold",
            str(fold),
            "--method",
            method,
            "--device",
            "cuda",
            "--output-dir",
            str(output),
        ]
        print(
            f"[{task_index}/{len(tasks)}] started "
            f"{datetime.now(timezone.utc).isoformat()}: "
            f"fold={fold}, method={method}",
            flush=True,
        )
        with log_path.open("w", encoding="utf-8") as log_handle:
            result = subprocess.run(
                command,
                cwd=ROOT,
                stdout=log_handle,
                stderr=subprocess.STDOUT,
                text=True,
                check=False,
            )
        if result.returncode != 0:
            raise RuntimeError(
                f"Task failed with exit code {result.returncode}; inspect {log_path}"
            )
        if not completed(output, EXPECTED_CASES[fold]):
            raise RuntimeError(f"Task returned success but output is incomplete: {output}")
        print(
            f"[{task_index}/{len(tasks)}] completed "
            f"{datetime.now(timezone.utc).isoformat()}: "
            f"fold={fold}, method={method}",
            flush=True,
        )
    print("All remaining grouped nested OOF ablation tasks are complete.", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
