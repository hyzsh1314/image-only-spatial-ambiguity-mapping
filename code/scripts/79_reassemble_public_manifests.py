#!/usr/bin/env python3
"""Reassemble text fragments of large frozen CSV manifests.

The public release keeps a small number of large manifests as ``.csv.part-###``
files so that each artifact remains compatible with file-level upload limits.
This script restores the original byte-identical CSV files in place.
"""

from __future__ import annotations

import argparse
import re
from collections import defaultdict
from pathlib import Path


PART_PATTERN = re.compile(r"^(?P<name>.+\.csv)\.part-(?P<index>\d{3})$")


def reassemble(directory: Path, overwrite: bool) -> None:
    groups: dict[str, list[tuple[int, Path]]] = defaultdict(list)
    for part in directory.glob("*.csv.part-*"):
        match = PART_PATTERN.match(part.name)
        if match:
            groups[match.group("name")].append((int(match.group("index")), part))

    if not groups:
        raise FileNotFoundError(f"No CSV fragments found in {directory}")

    for output_name, indexed_parts in sorted(groups.items()):
        indexed_parts.sort()
        expected = list(range(1, len(indexed_parts) + 1))
        observed = [index for index, _ in indexed_parts]
        if observed != expected:
            raise ValueError(
                f"Fragment numbering for {output_name} is incomplete: {observed}"
            )

        output_path = directory / output_name
        if output_path.exists() and not overwrite:
            print(f"Skipping existing file: {output_path}")
            continue
        with output_path.open("wb") as destination:
            for _, part in indexed_parts:
                destination.write(part.read_bytes())
        print(f"Reassembled {output_path.name} from {len(indexed_parts)} fragments")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--directory",
        type=Path,
        default=Path(__file__).resolve().parents[2] / "frozen_manifests",
        help="Root directory containing the frozen-manifest subdirectories.",
    )
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace CSV files that already exist.",
    )
    args = parser.parse_args()
    for subdirectory in (args.directory / "four_way", args.directory / "grouped_nested_oof"):
        reassemble(subdirectory, overwrite=args.overwrite)


if __name__ == "__main__":
    main()
