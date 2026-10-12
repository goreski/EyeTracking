"""Create a reproducible dataset split from collected eye patches.

Two modes:

  Subject-level (use this for every reported number):
      python prepare_dataset.py --manifest data/sessions/*/session_*/extracted/patches.csv
                                --folds 5 --fold 0 --output data/eye_quality_cv/fold_0
  reads crop manifests (from extract_session.py) that name the subject of every
  crop, and splits by subject: fold `fold` is the test split, the remaining
  subjects become train/val/cal/conf_cal (evaluation.splits.assign_cv_splits).
  Without --folds it makes a single subject-level split (assign_splits).

  Image-level (legacy, --source): class folders without subject ids, split per
  image into train/val/test. Images of one person land on both sides, so its
  numbers are optimistic and must not be reported as subject-independent.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import csv
import glob
import json
from pathlib import Path
import random
import shutil
import sys
from typing import Literal

from labels import CLASS_NAMES

SRC_DIRECTORY = Path(__file__).resolve().parents[1]
if str(SRC_DIRECTORY) not in sys.path:
    sys.path.insert(0, str(SRC_DIRECTORY))

from evaluation.splits import assign_cv_splits, assign_splits, check_leakage, split_summary


IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".bmp"}
ManifestColumn = Literal["source", "split", "class", "destination"]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=Path("data") / "eye_quality")
    parser.add_argument(
        "--manifest",
        nargs="+",
        default=None,
        help="Crop manifests (patches.csv; globs allowed). Switches to the subject-level split.",
    )
    parser.add_argument("--folds", type=int, default=None, help="Subject-level k-fold cross-validation.")
    parser.add_argument("--fold", type=int, default=0)
    parser.add_argument(
        "--frame-stride",
        type=int,
        default=5,
        help="Keep every n-th frame per subject, session, segment and eye; adjacent frames are near-duplicates.",
    )
    parser.add_argument(
        "--keep-blink-suspects",
        action="store_true",
        help="Keep crops labelled open whose EAR suggests a blink (dropped by default as likely label noise).",
    )
    parser.add_argument("--output", type=Path, default=Path("data") / "eye_quality_split")
    parser.add_argument("--train-ratio", type=float, default=0.70)
    parser.add_argument("--val-ratio", type=float, default=0.15)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--overwrite",
        action="store_true",
        help="Replace a non-empty --output without prompting.",
    )
    return parser.parse_args()


def confirm_overwrite(output: Path) -> bool:
    """Interactively asks whether to replace a non-empty output directory.

    Treats no stdin (EOF) or Ctrl+C the same as answering "no", rather than
    crashing with a traceback when run from a non-interactive context.
    """
    try:
        response = input(f"Output directory is not empty: {output}\nOverwrite it? [y/N]: ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return False

    return response in ("y", "yes")


def validate_ratios(train_ratio: float, val_ratio: float) -> None:
    if not 0 < train_ratio < 1 or not 0 < val_ratio < 1 or train_ratio + val_ratio >= 1:
        raise ValueError("train-ratio and val-ratio must be between 0 and 1 and sum to less than 1.")


def image_paths(class_directory: Path) -> list[Path]:
    return sorted(path for path in class_directory.iterdir() if path.suffix.lower() in IMAGE_SUFFIXES)


def split_paths(paths: list[Path], train_ratio: float, val_ratio: float) -> dict[str, list[Path]]:
    train_end = round(len(paths) * train_ratio)
    val_end = train_end + round(len(paths) * val_ratio)
    return {
        "train": paths[:train_end],
        "val": paths[train_end:val_end],
        "test": paths[val_end:],
    }


def prepare_dataset(
    source: Path, output: Path, train_ratio: float, val_ratio: float, seed: int, overwrite: bool = False
) -> None:
    validate_ratios(train_ratio, val_ratio)
    if not source.is_dir():
        raise FileNotFoundError(f"Source dataset directory does not exist: {source}")

    if output.exists() and any(output.iterdir()):
        if not overwrite and not confirm_overwrite(output):
            raise FileExistsError(
                f"Output directory is not empty: {output}. Choose a new output path, "
                "or re-run with --overwrite / confirm the prompt to replace it."
            )
        # Clear it fully rather than copying over the top of it -- a stale
        # split with a different class balance could otherwise leave old
        # files behind that don't belong to this run.
        shutil.rmtree(output)

    output.mkdir(parents=True, exist_ok=True)
    rng = random.Random(seed)
    manifest_rows: list[dict[ManifestColumn, str]] = []

    for class_name in CLASS_NAMES:
        source_class_directory = source / class_name
        if not source_class_directory.is_dir():
            raise FileNotFoundError(f"Missing class directory: {source_class_directory}")

        paths = image_paths(source_class_directory)
        if not paths:
            raise ValueError(f"No images found in: {source_class_directory}")

        rng.shuffle(paths)
        splits = split_paths(paths, train_ratio, val_ratio)
        print(
            f"[INFO] {class_name}: "
            + ", ".join(f"{split}={len(items)}" for split, items in splits.items())
        )

        for split_name, split_items in splits.items():
            destination_directory = output / split_name / class_name
            destination_directory.mkdir(parents=True, exist_ok=True)
            for index, source_path in enumerate(split_items):
                destination_name = f"{index:06d}_{source_path.name}"
                destination_path = destination_directory / destination_name
                shutil.copy2(source_path, destination_path)
                manifest_rows.append(
                    {
                        "source": str(source_path),
                        "split": split_name,
                        "class": class_name,
                        "destination": str(destination_path),
                    }
                )

    manifest_path = output / "split_manifest.csv"
    with manifest_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=("source", "split", "class", "destination"))
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"[SUCCESS] Dataset split written to: {output.resolve()}")
    print("[WARNING] This is an image-level split. For final evaluation, split entire drivers/sessions before collection.")


def load_manifests(patterns: list[str]) -> list[dict[str, str]]:
    """Rows of all crop manifests, with `path` made absolute."""
    rows = []
    files = sorted({Path(match) for pattern in patterns for match in glob.glob(pattern)} | {
        Path(pattern) for pattern in patterns if Path(pattern).is_file()
    })
    if not files:
        raise FileNotFoundError(f"No manifest matched: {patterns}")
    for manifest in files:
        with manifest.open(newline="", encoding="utf-8") as handle:
            for row in csv.DictReader(handle):
                row["path"] = str((manifest.parent / row["path"]).resolve())
                rows.append(row)
    print(f"[INFO] {len(rows)} crops from {len(files)} manifest(s)")
    return rows


def select_rows(rows: list[dict[str, str]], frame_stride: int, keep_blink_suspects: bool) -> list[dict[str, str]]:
    """Crops usable as classifier ground truth, thinned to every n-th frame."""
    usable = [
        row for row in rows
        if row["label"] in CLASS_NAMES
        and row.get("in_margin", "0") == "0"
        and (keep_blink_suspects or row.get("blink_suspect", "0") == "0" or row["label"] != "open_visible")
    ]
    groups: dict[tuple, list[dict[str, str]]] = defaultdict(list)
    for row in usable:
        groups[(row["source"], row["subject"], row.get("session", ""), row.get("segment_index", ""), row.get("eye", ""))].append(row)
    selected = []
    for group in groups.values():
        group.sort(key=lambda r: int(r.get("frame_id") or 0))
        selected += group[::frame_stride]
    print(f"[INFO] {len(usable)} usable crops, {len(selected)} after keeping every {frame_stride}th frame")
    return selected


def prepare_subject_level(arguments: argparse.Namespace) -> None:
    rows = select_rows(load_manifests(arguments.manifest), arguments.frame_stride, arguments.keep_blink_suspects)
    if arguments.folds:
        rows = assign_cv_splits(rows, fold=arguments.fold, n_folds=arguments.folds, seed=arguments.seed)
    else:
        rows = assign_splits(rows, seed=arguments.seed)

    problems = check_leakage(rows)
    if problems:
        raise SystemExit("Leakage found, refusing to write the split:\n  " + "\n  ".join(problems))

    output = arguments.output
    if output.exists() and any(output.iterdir()):
        if not arguments.overwrite and not confirm_overwrite(output):
            raise FileExistsError(f"Output directory is not empty: {output}")
        shutil.rmtree(output)

    for row in rows:
        source = Path(row["path"])
        directory = output / row["split"] / row["label"]
        directory.mkdir(parents=True, exist_ok=True)
        destination = directory / f"{row['source']}_{row['subject']}_{row.get('session', '')}_{source.name}"
        shutil.copy2(source, destination)
        row["destination"] = str(destination)

    # Class folders must exist in every split even when a class is absent there.
    for split in {row["split"] for row in rows}:
        for class_name in CLASS_NAMES:
            (output / split / class_name).mkdir(parents=True, exist_ok=True)

    columns = list(dict.fromkeys(key for row in rows for key in row))
    with (output / "split_manifest.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)

    summary = split_summary(rows)
    (output / "split_summary.json").write_text(
        json.dumps({"seed": arguments.seed, "folds": arguments.folds, "fold": arguments.fold,
                    "frame_stride": arguments.frame_stride, "splits": summary}, indent=2),
        encoding="utf-8",
    )
    for split, entry in sorted(summary.items()):
        print(f"[INFO] {split:9s} subjects={entry['subjects']:3d} crops={entry['rows']:6d} {entry['labels']}")
    print(f"[SUCCESS] Subject-level split written to: {output.resolve()}")


if __name__ == "__main__":
    arguments = parse_arguments()
    if arguments.manifest:
        prepare_subject_level(arguments)
        raise SystemExit(0)
    prepare_dataset(
        source=arguments.source,
        output=arguments.output,
        train_ratio=arguments.train_ratio,
        val_ratio=arguments.val_ratio,
        seed=arguments.seed,
        overwrite=arguments.overwrite,
    )
