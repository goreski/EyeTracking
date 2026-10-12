"""Subject-level dataset splits and leakage checks.

Every dataset is described by manifest rows (dicts) with at least these columns:

    source    dataset name, e.g. "mrl", "rt_bene", "own_basler"
    subject   subject id within that source
    label     class label
    path      image/video path
    split     filled in by assign_splits()

Optional: side ("left"/"right"), frame_id, content_hash.

Splits are made per SUBJECT, never per image: images of one person are highly
correlated, so an image-level split leaks identity into the test set and inflates
every reported metric. Subjects are namespaced as "source:subject" so ids from
different datasets cannot collide.
"""

from __future__ import annotations

from collections import defaultdict
import random
from typing import Iterable, Mapping, Sequence

SPLITS = ("train", "val", "cal", "conf_cal", "test")
HOLDOUT = "holdout"  # an entire dataset reserved for cross-dataset evaluation

# val: early stopping / model selection.  cal: temperature scaling.
# conf_cal: conformal quantile. test: reported numbers only.
# cal and conf_cal are separate on purpose: fitting temperature on the same data
# used for the conformal quantile makes the calibration scores optimistic.
DEFAULT_RATIOS = {"train": 0.60, "val": 0.10, "cal": 0.10, "conf_cal": 0.10, "test": 0.10}


def subject_key(row: Mapping[str, str]) -> str:
    return f"{row['source']}:{row['subject']}"


def _allocate(count: int, ratios: Mapping[str, float]) -> dict[str, int]:
    """Subjects per split: proportional, at least one each, remainder to train."""
    if count < len(ratios):
        raise ValueError(
            f"Need at least {len(ratios)} subjects for {len(ratios)} splits, got {count}. "
            "Collect more subjects, or merge splits knowingly (e.g. cal and conf_cal) rather than sharing subjects."
        )
    total = sum(ratios.values())
    allocation = {name: max(1, int(count * ratio / total)) for name, ratio in ratios.items() if name != "train"}
    allocation["train"] = count - sum(allocation.values())
    if allocation["train"] < 1:
        raise ValueError(f"Ratios leave no subjects for train with {count} subjects.")
    return allocation


def assign_splits(
    rows: Sequence[Mapping[str, str]],
    seed: int = 0,
    ratios: Mapping[str, float] = DEFAULT_RATIOS,
    holdout_sources: Iterable[str] = (),
) -> list[dict[str, str]]:
    """Returns copies of `rows` with a 'split' column. Deterministic for a given
    seed and set of subjects, and independent of row order."""
    holdout_sources = set(holdout_sources)
    subjects = sorted({subject_key(r) for r in rows if r["source"] not in holdout_sources})
    random.Random(seed).shuffle(subjects)

    allocation = _allocate(len(subjects), ratios)
    assignment: dict[str, str] = {}
    cursor = 0
    for name in ("test", "conf_cal", "cal", "val", "train"):
        for subject in subjects[cursor:cursor + allocation[name]]:
            assignment[subject] = name
        cursor += allocation[name]

    out = []
    for row in rows:
        new = dict(row)
        new["split"] = HOLDOUT if row["source"] in holdout_sources else assignment[subject_key(row)]
        out.append(new)
    return out


# Of the subjects that are not in the test fold.
CV_RATIOS = {"train": 0.70, "val": 0.10, "cal": 0.10, "conf_cal": 0.10}


def assign_cv_splits(
    rows: Sequence[Mapping[str, str]],
    fold: int,
    n_folds: int,
    seed: int = 0,
    ratios: Mapping[str, float] = CV_RATIOS,
    holdout_sources: Iterable[str] = (),
) -> list[dict[str, str]]:
    """Subject-level k-fold cross-validation. The subjects of fold `fold` are the
    test split; the others are divided into train/val/cal/conf_cal. Across the
    n_folds folds every subject is tested exactly once, which gives one result
    per subject for paired significance tests even with a dozen subjects."""
    if not 0 <= fold < n_folds:
        raise ValueError(f"fold must be in [0, {n_folds}), got {fold}")
    holdout_sources = set(holdout_sources)
    subjects = sorted({subject_key(r) for r in rows if r["source"] not in holdout_sources})
    if len(subjects) < n_folds:
        raise ValueError(f"{n_folds} folds need at least {n_folds} subjects, got {len(subjects)}.")
    random.Random(seed).shuffle(subjects)

    test = subjects[fold::n_folds]
    rest = [s for s in subjects if s not in set(test)]
    random.Random(seed * 1009 + fold).shuffle(rest)
    allocation = _allocate(len(rest), ratios)

    assignment = {subject: "test" for subject in test}
    cursor = 0
    for name in ("conf_cal", "cal", "val", "train"):
        for subject in rest[cursor:cursor + allocation[name]]:
            assignment[subject] = name
        cursor += allocation[name]

    out = []
    for row in rows:
        new = dict(row)
        new["split"] = HOLDOUT if row["source"] in holdout_sources else assignment[subject_key(row)]
        out.append(new)
    return out


def check_leakage(rows: Sequence[Mapping[str, str]]) -> list[str]:
    """Returns human-readable problems; an empty list means no leakage was found."""
    problems = []

    splits_of_subject: dict[str, set[str]] = defaultdict(set)
    for row in rows:
        splits_of_subject[subject_key(row)].add(row["split"])
    for subject, splits in sorted(splits_of_subject.items()):
        if len(splits) > 1:
            problems.append(f"subject {subject} appears in several splits: {sorted(splits)}")

    if rows and "content_hash" in rows[0]:
        splits_of_hash: dict[str, set[str]] = defaultdict(set)
        for row in rows:
            if row.get("content_hash"):
                splits_of_hash[row["content_hash"]].add(row["split"])
        duplicated = sum(1 for splits in splits_of_hash.values() if len(splits) > 1)
        if duplicated:
            problems.append(f"{duplicated} identical images appear in more than one split")

    return problems


def split_summary(rows: Sequence[Mapping[str, str]]) -> dict[str, dict]:
    """{split: {"subjects": n, "rows": n, "labels": {label: n}}}"""
    summary: dict[str, dict] = {}
    for row in rows:
        entry = summary.setdefault(row["split"], {"subjects": set(), "rows": 0, "labels": defaultdict(int)})
        entry["subjects"].add(subject_key(row))
        entry["rows"] += 1
        entry["labels"][row["label"]] += 1
    return {
        split: {"subjects": len(e["subjects"]), "rows": e["rows"], "labels": dict(sorted(e["labels"].items()))}
        for split, e in summary.items()
    }
