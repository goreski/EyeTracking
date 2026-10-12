"""Tests for the split policy, metrics, and provenance used by evaluate.py."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluation.metrics import (
    accuracy_with_ci,
    brier_score,
    conformal_coverage_and_size,
    expected_calibration_error,
    per_class_metrics,
    split_conformal_quantile,
    wilson_interval,
)
from evaluation.provenance import collect_provenance
from evaluation.splits import DEFAULT_RATIOS, HOLDOUT, assign_splits, check_leakage, split_summary


def _rows(sources_and_subjects, images_per_subject=4):
    rows = []
    for source, subjects in sources_and_subjects.items():
        for subject in range(subjects):
            for i in range(images_per_subject):
                rows.append({"source": source, "subject": str(subject), "label": "open_visible",
                             "path": f"{source}/{subject}/{i}.jpg"})
    return rows


# ----------------------------------------------------------------------- splits


def test_splits_are_per_subject_and_non_empty():
    rows = assign_splits(_rows({"a": 30}), seed=1)
    assert check_leakage(rows) == []
    summary = split_summary(rows)
    assert set(summary) == set(DEFAULT_RATIOS)
    assert all(entry["subjects"] >= 1 for entry in summary.values())
    assert sum(entry["subjects"] for entry in summary.values()) == 30
    print("[PASS] test_splits_are_per_subject_and_non_empty")


def test_splits_are_deterministic_and_independent_of_row_order():
    rows = _rows({"a": 20, "b": 15})
    first = assign_splits(rows, seed=7)
    shuffled = list(reversed(rows))
    second = assign_splits(shuffled, seed=7)
    key = lambda r: (r["source"], r["subject"], r["path"])
    assert {key(r): r["split"] for r in first} == {key(r): r["split"] for r in second}
    other_seed = assign_splits(rows, seed=8)
    assert {key(r): r["split"] for r in first} != {key(r): r["split"] for r in other_seed}
    print("[PASS] test_splits_are_deterministic_and_independent_of_row_order")


def test_subject_ids_from_different_sources_do_not_collide():
    rows = assign_splits(_rows({"a": 10, "b": 10}), seed=2)
    by_subject = {}
    for row in rows:
        by_subject.setdefault((row["source"], row["subject"]), set()).add(row["split"])
    assert all(len(s) == 1 for s in by_subject.values())
    assert len(by_subject) == 20  # "a:3" and "b:3" are different people
    print("[PASS] test_subject_ids_from_different_sources_do_not_collide")


def test_holdout_source_is_reserved_whole():
    rows = assign_splits(_rows({"a": 20, "b": 8}), seed=3, holdout_sources={"b"})
    assert {r["split"] for r in rows if r["source"] == "b"} == {HOLDOUT}
    assert HOLDOUT not in {r["split"] for r in rows if r["source"] == "a"}
    print("[PASS] test_holdout_source_is_reserved_whole")


def test_leakage_check_catches_a_subject_in_two_splits():
    rows = assign_splits(_rows({"a": 20}), seed=4)
    victim = rows[0]
    other_split = next(r["split"] for r in rows if r["split"] != victim["split"])
    rows.append({**victim, "path": "extra.jpg", "split": other_split})
    problems = check_leakage(rows)
    assert len(problems) == 1 and "a:" in problems[0]
    print("[PASS] test_leakage_check_catches_a_subject_in_two_splits")


def test_leakage_check_catches_duplicate_images():
    rows = assign_splits(_rows({"a": 20}), seed=5)
    for i, row in enumerate(rows):
        row["content_hash"] = f"h{i}"
    a = next(r for r in rows if r["split"] == "train")
    b = next(r for r in rows if r["split"] == "test")
    b["content_hash"] = a["content_hash"]
    assert any("identical images" in p for p in check_leakage(rows))
    print("[PASS] test_leakage_check_catches_duplicate_images")


def test_too_few_subjects_is_an_error_not_a_silent_share():
    try:
        assign_splits(_rows({"a": 3}), seed=0)
    except ValueError as error:
        assert "at least" in str(error)
    else:
        raise AssertionError("3 subjects cannot fill 5 disjoint splits; this must raise")
    print("[PASS] test_too_few_subjects_is_an_error_not_a_silent_share")


# ---------------------------------------------------------------------- metrics


def test_wilson_interval_known_values():
    low, high = wilson_interval(70, 78)  # 89.7% accuracy on n=78
    assert abs(low - 0.810) < 0.002 and abs(high - 0.947) < 0.002
    assert wilson_interval(0, 0) == (0.0, 1.0)
    low, high = wilson_interval(10, 10)
    # For an all-correct sample the Wilson bounds are exactly n / (n + z^2) and 1.
    assert abs(low - 10 / (10 + 1.96 ** 2)) < 1e-9 and abs(high - 1.0) < 1e-9  # not "certain" at n=10
    print("[PASS] test_wilson_interval_known_values")


def test_per_class_metrics_and_accuracy():
    y_true = [0, 0, 1, 1, 1, 2]
    y_pred = [0, 1, 1, 1, 0, 2]
    m = per_class_metrics(y_true, y_pred, ["a", "b", "c"])
    assert m["a"]["precision"] == 0.5 and m["a"]["recall"] == 0.5
    assert abs(m["b"]["precision"] - 2 / 3) < 1e-9 and abs(m["b"]["recall"] - 2 / 3) < 1e-9
    assert m["c"]["f1"] == 1.0 and m["c"]["support"] == 1
    assert accuracy_with_ci(y_true, y_pred)["accuracy"] == 4 / 6
    print("[PASS] test_per_class_metrics_and_accuracy")


def test_ece_is_near_zero_when_calibrated_and_large_when_overconfident():
    rng = np.random.default_rng(0)
    logits = rng.normal(0, 1.5, size=(20_000, 4))
    probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
    labels = np.array([rng.choice(4, p=p) for p in probs])  # drawn from the model => calibrated
    assert expected_calibration_error(probs, labels) < 0.02
    sharpened = probs ** 4
    sharpened /= sharpened.sum(axis=1, keepdims=True)  # same ranking, overconfident
    assert expected_calibration_error(sharpened, labels) > 0.05
    assert brier_score(probs, labels) < brier_score(sharpened, labels)
    print("[PASS] test_ece_is_near_zero_when_calibrated_and_large_when_overconfident")


def test_split_conformal_quantile_gives_finite_sample_coverage():
    """The rank ceil((n+1)(1-alpha)) is the classic off-by-one; a plain empirical quantile undercovers.
    Average coverage over many independent calibration/test draws must be >= 1 - alpha."""
    rng = np.random.default_rng(3)

    def draw(n):
        logits = rng.normal(0, 2.0, size=(n, 4))
        probs = np.exp(logits) / np.exp(logits).sum(axis=1, keepdims=True)
        cumulative = probs.cumsum(axis=1)
        labels = (rng.random((n, 1)) > cumulative).sum(axis=1).clip(0, 3)
        return probs, labels

    alpha, n_cal = 0.10, 50
    covered_correct, covered_naive = [], []
    for _ in range(600):
        cal_probs, cal_labels = draw(n_cal)
        test_probs, test_labels = draw(200)
        q = split_conformal_quantile(cal_probs, cal_labels, alpha)
        naive = float(np.quantile(1.0 - cal_probs[np.arange(n_cal), cal_labels], 1 - alpha))
        covered_correct.append(conformal_coverage_and_size(test_probs, test_labels, q)["coverage"])
        covered_naive.append(conformal_coverage_and_size(test_probs, test_labels, naive)["coverage"])
    assert np.mean(covered_correct) >= 1 - alpha - 0.005, np.mean(covered_correct)
    assert np.mean(covered_correct) <= 1 - alpha + 1 / (n_cal + 1) + 0.02  # and not wildly conservative
    print(f"[PASS] test_split_conformal_quantile_gives_finite_sample_coverage "
          f"(corrected {np.mean(covered_correct):.3f}, naive quantile {np.mean(covered_naive):.3f})")


def test_conformal_quantile_with_tiny_calibration_set_includes_everything():
    probs = np.array([[0.7, 0.1, 0.1, 0.1]] * 5)
    q = split_conformal_quantile(probs, [0] * 5, alpha=0.05)  # rank 6 > n=5: no guarantee is possible
    assert q == 1.0
    assert conformal_coverage_and_size(probs, [0] * 5, q)["mean_set_size"] == 4.0
    print("[PASS] test_conformal_quantile_with_tiny_calibration_set_includes_everything")


# ------------------------------------------------------------------- provenance


def test_provenance_records_the_essentials():
    p = collect_provenance(PROJECT_ROOT, seed=42, files={"self": Path(__file__), "missing": PROJECT_ROOT / "nope.bin"})
    assert p["seed"] == 42 and p["python"] and p["timestamp_utc"]
    assert p["git_commit"] is None or len(p["git_commit"]) == 40
    assert isinstance(p["git_dirty"], (bool, type(None)))
    assert len(p["file_sha256"]["self"]) == 64 and p["file_sha256"]["missing"] is None
    assert "numpy" in p["packages"]
    print("[PASS] test_provenance_records_the_essentials")


if __name__ == "__main__":
    test_splits_are_per_subject_and_non_empty()
    test_splits_are_deterministic_and_independent_of_row_order()
    test_subject_ids_from_different_sources_do_not_collide()
    test_holdout_source_is_reserved_whole()
    test_leakage_check_catches_a_subject_in_two_splits()
    test_leakage_check_catches_duplicate_images()
    test_too_few_subjects_is_an_error_not_a_silent_share()
    test_wilson_interval_known_values()
    test_per_class_metrics_and_accuracy()
    test_ece_is_near_zero_when_calibrated_and_large_when_overconfident()
    test_split_conformal_quantile_gives_finite_sample_coverage()
    test_conformal_quantile_with_tiny_calibration_set_includes_everything()
    test_provenance_records_the_essentials()
    print("\n[ALL EVALUATION TESTS PASSED]")


def test_cv_folds_test_every_subject_exactly_once_without_leakage():
    from evaluation.splits import assign_cv_splits

    rows = _rows({"own": 13})
    tested = []
    for fold in range(5):
        assigned = assign_cv_splits(rows, fold=fold, n_folds=5, seed=3)
        assert check_leakage(assigned) == []
        summary = split_summary(assigned)
        assert set(summary) == {"train", "val", "cal", "conf_cal", "test"}
        tested += sorted({r["subject"] for r in assigned if r["split"] == "test"})
    assert sorted(tested) == sorted(str(s) for s in range(13))
    again = assign_cv_splits(list(reversed(rows)), fold=2, n_folds=5, seed=3)
    first = assign_cv_splits(rows, fold=2, n_folds=5, seed=3)
    key = lambda r: r["path"]
    assert {key(r): r["split"] for r in first} == {key(r): r["split"] for r in again}
    print("[PASS] test_cv_folds_test_every_subject_exactly_once_without_leakage")
