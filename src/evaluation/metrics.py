"""Evaluation metrics used for every reported number. Pure numpy, no I/O."""

from __future__ import annotations

import math
from typing import Sequence

import numpy as np


def wilson_interval(successes: int, total: int, z: float = 1.96) -> tuple[float, float]:
    """Wilson score interval for a proportion. Behaves sensibly for small n and p near 0/1,
    unlike the normal approximation."""
    if total == 0:
        return (0.0, 1.0)
    p = successes / total
    denominator = 1 + z * z / total
    centre = (p + z * z / (2 * total)) / denominator
    half = z * math.sqrt(p * (1 - p) / total + z * z / (4 * total * total)) / denominator
    return (max(0.0, centre - half), min(1.0, centre + half))


def accuracy_with_ci(y_true: Sequence[int], y_pred: Sequence[int]) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    correct = int((y_true == y_pred).sum())
    low, high = wilson_interval(correct, len(y_true))
    return {"accuracy": correct / max(len(y_true), 1), "ci95": [low, high], "n": int(len(y_true))}


def per_class_metrics(y_true: Sequence[int], y_pred: Sequence[int], class_names: Sequence[str]) -> dict:
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    out = {}
    for index, name in enumerate(class_names):
        tp = int(((y_pred == index) & (y_true == index)).sum())
        fp = int(((y_pred == index) & (y_true != index)).sum())
        fn = int(((y_pred != index) & (y_true == index)).sum())
        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
        out[name] = {"precision": precision, "recall": recall, "f1": f1, "support": int((y_true == index).sum())}
    return out


def expected_calibration_error(probs: np.ndarray, y_true: Sequence[int], n_bins: int = 15) -> float:
    """Top-label ECE: bin-weighted gap between confidence and accuracy."""
    probs, y_true = np.asarray(probs), np.asarray(y_true)
    confidence = probs.max(axis=1)
    correct = (probs.argmax(axis=1) == y_true).astype(float)
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    for low, high in zip(edges[:-1], edges[1:]):
        in_bin = (confidence > low) & (confidence <= high)
        if in_bin.any():
            ece += in_bin.mean() * abs(correct[in_bin].mean() - confidence[in_bin].mean())
    return float(ece)


def negative_log_likelihood(probs: np.ndarray, y_true: Sequence[int]) -> float:
    probs, y_true = np.asarray(probs), np.asarray(y_true)
    return float(-np.mean(np.log(np.clip(probs[np.arange(len(y_true)), y_true], 1e-12, 1.0))))


def brier_score(probs: np.ndarray, y_true: Sequence[int]) -> float:
    probs, y_true = np.asarray(probs), np.asarray(y_true)
    onehot = np.eye(probs.shape[1])[y_true]
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def split_conformal_quantile(cal_probs: np.ndarray, cal_labels: Sequence[int], alpha: float) -> float:
    """q_hat for sets {c : p_c >= 1 - q_hat}, from nonconformity scores s = 1 - p_true.

    Uses the finite-sample corrected level: the ceil((n+1)(1-alpha))-th smallest score.
    (Taking the plain (1-alpha) empirical quantile undercovers.) If the calibration set is
    too small for that rank to exist, returns 1.0, i.e. every class is included.
    """
    cal_probs, cal_labels = np.asarray(cal_probs), np.asarray(cal_labels)
    scores = np.sort(1.0 - cal_probs[np.arange(len(cal_labels)), cal_labels])
    n = len(scores)
    rank = math.ceil((n + 1) * (1 - alpha))
    return 1.0 if rank > n else float(scores[rank - 1])


def conformal_coverage_and_size(probs: np.ndarray, y_true: Sequence[int], q_hat: float) -> dict:
    probs, y_true = np.asarray(probs), np.asarray(y_true)
    included = probs >= (1.0 - q_hat)
    covered = included[np.arange(len(y_true)), y_true]
    low, high = wilson_interval(int(covered.sum()), len(y_true))
    return {
        "coverage": float(covered.mean()),
        "coverage_ci95": [low, high],
        "mean_set_size": float(included.sum(axis=1).mean()),
        "empty_set_rate": float((included.sum(axis=1) == 0).mean()),
        "singleton_rate": float((included.sum(axis=1) == 1).mean()),
    }
