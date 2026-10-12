"""Conformal prediction sets for driver ocular states.

Replaces point predictions with sets C(x) = {c : p_c >= 1 - q_hat} that flag
ambiguity when more than one class stays plausible.

The marginal coverage guarantee P(y in C(x)) >= 1 - alpha holds ONLY when q_hat is
the split-conformal quantile of nonconformity scores (1 - p_true) computed on a
held-out calibration set that is exchangeable with deployment data. A q_hat that
was not calibrated that way (the default below) carries no guarantee.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import numpy as np

from models.eye_quality import CLASS_NAMES, EyeQualityResult


@dataclass(frozen=True)
class ConformalPredictionResult:
    """Conformal prediction set and ambiguity metrics for one eye patch."""
    prediction_set: tuple[str, ...]
    set_size: int
    is_singleton: bool
    is_ambiguous: bool
    is_empty: bool
    coverage_level: float        # 1 - alpha (e.g., 0.95)
    nonconformity_threshold: float
    confidence_margin: float     # Difference between top and second class probability


class ConformalEyePredictor:
    """
    Conformal prediction sets for multi-class ocular states, with an optional
    online adjustment of the threshold (ACI, Gibbs & Candes 2021).

    `default_quantile` is an uncalibrated placeholder until `conformal_quantile`
    is loaded from a calibration file produced on held-out data.
    """

    def __init__(
        self,
        alpha: float = 0.05,
        default_quantile: float = 0.88,
        gamma: float = 0.005,
        calibration_path: Path | None = None,
    ):
        """
        Args:
            alpha: Significance level (error rate). 1 - alpha is target coverage (e.g. 0.95).
            default_quantile: Default non-conformity threshold quantile if not calibrated.
            gamma: Adaptive learning rate for online quantile updates.
            calibration_path: Path to conformal calibration JSON if available.
        """
        self.alpha = float(alpha)
        self.target_coverage = 1.0 - self.alpha
        self.gamma = float(gamma)
        self.q_hat = float(default_quantile)
        self.calibration_path = calibration_path

        if self.calibration_path and self.calibration_path.is_file():
            self._load_calibration()

    def _load_calibration(self) -> None:
        try:
            data = json.loads(self.calibration_path.read_text(encoding="utf-8"))
            if "conformal_quantile" in data:
                self.q_hat = float(data["conformal_quantile"])
            if "alpha" in data:
                self.alpha = float(data["alpha"])
                self.target_coverage = 1.0 - self.alpha
        except Exception:
            pass

    def predict(self, eye_quality: EyeQualityResult | None) -> ConformalPredictionResult | None:
        """
        Generates a conformal prediction set for an eye quality result.
        Returns None if eye quality is unavailable.
        """
        if eye_quality is None or eye_quality.probabilities is None:
            return None

        probs = eye_quality.probabilities
        # Non-conformity score: s_i = 1 - p_i
        # Inclusion criterion: s_i <= q_hat  <=>  p_i >= 1 - q_hat
        threshold = max(0.0, 1.0 - self.q_hat)

        # No fallback: an empty set is a legitimate outcome (no class plausible at
        # this coverage level) and must not be padded, or the coverage statement
        # would no longer describe the sets that are actually returned.
        included_indices = [i for i, p in enumerate(probs) if p >= threshold]

        included_classes = tuple(CLASS_NAMES[i] for i in included_indices)
        set_size = len(included_classes)

        # Confidence margin (p_top - p_runner_up)
        sorted_probs = np.sort(probs)[::-1]
        margin = float(sorted_probs[0] - (sorted_probs[1] if len(sorted_probs) > 1 else 0.0))

        return ConformalPredictionResult(
            prediction_set=included_classes,
            set_size=set_size,
            is_singleton=(set_size == 1),
            is_ambiguous=(set_size > 1),
            is_empty=(set_size == 0),
            coverage_level=self.target_coverage,
            nonconformity_threshold=self.q_hat,
            confidence_margin=margin,
        )

    def adapt_online(self, was_covered: bool) -> None:
        """
        One ACI step; requires the true label of the frame, so it is only usable
        offline or with delayed ground truth.

        A set contains class c when p_c >= 1 - q_hat, so a LARGER q_hat gives
        LARGER sets. A miss must therefore raise q_hat and a hit lower it slightly:
            q_{t+1} = q_t + gamma * (err_t - alpha),   err_t = 1 if label not in set
        The equilibrium is stable: its long-run miss rate converges to alpha.
        (The opposite sign is a positive-feedback loop that runs to the clip bounds.)
        """
        err_t = 0.0 if was_covered else 1.0
        self.q_hat = float(np.clip(self.q_hat + self.gamma * (err_t - self.alpha), 0.1, 0.99))
