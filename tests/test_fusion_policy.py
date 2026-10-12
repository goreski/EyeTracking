"""Tests for the eye-pair fusion policy, in particular the bilateral case.

When both eyes are hidden (occluded or behind sunglasses), neither eye carries
evidence about the other, so the eye state must be reported as unknown rather
than inferred circularly or silently treated as "open".
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from conformal_prediction import ConformalEyePredictor
from eye_pair_fusion import SAME_STATE_PROBABILITY, eyes_closed_probability, fuse_eye_pair, is_hidden
from models.eye_quality import EyeQualityResult
from state_monitor import EYE_STATE_UNKNOWN, EYES_CLOSED, EYES_OPEN, DriverStateMonitor

# Probability order: open_visible, closed, occluded, sunglasses
OPEN = EyeQualityResult(np.array([0.94, 0.03, 0.02, 0.01]))
CLOSED = EyeQualityResult(np.array([0.03, 0.94, 0.02, 0.01]))
OCCLUDED = EyeQualityResult(np.array([0.10, 0.05, 0.80, 0.05]))
SUNGLASSES = EyeQualityResult(np.array([0.02, 0.03, 0.00, 0.95]))


def _fuse(left, right):
    predictor = ConformalEyePredictor(alpha=0.05, default_quantile=0.88)
    return fuse_eye_pair(left, right, predictor.predict(left), predictor.predict(right))


def test_both_eyes_occluded_gives_no_estimate():
    left, right = _fuse(OCCLUDED, OCCLUDED)
    assert left is None and right is None
    assert eyes_closed_probability(left, right) is None


def test_both_eyes_behind_sunglasses_gives_no_estimate():
    left, right = _fuse(SUNGLASSES, SUNGLASSES)
    assert left is None and right is None
    assert eyes_closed_probability(left, right) is None


def test_mixed_occluded_and_sunglasses_gives_no_estimate():
    left, right = _fuse(OCCLUDED, SUNGLASSES)
    assert left is None and right is None


def test_sunglasses_counts_as_hidden_even_though_occluded_is_near_zero():
    # Before the bilateral policy, only P(occluded) was checked, so this eye's
    # renormalised 2%/3% open/closed residue was read as if it were evidence.
    assert is_hidden(SUNGLASSES)
    assert not is_hidden(OPEN)


def test_one_hidden_eye_is_inferred_from_the_visible_one():
    left, right = _fuse(OCCLUDED, CLOSED)
    assert left.inferred_from_other_eye and not right.inferred_from_other_eye
    pi = 0.03 / (0.03 + 0.94)
    expected = SAME_STATE_PROBABILITY * pi + (1 - SAME_STATE_PROBABILITY) * (1 - pi)
    assert abs(left.open_probability - expected) < 1e-9
    assert eyes_closed_probability(left, right) > 0.5


def test_missing_crop_and_hidden_eye_gives_no_estimate():
    left, right = _fuse(None, OCCLUDED)
    assert left is None and right is None


def test_missing_crop_and_visible_eye_uses_the_visible_eye_alone():
    left, right = _fuse(None, CLOSED)
    assert left is None
    assert right is not None and not right.inferred_from_other_eye
    assert eyes_closed_probability(left, right) > 0.9


def test_monitor_reports_unknown_without_evidence_and_never_assumes_open():
    monitor = DriverStateMonitor()
    assert monitor.classify_eye_state(None, None) == EYE_STATE_UNKNOWN
    assert monitor.classify_eye_state(0.9, None) == EYES_CLOSED
    assert monitor.classify_eye_state(0.1, None) == EYES_OPEN


def test_ear_fallback_still_used_when_passed():
    monitor = DriverStateMonitor()
    assert monitor.classify_eye_state(None, 0.10) == EYES_CLOSED
    assert monitor.classify_eye_state(None, 0.30) == EYES_OPEN


def test_unknown_eye_state_is_debounced_and_confirmed_after_its_duration():
    monitor = DriverStateMonitor(eye_unknown_duration=0.0)
    result = monitor.update(0.0, 0.0, eyes_closed_probability=None, avg_ear=None)
    assert result.eye_state == EYE_STATE_UNKNOWN and result.eye_confirmed

    monitor = DriverStateMonitor(eye_unknown_duration=60.0)
    result = monitor.update(0.0, 0.0, eyes_closed_probability=None, avg_ear=None)
    assert result.eye_state == EYES_OPEN and not result.eye_confirmed  # not yet confirmed
