"""Tests for the shared decision pipeline and the replay metrics.

The pipeline is driven with synthetic features and probabilities and an explicit
clock, the way evaluate.py replays recorded sessions.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from evaluation.replay import _rising_edges, frame_eye_metrics
from models.eye_quality import EyeQualityResult
from pipeline import DriverMonitoringPipeline, PipelineConfig
from state_monitor import EYE_STATE_UNKNOWN, EYES_CLOSED, EYES_OPEN

NEUTRAL = np.array([0.30, 0.0, -1.0, 0.0, 0.0, 0.26, -0.96])
OPEN = EyeQualityResult(np.array([0.94, 0.03, 0.02, 0.01]))
CLOSED = EyeQualityResult(np.array([0.03, 0.94, 0.02, 0.01]))
OCCLUDED = EyeQualityResult(np.array([0.30, 0.02, 0.66, 0.02]))  # residue reads "open"


class _Available:
    is_available = True


def _calibrated(config=PipelineConfig()):
    pipeline = DriverMonitoringPipeline(eye_model=_Available(), config=config)
    t = 0.0
    for _ in range(config.calibration_frames):
        pipeline.step(True, NEUTRAL, OPEN, OPEN, now=t)
        t += 1 / 30
    return pipeline, t


def _run(pipeline, t, seconds, left, right, raw=NEUTRAL):
    result = None
    for _ in range(int(round(seconds * 30))):
        result = pipeline.step(True, raw, left, right, now=t)
        t += 1 / 30
    return result, t


def test_long_closure_alarms_and_short_closure_does_not_in_recorded_time():
    pipeline, t = _calibrated()
    result, t = _run(pipeline, t, 0.7, CLOSED, CLOSED)
    assert result.state.eye_state == EYES_OPEN  # 0.7 s < 1.2 s
    result, t = _run(pipeline, t, 1.0, OPEN, OPEN)
    result, t = _run(pipeline, t, 1.5, CLOSED, CLOSED)
    assert result.state.eye_state == EYES_CLOSED
    print("[PASS] test_long_closure_alarms_and_short_closure_does_not_in_recorded_time")


def test_closure_behind_one_covered_eye_by_method():
    closed_probability = {}
    for method in ("fusion", "drop_hidden", "average"):
        pipeline, t = _calibrated(PipelineConfig(eye_method=method))
        result, _ = _run(pipeline, t, 2.0, OCCLUDED, CLOSED)
        closed_probability[method] = result.closed_probability
        if method != "average":
            assert result.state.eye_state == EYES_CLOSED, f"{method}: {result.state.eye_state}"
    assert closed_probability["fusion"] > 0.9 and closed_probability["drop_hidden"] > 0.9
    # Averaging the covered eye's leftover "open" reading with the closed eye is a coin flip.
    assert abs(closed_probability["average"] - 0.5) < 0.05
    print("[PASS] test_closure_behind_one_covered_eye_by_method")


def test_both_eyes_covered_reports_unknown_not_open():
    pipeline, t = _calibrated()
    result, _ = _run(pipeline, t, 1.5, OCCLUDED, OCCLUDED)
    assert result.closed_probability is None
    assert result.state.eye_state == EYE_STATE_UNKNOWN
    print("[PASS] test_both_eyes_covered_reports_unknown_not_open")


def test_ear_method_ignores_classifier_and_uses_ear():
    pipeline, t = _calibrated(PipelineConfig(eye_method="ear"))
    low_ear = NEUTRAL.copy()
    low_ear[0] = 0.10
    result, _ = _run(pipeline, t, 2.0, OPEN, OPEN, raw=low_ear)
    assert result.closed_probability is None
    assert result.state.eye_state == EYES_CLOSED
    print("[PASS] test_ear_method_ignores_classifier_and_uses_ear")


def test_face_missing_timer_resets_when_the_face_returns():
    pipeline, t = _calibrated()
    for _ in range(60):  # 2 s without a face
        missing = pipeline.step(False, None, None, None, now=t).face_missing
        t += 1 / 30
    assert missing.confirmed
    pipeline.step(True, NEUTRAL, OPEN, OPEN, now=t)
    t += 1 / 30
    again = pipeline.step(False, None, None, None, now=t).face_missing
    # Before the fix, the old onset was kept and a new loss read as 2 s long at once.
    assert again.duration < 0.1 and not again.confirmed
    print("[PASS] test_face_missing_timer_resets_when_the_face_returns")


def test_rising_edges_count_separate_alarms_only():
    rows = [{"t_s": i / 30, "on": on} for i, on in enumerate([0, 1, 1, 0, 1, 1, 1, 0, 0])]
    assert _rising_edges(rows, lambda r: r["on"]) == 2
    print("[PASS] test_rising_edges_count_separate_alarms_only")


def test_frame_metrics_count_unknown_as_a_miss_and_split_by_visibility():
    def record(left_class, right_class, state, observation):
        return {"in_margin": "0", "phase": "tracking", "eye_observation": observation,
                "mesh_left_class": left_class, "mesh_right_class": right_class,
                "left_state": state, "right_state": state}

    records = (
        [record("occluded", "closed", "closed", EYES_CLOSED)] * 3
        + [record("occluded", "closed", "closed", EYE_STATE_UNKNOWN)]
        + [record("occluded", "open_visible", "open", EYES_OPEN)] * 4
        + [record("occluded", "occluded", "open", EYE_STATE_UNKNOWN)] * 2
    )
    metrics = frame_eye_metrics(records)
    covered = metrics["one_eye_covered"]
    assert covered["frames"] == 8 and covered["closed_recall"] == 0.75 and covered["false_closed_rate"] == 0.0
    assert metrics["both_hidden"]["unknown_rate"] == 1.0
    assert metrics["both_visible"]["frames"] == 0
    print("[PASS] test_frame_metrics_count_unknown_as_a_miss_and_split_by_visibility")
