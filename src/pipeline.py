"""Driver-monitoring decision pipeline, separate from camera capture and drawing.

The live app (camera_stream.py) and the offline evaluation (evaluate.py, which
replays recorded sessions) both run this code, so every reported number comes
from the same logic as the running system. Baselines and ablations are chosen
with PipelineConfig instead of separate code paths.

A frame goes through three stages:
    perceive  MediaPipe landmarks -> raw features + both eye crops
    classify  eye-quality CNN on both crops
    step      conformal sets, eye-pair fusion, calibration/baseline, vMF zones,
              debounced monitors
`process` runs all three on a camera frame. Offline replay caches the output of
`perceive`, so it can call `classify` and `step` directly with recorded timestamps.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import time
from typing import Any

import numpy as np

from conformal_prediction import ConformalEyePredictor, ConformalPredictionResult
from detector import LEFT_EYE_INDICES, RIGHT_EYE_INDICES, DriverFaceDetector, crop_eye_region
from eye_pair_fusion import (
    FusedEyeEstimate,
    average_eye_pair,
    drop_hidden_eye_pair,
    eyes_closed_probability,
    fuse_eye_pair,
)
from metrics import EAR_INDEX, FORWARD_X_INDEX, FORWARD_Y_INDEX, GazeCalibrator, extract_raw_features
from models.eye_quality import EyeQualityModel, EyeQualityResult
from spherical_gaze import SphericalAttentionEstimator, SphericalAttentionResult
from state_monitor import DriverStateMonitor, DriverStateResult, SingleStateResult

# fusion       Bayesian eye-pair fusion (the proposed method)
# drop_hidden  CNN, a hidden eye is dropped instead of inferred
# average      CNN, both eyes' own readings averaged, no occlusion handling
# ear          geometric EAR threshold, no classifier
EYE_METHODS = ("fusion", "drop_hidden", "average", "ear")
CONFORMAL_CALIBRATION_FILE = "conformal_calibration.json"
HEAD_METHODS = ("vmf", "thresholds")


@dataclass(frozen=True)
class PipelineConfig:
    eye_method: str = "fusion"
    # Fusion only: whether a conformal set that can't rule out occlusion also
    # marks an eye unreliable (second condition of the reliability rule).
    conformal_reliability: bool = True
    # Fusion only: binocular agreement prior rho; None = the fitted or assumed
    # value of eye_pair_fusion (set explicitly for the sensitivity analysis).
    same_state_probability: float | None = None
    head_method: str = "vmf"
    adapt_baseline: bool = True
    calibration_frames: int = 90  # ~3 s at 30 FPS
    # Head-direction thresholds: the fallback classifier when head_method is
    # "thresholds", and the neutral gate for baseline adaptation in both modes.
    # sideways widened from 0.08, upward from -0.12: smaller values tripped on
    # ordinary head movement in live use.
    sideways_threshold: float = 0.20
    downward_threshold: float = 0.12
    upward_threshold: float = -0.32

    def __post_init__(self):
        if self.eye_method not in EYE_METHODS:
            raise ValueError(f"eye_method must be one of {EYE_METHODS}, got {self.eye_method!r}")
        if self.head_method not in HEAD_METHODS:
            raise ValueError(f"head_method must be one of {HEAD_METHODS}, got {self.head_method!r}")


@dataclass
class Perception:
    """What MediaPipe gives for one frame. raw_features is None without a face
    or when feature extraction fails; crops are None when degenerate."""

    face_found: bool
    landmarks_result: Any = None
    raw_features: np.ndarray | None = None
    left_crop: np.ndarray | None = None
    right_crop: np.ndarray | None = None
    left_points: np.ndarray | None = None
    right_points: np.ndarray | None = None


@dataclass
class FrameResult:
    # "no_face" | "no_features" | "calibrating" | "tracking"
    phase: str
    perception: Perception | None = None
    left_quality: EyeQualityResult | None = None
    right_quality: EyeQualityResult | None = None
    left_conformal: ConformalPredictionResult | None = None
    right_conformal: ConformalPredictionResult | None = None
    left_fused: FusedEyeEstimate | None = None
    right_fused: FusedEyeEstimate | None = None
    closed_probability: float | None = None
    avg_ear: float | None = None
    horizontal_deviation: float | None = None
    vertical_deviation: float | None = None
    gaze_vector: np.ndarray | None = None
    attention: SphericalAttentionResult | None = None
    state: DriverStateResult | None = None
    face_missing: SingleStateResult | None = None
    calibration_remaining: int | None = None
    timings_ms: dict[str, float] = field(default_factory=dict)


class DriverMonitoringPipeline:
    def __init__(
        self,
        eye_model: EyeQualityModel | None,
        config: PipelineConfig = PipelineConfig(),
        detector: DriverFaceDetector | None = None,
        calibrator: GazeCalibrator | None = None,
        spherical_estimator: SphericalAttentionEstimator | None = None,
        conformal_predictor: ConformalEyePredictor | None = None,
        state_monitor: DriverStateMonitor | None = None,
    ):
        self.config = config
        self.eye_model = eye_model
        self._detector = detector
        self.calibrator = calibrator or GazeCalibrator()
        self.spherical_estimator = spherical_estimator or SphericalAttentionEstimator()
        # The calibrated threshold is written next to the model by
        # `evaluate.py eye --write-conformal`; until then the uncalibrated default is used.
        model_path = getattr(eye_model, "model_path", None)
        self.conformal_predictor = conformal_predictor or ConformalEyePredictor(
            alpha=0.05,
            calibration_path=Path(model_path).parent / CONFORMAL_CALIBRATION_FILE if model_path else None,
        )
        self.state_monitor = state_monitor or DriverStateMonitor(
            sideways_threshold=config.sideways_threshold,
            downward_threshold=config.downward_threshold,
            upward_threshold=config.upward_threshold,
        )
        self.calibration_buffer: list[np.ndarray] = []

    @property
    def detector(self) -> DriverFaceDetector:
        # Created on first use, so offline replay from cached features never loads MediaPipe.
        if self._detector is None:
            self._detector = DriverFaceDetector()
        return self._detector

    @property
    def uses_classifier(self) -> bool:
        return (
            self.config.eye_method != "ear"
            and self.eye_model is not None
            and self.eye_model.is_available
        )

    def reset_calibration(self) -> None:
        self.calibration_buffer.clear()
        self.calibrator.reset()
        self.state_monitor.reset()

    # ------------------------------------------------------------------ stages

    def perceive(self, frame: np.ndarray) -> Perception:
        """Landmarks, raw features and eye crops. `frame` is BGR, already mirrored."""
        results = self.detector.find_face_landmarks(frame)
        if not results.multi_face_landmarks:
            return Perception(face_found=False, landmarks_result=results)

        # Crop before anything is drawn on the frame, so crops stay clean.
        landmarks = results.multi_face_landmarks[0].landmark
        left_crop, left_points = crop_eye_region(frame, landmarks, LEFT_EYE_INDICES)
        right_crop, right_points = crop_eye_region(frame, landmarks, RIGHT_EYE_INDICES)
        height, width = frame.shape[:2]
        return Perception(
            face_found=True,
            landmarks_result=results,
            raw_features=extract_raw_features(results.multi_face_landmarks, width, height),
            left_crop=left_crop,
            right_crop=right_crop,
            left_points=left_points,
            right_points=right_points,
        )

    def classify(self, left_crop, right_crop) -> tuple[EyeQualityResult | None, EyeQualityResult | None]:
        if not self.uses_classifier:
            return None, None
        return self.eye_model.predict(left_crop), self.eye_model.predict(right_crop)

    def step(
        self,
        face_found: bool,
        raw_features: np.ndarray | None,
        left_quality: EyeQualityResult | None,
        right_quality: EyeQualityResult | None,
        now: float | None = None,
    ) -> FrameResult:
        """Everything after perception and classification, for one frame."""
        if not face_found:
            return FrameResult(phase="no_face", face_missing=self.state_monitor.update_face_missing(now))
        self.state_monitor.mark_face_detected()

        started = time.perf_counter()
        result = FrameResult(phase="tracking", left_quality=left_quality, right_quality=right_quality)
        self._fuse_eyes(result)
        result.timings_ms["conformal_fusion"] = (time.perf_counter() - started) * 1000.0

        if raw_features is None:
            result.phase = "no_features"
            return result

        if not self.calibrator.is_calibrated:
            self.calibration_buffer.append(raw_features)
            result.phase = "calibrating"
            result.calibration_remaining = self.config.calibration_frames - len(self.calibration_buffer)
            if len(self.calibration_buffer) >= self.config.calibration_frames:
                self.calibrator.calibrate(self.calibration_buffer)
                self.calibration_buffer.clear()
            return result

        started = time.perf_counter()
        self._track(result, raw_features, now)
        result.timings_ms["head_monitor"] = (time.perf_counter() - started) * 1000.0
        return result

    def process(self, frame: np.ndarray, now: float | None = None) -> FrameResult:
        """All stages on one live frame (BGR, already mirrored)."""
        started = time.perf_counter()
        perception = self.perceive(frame)
        perceived = time.perf_counter()
        left_quality, right_quality = (
            self.classify(perception.left_crop, perception.right_crop) if perception.face_found else (None, None)
        )
        classified = time.perf_counter()

        result = self.step(perception.face_found, perception.raw_features, left_quality, right_quality, now)
        result.perception = perception
        result.timings_ms["landmarks"] = (perceived - started) * 1000.0
        result.timings_ms["classifier"] = (classified - perceived) * 1000.0
        result.timings_ms["total"] = (time.perf_counter() - started) * 1000.0
        return result

    # ----------------------------------------------------------------- helpers

    def _fuse_eyes(self, result: FrameResult) -> None:
        method = self.config.eye_method
        left, right = result.left_quality, result.right_quality

        if method == "ear":
            return

        result.left_conformal = self.conformal_predictor.predict(left)
        result.right_conformal = self.conformal_predictor.predict(right)

        if method == "fusion":
            use_sets = self.config.conformal_reliability
            result.left_fused, result.right_fused = fuse_eye_pair(
                left,
                right,
                left_conformal=result.left_conformal if use_sets else None,
                right_conformal=result.right_conformal if use_sets else None,
                same_state_probability=self.config.same_state_probability,
            )
        elif method == "drop_hidden":
            result.left_fused, result.right_fused = drop_hidden_eye_pair(left, right)
        else:
            result.left_fused, result.right_fused = average_eye_pair(left, right)

        result.closed_probability = eyes_closed_probability(result.left_fused, result.right_fused)

    def _track(self, result: FrameResult, raw_features: np.ndarray, now: float | None) -> None:
        normalized = self.calibrator.get_relative_features(raw_features)
        result.avg_ear = float(normalized[EAR_INDEX])
        # Forward-vector X: nose left/right. Forward-vector Y: positive = down, negative = up.
        result.horizontal_deviation = float(normalized[FORWARD_X_INDEX])
        result.vertical_deviation = float(normalized[FORWARD_Y_INDEX])

        if self.config.head_method == "vmf":
            result.gaze_vector = self.calibrator.get_spherical_gaze_vector(normalized)
            result.attention = self.spherical_estimator.estimate(result.gaze_vector)

        # EAR is evidence only when there is no classifier: with the classifier
        # on, a missing probability means the eyes are hidden, and the landmarks
        # of a hidden eye are inferred from the rest of the face, not observed.
        result.state = self.state_monitor.update(
            horizontal_deviation=result.horizontal_deviation,
            vertical_deviation=result.vertical_deviation,
            eyes_closed_probability=result.closed_probability,
            avg_ear=None if self.uses_classifier else result.avg_ear,
            spherical_attention=result.attention,
            now=now,
        )

        # Slowly self-correct baseline drift while each axis reads neutral; each
        # axis is gated on its own (see GazeCalibrator.adapt_baseline).
        if self.config.adapt_baseline:
            self.calibrator.adapt_baseline(
                raw_features,
                horizontal_neutral=self.state_monitor.is_horizontal_neutral(result.horizontal_deviation),
                vertical_neutral=self.state_monitor.is_vertical_neutral(result.vertical_deviation),
            )
