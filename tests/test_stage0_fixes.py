"""Regression tests for the Stage 0 correctness fixes.

Each test checks a mathematical property or a real-data failure that the earlier
implementation violated, not a snapshot of the current output.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

import state_monitor as state_monitor_module
from conformal_prediction import ConformalEyePredictor
from metrics import FORWARD_X_INDEX, FORWARD_Y_INDEX, GazeCalibrator, extract_raw_features
from models.eye_quality import CLASS_NAMES, EyeQualityResult
from spherical_gaze import SphericalAttentionEstimator, vmf_spherical_cap_probability


# ---------------------------------------------------------------- vMF cap mass


def test_vmf_cap_mass_matches_monte_carlo():
    from scipy.stats import vonmises_fisher

    rng = np.random.default_rng(0)
    kappa, theta = 24.0, np.deg2rad(15.0)
    cap = np.array([0.0, 0.0, 1.0])
    for delta_deg in (0, 5, 10, 15, 20, 30, 45):
        d = np.deg2rad(delta_deg)
        mu = np.array([np.sin(d), 0.0, np.cos(d)])
        samples = vonmises_fisher(mu, kappa).rvs(200_000, random_state=rng)
        truth = float(np.mean(samples @ cap >= np.cos(theta)))
        got = vmf_spherical_cap_probability(mu, cap, theta, kappa)
        assert abs(got - truth) < 0.006, f"delta={delta_deg}: code={got:.4f} MC={truth:.4f}"
    print("[PASS] test_vmf_cap_mass_matches_monte_carlo")


def test_vmf_cap_mass_aligned_closed_form_and_full_sphere():
    cap = np.array([0.0, 0.0, 1.0])
    for kappa in (1.0, 24.0, 300.0):
        theta = np.deg2rad(15.0)
        closed_form = (1 - np.exp(-kappa * (1 - np.cos(theta)))) / (1 - np.exp(-2 * kappa))
        assert abs(vmf_spherical_cap_probability(cap, cap, theta, kappa) - closed_form) < 1e-6
        # A cap covering the whole sphere holds all the mass wherever the mean is.
        elsewhere = np.array([1.0, 0.0, 0.0])
        assert abs(vmf_spherical_cap_probability(elsewhere, cap, np.pi, kappa) - 1.0) < 1e-6
    print("[PASS] test_vmf_cap_mass_aligned_closed_form_and_full_sphere")


def test_vmf_cap_mass_monotone_and_continuous_at_boundary():
    cap = np.array([0.0, 0.0, 1.0])
    theta = np.deg2rad(15.0)
    kappa = 24.0
    deltas = np.deg2rad(np.arange(0, 91, 1.0))
    masses = [vmf_spherical_cap_probability(np.array([np.sin(d), 0, np.cos(d)]), cap, theta, kappa) for d in deltas]
    assert all(b <= a + 1e-12 for a, b in zip(masses, masses[1:])), "mass must not increase as the sample leaves the cap"
    # No jump across the cap edge (the old implementation jumped ~25,000x here).
    inside = vmf_spherical_cap_probability(np.array([np.sin(theta - 1e-3), 0, np.cos(theta - 1e-3)]), cap, theta, kappa)
    outside = vmf_spherical_cap_probability(np.array([np.sin(theta + 1e-3), 0, np.cos(theta + 1e-3)]), cap, theta, kappa)
    assert abs(inside - outside) < 0.01, f"discontinuous at the edge: {inside} vs {outside}"
    print("[PASS] test_vmf_cap_mass_monotone_and_continuous_at_boundary")


# ------------------------------------------------------------- AOI classification


def _unit(axis: str, degrees: float) -> np.ndarray:
    a = np.deg2rad(degrees)
    return np.array([np.sin(a), 0.0, np.cos(a)]) if axis == "yaw" else np.array([0.0, np.sin(a), np.cos(a)])


def test_zone_labels_are_coherent_across_angles():
    estimator = SphericalAttentionEstimator()
    for axis, sign in (("yaw", 1), ("yaw", -1), ("pitch", 1), ("pitch", -1)):
        labels = [estimator.estimate(_unit(axis, sign * d)).active_aoi for d in range(0, 46)]
        changes = sum(1 for a, b in zip(labels, labels[1:]) if a != b)
        # Old behaviour flipped through 6-9 zones (and back to Road) along one sweep.
        assert changes <= 3, f"{axis} {sign:+d}: zone flickered {changes} times: {labels}"
        assert labels[0] == "Windshield / Road Ahead"
    assert estimator.estimate(_unit("yaw", 8)).active_aoi == "Windshield / Road Ahead"
    assert estimator.estimate(_unit("pitch", 8)).active_aoi == "Windshield / Road Ahead"
    assert estimator.estimate(_unit("pitch", 30)).active_aoi == "Lap / Mobile Phone"
    print("[PASS] test_zone_labels_are_coherent_across_angles")


def test_neutral_after_calibration_is_road_ahead():
    """Regression: the Road zone used to be re-centred on the absolute baseline vector
    (z < 0 for a real face), putting it ~167 degrees away from calibrated-neutral gaze."""
    # The estimator lives in the calibrated-neutral frame, so it must not offer a way to re-centre a zone
    # on an absolute (camera-frame) vector.
    assert not hasattr(SphericalAttentionEstimator, "adapt_road_center")
    real_face_features = np.array([0.249, -0.035, -0.991, -0.132, 0.0217, 0.2154, -0.9763])  # measured with MediaPipe
    calibrator = GazeCalibrator()
    calibrator.calibrate([real_face_features] * 90)
    gaze = calibrator.get_spherical_gaze_vector(calibrator.get_relative_features(real_face_features))
    result = SphericalAttentionEstimator().estimate(gaze)
    assert result.active_aoi == "Windshield / Road Ahead", result.active_aoi
    assert result.is_safe
    print("[PASS] test_neutral_after_calibration_is_road_ahead")


# --------------------------------------------------------------------- conformal


def test_aci_update_direction():
    predictor = ConformalEyePredictor(alpha=0.05, default_quantile=0.88, gamma=0.01)
    before = predictor.q_hat
    predictor.adapt_online(was_covered=False)  # a miss must enlarge future sets
    assert predictor.q_hat > before
    after_miss = predictor.q_hat
    predictor.adapt_online(was_covered=True)  # a hit shrinks them slightly
    assert predictor.q_hat < after_miss
    print("[PASS] test_aci_update_direction")


def test_aci_converges_to_target_coverage_from_either_side():
    """Start well away from the equilibrium on both sides. With the correct sign both runs are pulled
    to ~95% coverage; with the inverted sign each one runs away to a clip bound instead."""
    for start in (0.5, 0.97):
        rng = np.random.default_rng(1)
        predictor = ConformalEyePredictor(alpha=0.05, default_quantile=start, gamma=0.005)
        covered = []
        for _ in range(40_000):
            logits = rng.normal(0.0, 2.0, size=4)
            probs = np.exp(logits - logits.max())
            probs /= probs.sum()
            label = int(rng.choice(4, p=probs))  # labels drawn from the model's own probabilities => calibrated
            result = predictor.predict(EyeQualityResult(probabilities=probs))
            hit = CLASS_NAMES[label] in result.prediction_set
            covered.append(hit)
            predictor.adapt_online(hit)
        coverage = float(np.mean(covered[-10_000:]))
        assert 0.93 <= coverage <= 0.97, f"start q={start}: long-run coverage {coverage:.3f} should approach 0.95"
        assert 0.11 < predictor.q_hat < 0.98, f"start q={start}: q_hat ran to a clip bound ({predictor.q_hat:.3f})"
    print("[PASS] test_aci_converges_to_target_coverage_from_either_side")


def test_conformal_set_can_be_empty():
    predictor = ConformalEyePredictor(default_quantile=0.2)  # threshold 0.8
    result = predictor.predict(EyeQualityResult(probabilities=np.array([0.4, 0.3, 0.2, 0.1])))
    assert result.is_empty and result.set_size == 0 and result.prediction_set == ()
    print("[PASS] test_conformal_set_can_be_empty")


# ---------------------------------------------------------- pixel-space features


class _Landmark:
    def __init__(self, x, y, z):
        self.x, self.y, self.z = x, y, z


class _Face:
    def __init__(self, landmarks):
        self.landmark = landmarks


def _pixel_face(yaw_deg=0.0, pitch_deg=0.0, nose_drop_px=0.0):
    """478 landmarks in pixel units (x right, y down, z toward camera negative)."""
    pts = np.zeros((478, 3))
    for idx, (x, y) in {159: (-20, -6), 160: (-14, -8), 145: (-20, 6), 144: (-14, 8), 33: (-30, 0), 133: (-6, 0),
                        386: (20, -6), 387: (14, -8), 374: (20, 6), 373: (14, 8), 362: (6, 0), 263: (30, 0)}.items():
        pts[idx] = (x, y, 0.0)
    head = {234: (-70, 0, 0), 454: (70, 0, 0), 1: (0, nose_drop_px, -30), 10: (0, -80, -10), 152: (0, 90, -10)}
    yaw, pitch = np.deg2rad(yaw_deg), np.deg2rad(pitch_deg)
    ry = np.array([[np.cos(yaw), 0, np.sin(yaw)], [0, 1, 0], [-np.sin(yaw), 0, np.cos(yaw)]])
    rx = np.array([[1, 0, 0], [0, np.cos(pitch), -np.sin(pitch)], [0, np.sin(pitch), np.cos(pitch)]])
    for idx, p in head.items():
        pts[idx] = rx @ ry @ np.array(p, dtype=float)
    return pts


def _features(pixel_points, width, height):
    """Simulate MediaPipe output for a width x height frame and run the real extractor."""
    normalized = [_Landmark(0.5 + p[0] / width, 0.5 + p[1] / height, p[2] / width) for p in pixel_points]
    return extract_raw_features([_Face(normalized)], width, height)


def test_features_do_not_depend_on_frame_size():
    pts = _pixel_face(yaw_deg=12, pitch_deg=7, nose_drop_px=5)
    reference = _features(pts, 1000, 1000)
    for width, height in ((1280, 720), (1920, 1200), (640, 480)):
        assert np.allclose(_features(pts, width, height), reference, atol=1e-9), (width, height)
    print("[PASS] test_features_do_not_depend_on_frame_size")


def test_yaw_and_pitch_respond_equally():
    """With the nose level with the cheeks, a 15 degree turn moves the forward vector
    by sin(15 deg) on either axis, whatever the aspect ratio (it was up to 1.66x apart)."""
    expected = np.sin(np.deg2rad(15))
    for width, height in ((1280, 720), (1920, 1200), (640, 480), (1000, 1000)):
        base = _features(_pixel_face(), width, height)
        yaw = _features(_pixel_face(yaw_deg=15), width, height)
        pitch = _features(_pixel_face(pitch_deg=15), width, height)
        assert abs(abs(yaw[FORWARD_X_INDEX] - base[FORWARD_X_INDEX]) - expected) < 1e-6
        assert abs(abs(pitch[FORWARD_Y_INDEX] - base[FORWARD_Y_INDEX]) - expected) < 1e-6
    print("[PASS] test_yaw_and_pitch_respond_equally")


# ------------------------------------------------------------- baseline drift


def test_slow_head_drift_is_not_absorbed_by_baseline():
    """With an unbounded baseline a turn made slowly enough is followed by the baseline and
    never seen as a deviation. The clamp keeps the baseline near its calibrated anchor."""
    clock = {"t": 0.0}
    original_monotonic = state_monitor_module.time.monotonic
    state_monitor_module.time.monotonic = lambda: clock["t"]
    try:
        calibrator = GazeCalibrator()
        calibrator.calibrate([np.zeros(7)] * 10)
        monitor = state_monitor_module.DriverStateMonitor(sideways_threshold=0.20)
        fps, ramp_seconds, hold_seconds, final_shift = 30, 20, 15, 0.6
        for i in range(int((ramp_seconds + hold_seconds) * fps)):
            clock["t"] = i / fps
            raw = np.zeros(7)
            raw[FORWARD_X_INDEX] = final_shift * min(1.0, (i / fps) / ramp_seconds)
            relative = calibrator.get_relative_features(raw)
            calibrator.adapt_baseline(
                raw,
                horizontal_neutral=monitor.is_horizontal_neutral(relative[FORWARD_X_INDEX]),
                vertical_neutral=monitor.is_vertical_neutral(relative[FORWARD_Y_INDEX]),
            )
        assert abs(calibrator.baseline_features[FORWARD_X_INDEX]) <= calibrator.max_baseline_drift + 1e-9
        seen = final_shift - calibrator.baseline_features[FORWARD_X_INDEX]
        assert seen >= final_shift - calibrator.max_baseline_drift - 1e-9, f"deviation hidden: system sees only {seen:.3f}"
    finally:
        state_monitor_module.time.monotonic = original_monotonic
    print("[PASS] test_slow_head_drift_is_not_absorbed_by_baseline")


def test_baseline_still_corrects_small_drift():
    calibrator = GazeCalibrator(baseline_adaptation_rate=0.1, max_baseline_drift=0.10)
    calibrator.calibrate([np.zeros(7)] * 5)
    raw = np.zeros(7)
    raw[FORWARD_X_INDEX] = 0.05  # within the allowed drift: should be absorbed
    for _ in range(200):
        calibrator.adapt_baseline(raw, horizontal_neutral=True, vertical_neutral=True)
    assert abs(calibrator.baseline_features[FORWARD_X_INDEX] - 0.05) < 1e-3
    print("[PASS] test_baseline_still_corrects_small_drift")


if __name__ == "__main__":
    test_vmf_cap_mass_matches_monte_carlo()
    test_vmf_cap_mass_aligned_closed_form_and_full_sphere()
    test_vmf_cap_mass_monotone_and_continuous_at_boundary()
    test_zone_labels_are_coherent_across_angles()
    test_neutral_after_calibration_is_road_ahead()
    test_aci_update_direction()
    test_aci_converges_to_target_coverage_from_either_side()
    test_conformal_set_can_be_empty()
    test_features_do_not_depend_on_frame_size()
    test_yaw_and_pitch_respond_equally()
    test_slow_head_drift_is_not_absorbed_by_baseline()
    test_baseline_still_corrects_small_drift()
    print("\n[ALL STAGE 0 TESTS PASSED]")
