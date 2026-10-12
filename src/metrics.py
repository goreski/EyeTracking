import numpy as np
from detector import calculate_ear, get_head_pose_vector

EAR_INDEX = 0

VERTICAL_X_INDEX = 1
VERTICAL_Y_INDEX = 2
VERTICAL_Z_INDEX = 3

FORWARD_X_INDEX = 4
# Pitch (looking up/down) should be read from FORWARD_Y_INDEX, not
# VERTICAL_Y_INDEX. The forehead-chin vector's Y-component is cos(pitch)
# shaped: nearly flat near zero and identical in sign for up vs. down, so it
# can't distinguish looking up from looking down. The nose-tip vector's
# Y-component is sin(pitch) shaped: linear near zero and correctly signed
# (positive = down, negative = up).
FORWARD_Y_INDEX = 5
FORWARD_Z_INDEX = 6

class GazeCalibrator:
    def __init__(self, baseline_adaptation_rate: float = 0.01, max_baseline_drift: float = 0.10):
        self.baseline_features: np.ndarray | None = None
        # The baseline as first calibrated. adapt_baseline may move away from it
        # by at most max_baseline_drift per component (~6 degrees at 0.10). Without
        # this bound the baseline follows any slow enough head movement, so a
        # gradual drift to a large angle is never seen as a deviation.
        self.anchor_features: np.ndarray | None = None
        self.max_baseline_drift = max_baseline_drift
        self.is_calibrated = False
        # Per-frame blend factor for adapt_baseline(): the one-time calibration
        # baseline doesn't perfectly match later "looking straight" readings --
        # MediaPipe's per-frame landmark estimate has some pose-dependent bias,
        # so after a large head movement the geometry can settle slightly off
        # from the original baseline even when actually looking forward again.
        # A slow nudge toward the current reading, applied only while the
        # driver is confirmed attentive, self-corrects that drift without
        # requiring a manual recalibration.
        self.baseline_adaptation_rate = baseline_adaptation_rate

    def reset(self):
        """
        Removes the current calibration baseline.
        """
        self.baseline_features = None
        self.anchor_features = None
        self.is_calibrated = False
        print("[CALIBRATION RESET] Waiting for a new baseline.")

    def calibrate(self, calibration_frames):
        """
        Averages samples recorded while the driver looks forward.
        """
        if not calibration_frames:
            print("[CALIBRATION ERROR] No valid frames were provided.")
            return False

        frames = np.asarray(calibration_frames, dtype=np.float64)

        if frames.ndim != 2:
            print("[CALIBRATION ERROR] Invalid calibration data shape.")
            return False

        self.baseline_features = np.mean(frames, axis=0)
        self.anchor_features = self.baseline_features.copy()
        self.is_calibrated = True

        print("[CALIBRATION SUCCESSFUL] New baseline established.")
        return True

    def get_relative_features(self, current_features):
        """
        Returns movement relative to the calibrated baseline.
        EAR remains an absolute measurement.
        """
        if not self.is_calibrated or self.baseline_features is None:
            return current_features

        current_features = np.asarray(current_features, dtype=np.float64)

        if current_features.shape != self.baseline_features.shape:
            raise ValueError(
                "Current feature shape does not match the calibration baseline."
            )

        deltas = np.zeros_like(current_features)

        # Preserve the absolute eye-aspect ratio.
        deltas[EAR_INDEX] = current_features[EAR_INDEX]

        # Normalize spatial measurements against the baseline.
        deltas[1:] = current_features[1:] - self.baseline_features[1:]

        return deltas

    def get_spherical_gaze_vector(self, relative_features) -> np.ndarray:
        """
        Constructs a normalized 3D unit vector on S^2 from relative forward deviations.
        Aligned so that (0, 0, 1) corresponds to the neutral calibrated windshield baseline.
        """
        dx = float(relative_features[FORWARD_X_INDEX])
        dy = float(relative_features[FORWARD_Y_INDEX])
        dz_sq = max(1e-4, 1.0 - (dx * dx + dy * dy))
        dz = float(np.sqrt(dz_sq))
        vector = np.array([dx, dy, dz], dtype=np.float64)
        norm = np.linalg.norm(vector)
        return vector / (norm if norm > 1e-6 else 1.0)

    def adapt_baseline(self, raw_features, horizontal_neutral: bool, vertical_neutral: bool) -> None:
        """Nudges the baseline toward the current reading, correcting slow
        drift between the original calibration and later "looking straight"
        readings (e.g. after a large head movement).

        Horizontal (sideways) and vertical (up/down) are adapted
        independently, gated on that axis's own per-frame reading rather
        than a combined "fully attentive" state. Otherwise, if one axis has
        drifted enough that it rarely reads neutral, it can gate out its
        own correction: a combined gate never opens for the axis that most
        needs adapting, so it stays stuck. The roll-related components
        (VERTICAL_*, FORWARD_Z) aren't used for any classification, so they
        only adapt when both axes are neutral -- there's no independent
        signal to gate them on individually.
        """
        if not self.is_calibrated or self.baseline_features is None:
            return

        raw_features = np.asarray(raw_features, dtype=np.float64)

        if raw_features.shape != self.baseline_features.shape:
            return

        rate = self.baseline_adaptation_rate

        def blend(index):
            blended = (1.0 - rate) * self.baseline_features[index] + rate * raw_features[index]
            if self.anchor_features is not None:
                anchor = self.anchor_features[index]
                blended = float(np.clip(blended, anchor - self.max_baseline_drift, anchor + self.max_baseline_drift))
            self.baseline_features[index] = blended

        if horizontal_neutral:
            blend(FORWARD_X_INDEX)

        if vertical_neutral:
            blend(FORWARD_Y_INDEX)

        if horizontal_neutral and vertical_neutral:
            for index in (VERTICAL_X_INDEX, VERTICAL_Y_INDEX, VERTICAL_Z_INDEX, FORWARD_Z_INDEX):
                blend(index)

# Bump whenever the meaning of the feature vector changes, so fitted artifacts
# (thresholds, zone models, calibration baselines) built on an older definition
# can be rejected instead of silently mismatched.
FEATURE_VERSION = 2


def extract_raw_features(multi_face_landmarks, image_width, image_height):
    """
    Extracts uncalibrated facial features from a MediaPipe result.

    MediaPipe returns x and y normalized by image width and height separately
    (and z on the same scale as x), so the raw values are anisotropic: the same
    physical head rotation would produce a different response in yaw than in
    pitch, depending on the frame's aspect ratio. Landmarks are converted to
    pixel units first so EAR and the pose vectors are isotropic.
    """
    if not multi_face_landmarks:
        return None

    face_landmarks = multi_face_landmarks[0].landmark
    landmarks = [
        [lm.x * image_width, lm.y * image_height, lm.z * image_width]
        for lm in face_landmarks
    ]

    left_eye_idx = [159, 160, 145, 144, 33, 133]
    right_eye_idx = [386, 387, 374, 373, 362, 263]

    left_ear = calculate_ear(landmarks, left_eye_idx)
    right_ear = calculate_ear(landmarks, right_eye_idx)
    avg_ear = (left_ear + right_ear) / 2.0

    head_vectors = get_head_pose_vector(landmarks)

    return np.insert(head_vectors, 0, avg_ear)