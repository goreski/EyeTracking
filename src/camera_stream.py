import os
import warnings
import cv2
import time
import numpy as np
from dotenv import load_dotenv

load_dotenv()

# Suppress noisy background warnings
os.environ["OPENCV_LOG_LEVEL"] = "SILENT"
os.environ["GLOG_minloglevel"] = "2"
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
warnings.filterwarnings("ignore", category=UserWarning)

from capture import open_capture
from models.eye_quality import EyeQualityModel
from pipeline import DriverMonitoringPipeline, PipelineConfig

# All decisions are made by the shared pipeline (see pipeline.py), which the
# offline evaluation also runs; this module only captures frames and draws.
# The head thresholds live in PipelineConfig: sideways widened from 0.08 and
# upward from -0.12 (then -0.20), both of which tripped on ordinary head
# movement. Tune from the live "H:"/"V:" debug readout if still off.
eye_quality_model = EyeQualityModel.from_environment()
pipeline = DriverMonitoringPipeline(eye_quality_model, PipelineConfig())
detector = pipeline.detector
calibrator = pipeline.calibrator
spherical_estimator = pipeline.spherical_estimator
conformal_predictor = pipeline.conformal_predictor
state_monitor = pipeline.state_monitor

REQUIRED_CALIBRATION_FRAMES = pipeline.config.calibration_frames

# Eye thumbnail overlay configuration (top-right corner of the stream)
EYE_THUMB_WIDTH = 180
EYE_THUMB_HEIGHT = 90  # 2:1, like the eye crops
EYE_THUMB_MARGIN = 10
SHOW_EYE_LANDMARKS = False  # Toggle to draw eye-contour landmarks in the thumbnails


def overlay_eye_thumbnail(
    frame,
    eye_crop,
    eye_points,
    quality_result,
    fused_estimate,
    x,
    y,
    eye_name,
    conformal_result=None,
):
    """Resizes an eye crop and pastes it into the frame at (x, y)."""
    if eye_crop is None or eye_crop.size == 0:
        return

    h, w = frame.shape[:2]
    if y + EYE_THUMB_HEIGHT > h or x + EYE_THUMB_WIDTH > w:
        return

    crop_h, crop_w = eye_crop.shape[:2]
    thumb = cv2.resize(eye_crop, (EYE_THUMB_WIDTH, EYE_THUMB_HEIGHT))

    if SHOW_EYE_LANDMARKS and eye_points is not None:
        scale_x = EYE_THUMB_WIDTH / crop_w
        scale_y = EYE_THUMB_HEIGHT / crop_h
        for px, py in eye_points:
            cv2.circle(thumb, (int(px * scale_x), int(py * scale_y)), 2, (0, 255, 0), -1)

    if quality_result is None:
        lines = [f"{eye_name}: model off"]
        color = (0, 165, 255)
    else:
        open_visible, closed, occluded, sunglasses = quality_result.probabilities
        predicted_probability = float(np.max(quality_result.probabilities))
        lines = [
            f"{eye_name}: {quality_result.predicted_class} ({predicted_probability:.0%})",
            f"open {open_visible:.0%}  closed {closed:.0%}",
            f"occ {occluded:.0%}  sun {sunglasses:.0%}",
        ]
        color = (0, 255, 0) if quality_result.usable_probability >= 0.85 else (0, 165, 255)

        if conformal_result is not None:
            abbrevs = {"open_visible": "open", "closed": "cls", "occluded": "occ", "sunglasses": "sun"}
            set_str = "{" + ",".join(abbrevs.get(c, c) for c in conformal_result.prediction_set) + "}"
            tag = "singl" if conformal_result.is_singleton else ("ambig" if conformal_result.is_ambiguous else "ood")
            lines.append(f"conf 95%: {set_str} ({tag})")

        if fused_estimate is not None and fused_estimate.inferred_from_other_eye:
            lines.append(f"inferred open {fused_estimate.open_probability:.0%} (from other eye)")
        elif fused_estimate is None:
            lines.append("state unknown (both eyes hidden)")

    # Show the model's complete decision, not only the usable probability,
    # using a translucent label band so the eye image stays visible underneath.
    label_band_height = min(18 + len(lines) * 20, EYE_THUMB_HEIGHT)
    label_overlay = thumb.copy()
    cv2.rectangle(label_overlay, (0, 0), (EYE_THUMB_WIDTH, label_band_height), (0, 0, 0), -1)
    thumb = cv2.addWeighted(label_overlay, 0.45, thumb, 0.55, 0)
    frame[y:y + EYE_THUMB_HEIGHT, x:x + EYE_THUMB_WIDTH] = thumb
    cv2.rectangle(frame, (x, y), (x + EYE_THUMB_WIDTH, y + EYE_THUMB_HEIGHT), (0, 255, 0), 1)

    for index, line in enumerate(lines):
        cv2.putText(
            frame,
            line,
            (x + 4, y + 18 + index * 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.45,
            color,
            1,
            cv2.LINE_AA,
        )


def draw_eye_thumbnails(
    frame,
    left_eye_crop,
    left_eye_points,
    left_eye_quality,
    left_eye_fused,
    right_eye_crop,
    right_eye_points,
    right_eye_quality,
    right_eye_fused,
    left_conformal=None,
    right_conformal=None,
):
    # Anchored to the top-right corner of the frame.
    frame_width = frame.shape[1]
    right_thumb_x = frame_width - EYE_THUMB_MARGIN - EYE_THUMB_WIDTH
    left_thumb_x = right_thumb_x - EYE_THUMB_MARGIN - EYE_THUMB_WIDTH

    # Swapped so the displayed order matches the mirrored (flipped) frame.
    overlay_eye_thumbnail(
        frame,
        right_eye_crop,
        right_eye_points,
        right_eye_quality,
        right_eye_fused,
        left_thumb_x,
        EYE_THUMB_MARGIN,
        "R",
        conformal_result=right_conformal,
    )
    overlay_eye_thumbnail(
        frame,
        left_eye_crop,
        left_eye_points,
        left_eye_quality,
        left_eye_fused,
        right_thumb_x,
        EYE_THUMB_MARGIN,
        "L",
        conformal_result=left_conformal,
    )


def reset_calibration():
    pipeline.reset_calibration()
    print("[INFO] Recalibration requested.")


def _put(frame, text, origin, scale, color, thickness):
    cv2.putText(frame, text, origin, cv2.FONT_HERSHEY_SIMPLEX, scale, color, thickness, cv2.LINE_AA)


def process_driver_frame(frame):
    """
    Processes each incoming frame and handles live state transitions.
    """
    result = pipeline.process(frame)
    perception = result.perception

    if result.phase == "no_face":
        frame = detector.draw_mesh(frame, perception.landmarks_result)
        face_result = result.face_missing
        _put(frame, f"STATE: {face_result.state}", (10, 70), 1, face_result.color, 2)
        _put(frame, f"Face missing: {face_result.duration:.1f}s", (10, 110), 0.6, (0, 0, 255), 2)
        return frame

    frame = detector.draw_mesh(frame, perception.landmarks_result)

    if result.phase == "no_features":
        _put(frame, "FEATURE EXTRACTION FAILED", (10, 110), 0.8, (0, 0, 255), 2)

    elif result.phase == "calibrating":
        cv2.rectangle(frame, (0, 0), (frame.shape[1], frame.shape[0]), (0, 0, 0), -1)  # Dim the screen
        _put(frame, "CALIBRATING... LOOK AT THE WINDSHIELD", (30, 150), 0.9, (0, 255, 255), 2)
        _put(frame, f"Keep steady: {result.calibration_remaining} frames remaining", (30, 200), 0.7, (255, 255, 255), 1)

    else:
        state_result = result.state

        # Render active probabilistic AOI zone
        if state_result.active_aoi:
            aoi_color = (0, 255, 0) if state_result.is_safe_aoi else (0, 0, 255)
            _put(frame, f"ZONE: {state_result.active_aoi} ({state_result.aoi_probability:.0%})", (10, 105), 0.75, aoi_color, 2)

        # Head direction and eye state are independent signals, so they're
        # displayed separately instead of being collapsed into one label.
        _put(frame, f"HEAD: {state_result.head_state}", (10, 135), 0.80, state_result.head_color, 2)
        _put(frame, f"EYES: {state_result.eye_state}", (10, 165), 0.80, state_result.eye_color, 2)
        _put(
            frame,
            (
                f"Observed head: {state_monitor.head_observation} ({state_result.head_duration:.1f}s) | "
                f"eyes: {state_monitor.eye_observation} ({state_result.eye_duration:.1f}s)"
            ),
            (10, 195),
            0.45,
            (255, 255, 255),
            1,
        )

        # Display debug values to see the normalization in real time
        if result.closed_probability is not None:
            closed_probability_text = f"{result.closed_probability:.0%}"
        elif pipeline.uses_classifier:
            closed_probability_text = "n/a (eyes hidden)"
        else:
            closed_probability_text = "n/a (EAR fallback)"
        entropy_text = f"{result.attention.entropy:.2f}b" if result.attention else "n/a"
        _put(
            frame,
            (
                f"EAR: {result.avg_ear:.2f} | ClosedP: {closed_probability_text} | "
                f"H: {result.horizontal_deviation:.3f} | V: {result.vertical_deviation:.3f} | "
                f"Entropy: {entropy_text}"
            ),
            (10, 220),
            0.45,
            (255, 255, 255),
            1,
        )

    draw_eye_thumbnails(
        frame,
        perception.left_crop,
        perception.left_points,
        result.left_quality,
        result.left_fused,
        perception.right_crop,
        perception.right_points,
        result.right_quality,
        result.right_fused,
        left_conformal=result.left_conformal,
        right_conformal=result.right_conformal,
    )
    return frame


def start_camera_stream(camera_index=0):
    cap = open_capture(camera_index)

    if not cap.isOpened():
        print(f"[ERROR] Could not open video stream on camera index {camera_index}")
        return

    print(f"[INFO] Camera stream started on index {camera_index}.")
    print("[INFO] Press 'q' inside the video window to safely exit.")
    print("[INFO] Press 'c' to trigger a recalibration at any point.")
    if eye_quality_model.is_available:
        print(f"[INFO] Eye-quality ONNX model loaded: {eye_quality_model.model_path}")
    else:
        print("[INFO] Eye-quality model is off. Train a model or set EYE_QUALITY_MODEL_PATH.")
        if eye_quality_model.load_error:
            print(f"[WARNING] {eye_quality_model.load_error}")

    prev_frame_time = 0

    try:
        while True:
            ret, frame = cap.read()
            if not ret:
                break

            # Mirror view for realistic driver perspective
            frame = cv2.flip(frame, 1)

            # Core processing
            frame = process_driver_frame(frame)

            # FPS calculation
            new_frame_time = time.time()
            fps = 1 / (new_frame_time - prev_frame_time)
            prev_frame_time = new_frame_time
            cv2.putText(frame, f"FPS: {int(fps)}", (10, 30), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 1, cv2.LINE_AA)

            cv2.imshow('DMM Eye-Tracking Stream', frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord('q'):
                break
            elif key == ord('c'):
                reset_calibration()

    except Exception as e:
        print(f"[CRITICAL ERROR] Pipeline crashed: {e}")
    finally:
        cap.release()
        cv2.destroyAllWindows()
        print("[INFO] Camera hardware released safely.")


if __name__ == "__main__":
    start_camera_stream(camera_index=0)
