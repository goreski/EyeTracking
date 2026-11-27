"""Set up the Basler camera before a recording day: fixed exposure, gain and focus.

    python src\\data_collection\\camera_setup.py

Shows the live (mirrored) image with the face mesh and, measured on the face:
    face brightness   mean grey level of the face, aim for about 110-160
    saturated         share of face pixels at 255, aim for under 1 %
    eye sharpness     variance of the Laplacian on the eye region; turn the lens
                      focus ring until it peaks (the number depends on the person)
    fps               frames per second actually delivered
Keys:  W/S exposure +/-10 %   E/D gain +/-1 dB   Q quit (prints the .env lines)
Exposure caps the frame rate: at 20 ms the camera cannot exceed 50 fps; keep the
reported fps at 30 or more.
"""

from __future__ import annotations

import sys
import time
from pathlib import Path

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capture import BaslerCameraCapture
from detector import LEFT_EYE_INDICES, RIGHT_EYE_INDICES, DriverFaceDetector

WINDOW = "Camera setup"


def _face_box(landmarks, width, height, indices=None):
    points = np.array([(p.x * width, p.y * height) for i, p in enumerate(landmarks) if indices is None or i in indices])
    x0, y0 = np.maximum(points.min(axis=0).astype(int), 0)
    x1, y1 = points.max(axis=0).astype(int)
    return x0, y0, min(x1, width), min(y1, height)


def main() -> None:
    exposure_us, gain_db = 8000.0, 0.0
    try:
        camera = BaslerCameraCapture(exposure_us=exposure_us, gain=gain_db)
    except Exception as error:  # pypylon raises its own types when no camera is attached
        raise SystemExit(f"Could not open the Basler camera: {error}\n"
                         "Check that it is on a USB 3 port and that the pylon Viewer can see it.")
    detector = DriverFaceDetector()
    eyes = set(LEFT_EYE_INDICES) | set(RIGHT_EYE_INDICES)
    fps, last = 0.0, None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)
    try:
        while True:
            ok, frame = camera.read()
            if not ok:
                continue
            now = time.monotonic()
            if last is not None:
                fps = 0.9 * fps + 0.1 / (now - last) if fps else 1 / (now - last)
            last = now

            frame = cv2.flip(frame, 1)
            gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
            height, width = gray.shape
            results = detector.find_face_landmarks(frame)
            lines = [f"exposure {exposure_us / 1000:.1f} ms   gain {gain_db:.0f} dB   {fps:4.1f} fps   {width}x{height}"]
            colour = (0, 0, 255)
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                x0, y0, x1, y1 = _face_box(landmarks, width, height)
                face = gray[y0:y1, x0:x1]
                ex0, ey0, ex1, ey1 = _face_box(landmarks, width, height, eyes)
                eye_region = gray[max(ey0 - 10, 0):ey1 + 10, max(ex0 - 10, 0):ex1 + 10]
                brightness = float(face.mean())
                saturated = float((face >= 255).mean())
                sharpness = float(cv2.Laplacian(eye_region, cv2.CV_64F).var()) if eye_region.size else 0.0
                good = 110 <= brightness <= 160 and saturated < 0.01 and fps >= 30
                colour = (0, 200, 0) if good else (0, 200, 255)
                lines.append(f"face brightness {brightness:5.1f}  (110-160)   saturated {saturated:5.1%}  (<1%)")
                lines.append(f"eye sharpness {sharpness:7.1f}  (turn focus ring to the maximum)   face {x1 - x0}px wide")
                cv2.rectangle(frame, (x0, y0), (x1, y1), colour, 2)
                cv2.rectangle(frame, (ex0 - 10, ey0 - 10), (ex1 + 10, ey1 + 10), (255, 200, 0), 1)
            else:
                lines.append("no face found")
            lines.append("W/S exposure   E/D gain   Q quit")
            for row, line in enumerate(lines):
                cv2.putText(frame, line, (20, 40 + row * 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(frame, line, (20, 40 + row * 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), 27):
                break
            if key in (ord("w"), ord("s")):
                exposure_us = float(np.clip(exposure_us * (1.1 if key == ord("w") else 1 / 1.1), 100, 30000))
                camera.camera.ExposureTime.SetValue(exposure_us)
            if key in (ord("e"), ord("d")):
                gain_db = float(np.clip(gain_db + (1 if key == ord("e") else -1), 0, 24))
                camera.camera.Gain.SetValue(gain_db)
    finally:
        camera.release()
        cv2.destroyAllWindows()
    print("\nPut these lines in .env (fixed for every participant):")
    print("USE_BASLER_CAMERA=1")
    print(f"BASLER_EXPOSURE_US={exposure_us:.0f}")
    print(f"BASLER_GAIN={gain_db:.0f}")


if __name__ == "__main__":
    main()
