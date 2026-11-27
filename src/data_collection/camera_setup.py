"""Set up the Basler camera before a recording day: fixed exposure, gain and focus.

    python src\\data_collection\\camera_setup.py

Shows the live (mirrored) image with the face mesh and, measured on the face:
    face brightness   mean grey level inside the face outline, aim for about 100-170
    eyes clipped      share of pixels at 255 around the eyes, under 1 % (the LED glint is tiny)
    face clipped      share inside the face outline, under 5 % (forehead or nose highlights are harmless)
                      clipped pixels are painted red in the preview
    eye sharpness     variance of the Laplacian on the eye region; turn the lens
                      focus ring until it peaks (the number depends on the person)
    camera fps        frame rate the camera delivers at this exposure (the recorder gets this),
                      30 or more; the preview itself runs slower and is information only
Keys:  W/S exposure +/-10 %   E/D gain +/-1 dB
       Q save to .env and quit   Esc quit without saving
Starts from the exposure and gain already in .env. Q writes USE_BASLER_CAMERA,
BASLER_EXPOSURE_US and BASLER_GAIN into .env and leaves its other lines as they are.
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
ENV_FILE = SRC.parent / ".env"


def _face_box(landmarks, width, height, indices=None):
    points = np.array([(p.x * width, p.y * height) for i, p in enumerate(landmarks) if indices is None or i in indices])
    x0, y0 = np.maximum(points.min(axis=0).astype(int), 0)
    x1, y1 = points.max(axis=0).astype(int)
    return x0, y0, min(x1, width), min(y1, height)


def _read_env(path: Path) -> dict[str, str]:
    values = {}
    if path.is_file():
        for line in path.read_text(encoding="utf-8").splitlines():
            if "=" in line and not line.lstrip().startswith("#"):
                key, value = line.split("=", 1)
                values[key.strip()] = value.strip()
    return values


def _number(value: str | None, default: float) -> float:
    try:
        return float(value)
    except (TypeError, ValueError):  # missing or "auto"
        return default


def write_env(path: Path, updates: dict[str, str]) -> None:
    """Set these keys in .env, replacing their old lines in place; keep every other line."""
    lines = path.read_text(encoding="utf-8").splitlines() if path.is_file() else []
    pending = dict(updates)
    for i, line in enumerate(lines):
        key = line.split("=", 1)[0].strip()
        if "=" in line and not line.lstrip().startswith("#") and key in pending:
            lines[i] = f"{key}={pending.pop(key)}"
    lines += [f"{key}={value}" for key, value in pending.items()]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main() -> None:
    env = _read_env(ENV_FILE)
    exposure_us = _number(env.get("BASLER_EXPOSURE_US"), 8000.0)
    gain_db = _number(env.get("BASLER_GAIN"), 0.0)
    save = False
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
            # The camera's own frame rate at this exposure, which is what the recorder gets.
            # The loop rate here is lower because of the face mesh on full-resolution frames.
            camera_fps = float(camera.camera.ResultingFrameRate.GetValue())
            GREEN, YELLOW, RED = (0, 200, 0), (0, 200, 255), (0, 0, 255)
            lines = [(f"exposure {exposure_us / 1000:.1f} ms   gain {gain_db:.0f} dB   {width}x{height}   "
                      f"preview {fps:4.1f} fps (information only)", (255, 255, 255))]
            lines.append((f"[{'OK' if camera_fps >= 30 else '--'}] camera fps {camera_fps:5.1f}  (30 or more)",
                          GREEN if camera_fps >= 30 else YELLOW))
            clipped = gray >= 255
            frame[clipped] = RED  # clipped pixels in red, so you can see where they are
            if results.multi_face_landmarks:
                landmarks = results.multi_face_landmarks[0].landmark
                x0, y0, x1, y1 = _face_box(landmarks, width, height)
                # Face outline (convex hull of the mesh), not its bounding box: the box corners
                # hold background such as a window, which says nothing about the face.
                points = np.array([(p.x * width, p.y * height) for p in landmarks], dtype=np.int32)
                face_mask = np.zeros_like(gray, dtype=np.uint8)
                cv2.fillConvexPoly(face_mask, cv2.convexHull(points), 1)
                face_mask = face_mask.astype(bool)
                eye_mask = np.zeros_like(face_mask)
                for indices in (LEFT_EYE_INDICES, RIGHT_EYE_INDICES):
                    ex0, ey0, ex1, ey1 = _face_box(landmarks, width, height, set(indices))
                    eye_mask[max(ey0 - 10, 0):ey1 + 10, max(ex0 - 10, 0):ex1 + 10] = True
                    cv2.rectangle(frame, (ex0 - 10, ey0 - 10), (ex1 + 10, ey1 + 10), (255, 200, 0), 1)
                brightness = float(gray[face_mask].mean())
                face_saturated = float(clipped[face_mask].mean())
                eye_saturated = float(clipped[eye_mask].mean())
                ex0, ey0, ex1, ey1 = _face_box(landmarks, width, height, eyes)
                eye_region = gray[max(ey0 - 10, 0):ey1 + 10, max(ex0 - 10, 0):ex1 + 10]
                sharpness = float(cv2.Laplacian(eye_region, cv2.CV_64F).var()) if eye_region.size else 0.0
                # The eyes must not clip (the corneal glint of the LEDs is a few pixels, well
                # under 1 %). Highlights on the forehead or nose are harmless up to a few percent.
                checks = [
                    (100 <= brightness <= 170, f"face brightness {brightness:5.1f}  (100-170; lower with S, raise with W)"),
                    (eye_saturated < 0.01, f"eyes clipped {eye_saturated:5.1%}  (under 1%; red pixels near the eyes)"),
                    (face_saturated < 0.05, f"face clipped {face_saturated:5.1%}  (under 5%)"),
                ]
                for passed, text in checks:
                    lines.append((f"[{'OK' if passed else '--'}] {text}", GREEN if passed else YELLOW))
                lines.append((f"eye sharpness {sharpness:7.1f}  (turn the focus ring to the maximum)   "
                              f"face {x1 - x0}px wide", (255, 255, 255)))
                good = camera_fps >= 30 and all(passed for passed, _ in checks)
                lines.append(("ALL OK - press Q" if good else "not yet: fix the lines marked --", GREEN if good else YELLOW))
                cv2.polylines(frame, [cv2.convexHull(points)], True, GREEN if good else YELLOW, 2)
            else:
                lines.append(("no face found", RED))
            lines.append(("W/S exposure   E/D gain   Q save and quit   Esc quit without saving", (255, 255, 255)))
            for row, (line, colour) in enumerate(lines):
                cv2.putText(frame, line, (20, 40 + row * 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 0), 5, cv2.LINE_AA)
                cv2.putText(frame, line, (20, 40 + row * 38), cv2.FONT_HERSHEY_SIMPLEX, 1.0, colour, 2, cv2.LINE_AA)
            cv2.imshow(WINDOW, frame)

            key = cv2.waitKey(1) & 0xFF
            if key == ord("q"):
                save = True
                break
            if key == 27:
                break
            if key in (ord("w"), ord("s")):
                exposure_us = float(np.clip(exposure_us * (1.1 if key == ord("w") else 1 / 1.1), 100, 30000))
                camera.camera.ExposureTime.SetValue(exposure_us)
            if key in (ord("e"), ord("d")):
                gain_db = float(np.clip(gain_db + (1 if key == ord("e") else -1), 0, 24))
                camera.camera.Gain.SetValue(gain_db)
        # What the camera actually applied (it rounds to its own step size).
        exposure_us = float(camera.camera.ExposureTime.GetValue())
        gain_db = float(camera.camera.Gain.GetValue())
    finally:
        camera.release()
        cv2.destroyAllWindows()
    updates = {"USE_BASLER_CAMERA": "1", "BASLER_EXPOSURE_US": f"{exposure_us:.0f}", "BASLER_GAIN": f"{gain_db:.0f}"}
    if not save:
        print("\nNot saved (Esc). .env is unchanged.")
        return
    old = {key: env.get(key, "-") for key in updates}
    write_env(ENV_FILE, updates)
    print(f"\nSaved to {ENV_FILE}:")
    for key, value in updates.items():
        print(f"  {key}={value}" + (f"   (was {old[key]})" if old[key] != value else ""))


if __name__ == "__main__":
    main()
