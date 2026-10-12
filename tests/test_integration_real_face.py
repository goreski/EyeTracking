"""End-to-end check on a real face through the actual camera_stream pipeline.

Uses the public portrait bundled with matplotlib, so no private data is needed.
Skipped when that image is unavailable.
"""

from __future__ import annotations

import os
import sys
from pathlib import Path

import numpy as np

os.environ.setdefault("GLOG_minloglevel", "3")

PROJECT_ROOT = Path(__file__).resolve().parents[1]
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


def _sample_face_path():
    try:
        import matplotlib
    except ImportError:
        return None
    path = Path(matplotlib.get_data_path()) / "sample_data" / "grace_hopper.jpg"
    return path if path.is_file() else None


def test_looking_straight_after_calibration_reads_road_ahead():
    import cv2

    path = _sample_face_path()
    if path is None:
        print("[SKIP] test_looking_straight_after_calibration_reads_road_ahead (no sample face image)")
        return

    import camera_stream

    seen = []
    original_estimate = camera_stream.spherical_estimator.estimate

    def recording_estimate(*args, **kwargs):
        result = original_estimate(*args, **kwargs)
        seen.append(result)
        return result

    camera_stream.spherical_estimator.estimate = recording_estimate
    try:
        frame = cv2.imread(str(path))
        assert frame is not None
        # Calibration consumes REQUIRED_CALIBRATION_FRAMES frames of the (static, neutral) face,
        # then live tracking starts on the next frame.
        for _ in range(camera_stream.REQUIRED_CALIBRATION_FRAMES + 5):
            camera_stream.process_driver_frame(frame.copy())
    finally:
        camera_stream.spherical_estimator.estimate = original_estimate

    assert seen, "live tracking never started: the face was not detected or calibration did not finish"
    last = seen[-1]
    assert last.active_aoi == "Windshield / Road Ahead", f"neutral pose classified as {last.active_aoi!r}"
    assert last.is_safe
    print("[PASS] test_looking_straight_after_calibration_reads_road_ahead")


if __name__ == "__main__":
    test_looking_straight_after_calibration_reads_road_ahead()
    print("\n[INTEGRATION TEST DONE]")
