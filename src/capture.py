"""Camera capture: a webcam through OpenCV, or a Basler camera through pypylon.

Set USE_BASLER_CAMERA=1 (and optionally BASLER_EXPOSURE_US, BASLER_GAIN, each a
number or "auto") to use the Basler camera; otherwise OpenCV opens `camera_index`.
"""

import os

import cv2
import numpy as np


class BaslerCameraCapture:
    """Wraps a pypylon Basler camera behind the same read()/release()
    interface as cv2.VideoCapture, so it drops into start_camera_stream
    unchanged. Exposure/gain are exposed because the ace2's default
    auto-exposure settings can come up very dark under NIR/indoor lighting.
    """

    def __init__(self, exposure_us: "float | None" = 20000.0, gain: "float | None" = 0.0):
        from pypylon import pylon

        self._pylon = pylon
        self.camera = pylon.InstantCamera(pylon.TlFactory.GetInstance().CreateFirstDevice())
        self.camera.Open()

        if exposure_us is None:
            self.camera.ExposureAuto.SetValue("Continuous")
        else:
            self.camera.ExposureAuto.SetValue("Off")
            self.camera.ExposureTime.SetValue(exposure_us)

        if gain is None:
            self.camera.GainAuto.SetValue("Continuous")
        else:
            self.camera.GainAuto.SetValue("Off")
            self.camera.Gain.SetValue(gain)

        # Mono8 sensor output -> BGR8 so it matches what the rest of the
        # pipeline (mediapipe, cv2 drawing) expects.
        self.converter = pylon.ImageFormatConverter()
        self.converter.OutputPixelFormat = pylon.PixelType_BGR8packed
        self.converter.OutputBitAlignment = pylon.OutputBitAlignment_MsbAligned

        self.camera.StartGrabbing(pylon.GrabStrategy_LatestImageOnly)

    def isOpened(self):
        return self.camera.IsGrabbing()

    def read(self) -> "tuple[bool, np.ndarray]":
        grab_result = self.camera.RetrieveResult(5000, self._pylon.TimeoutHandling_ThrowException)
        try:
            if grab_result.GrabSucceeded():
                return True, self.converter.Convert(grab_result).GetArray()
            return False, np.empty((0, 0, 3), dtype=np.uint8)
        finally:
            grab_result.Release()

    def release(self):
        self.camera.StopGrabbing()
        self.camera.Close()


def _parse_auto_float(value: str) -> "float | None":
    return None if value.strip().lower() == "auto" else float(value)


def open_capture(camera_index):
    if os.getenv("USE_BASLER_CAMERA", "").lower() in ("1", "true", "yes"):
        exposure_us = _parse_auto_float(os.getenv("BASLER_EXPOSURE_US", "20000"))
        gain = _parse_auto_float(os.getenv("BASLER_GAIN", "0"))
        print(f"[INFO] Opening Basler camera (exposure={'auto' if exposure_us is None else exposure_us}us, "
              f"gain={'auto' if gain is None else gain}dB).")
        return BaslerCameraCapture(exposure_us=exposure_us, gain=gain)

    cap = cv2.VideoCapture(camera_index)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)
    return cap
