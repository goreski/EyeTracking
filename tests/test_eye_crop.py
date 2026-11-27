"""Eye crops have a fixed 2:1 aspect and a size set by the eye width, not the lid opening."""

from types import SimpleNamespace

import numpy as np

from detector import RIGHT_EYE_INDICES, crop_eye_region


def _landmarks(width, height, corners, lid_gap):
    """Normalised landmarks: eye corners at `corners` (pixels), lids `lid_gap` px apart."""
    (x0, y0), (x1, y1) = corners
    marks = [SimpleNamespace(x=0.5, y=0.5) for _ in range(478)]
    contour = RIGHT_EYE_INDICES
    for k, index in enumerate(contour):
        t = k / (len(contour) - 1)
        x = x0 + (x1 - x0) * t
        y = y0 + (y1 - y0) * t + (lid_gap / 2) * np.sin(np.pi * t) * (1 if k % 2 else -1)
        marks[index] = SimpleNamespace(x=x / width, y=y / height)
    marks[contour[0]] = SimpleNamespace(x=x0 / width, y=y0 / height)
    marks[contour[-1]] = SimpleNamespace(x=x1 / width, y=y1 / height)
    return marks


def test_open_and_closed_eye_give_the_same_2_to_1_crop():
    frame = np.full((1200, 1920, 3), 100, np.uint8)
    corners = ((900, 500), (980, 500))  # 80 px eye
    open_crop, _ = crop_eye_region(frame, _landmarks(1920, 1200, corners, 30), RIGHT_EYE_INDICES)
    closed_crop, _ = crop_eye_region(frame, _landmarks(1920, 1200, corners, 2), RIGHT_EYE_INDICES)
    assert open_crop.shape == closed_crop.shape == (60, 120, 3)  # 80 * 1.5 = 120 wide, half as high


def test_crop_scales_with_eye_width_and_keeps_aspect():
    frame = np.zeros((1200, 1920, 3), np.uint8)
    for eye_width in (30, 57, 80, 143):
        crop, points = crop_eye_region(frame, _landmarks(1920, 1200, ((800, 600), (800 + eye_width, 600)), 10),
                                       RIGHT_EYE_INDICES)
        assert crop.shape[1] == 2 * crop.shape[0]
        assert abs(crop.shape[1] - 1.5 * eye_width) <= 2
        assert points[:, 0].min() >= 0 and points[:, 0].max() < crop.shape[1]


def test_window_outside_the_frame_is_black_and_keeps_its_size():
    frame = np.full((400, 600, 3), 200, np.uint8)
    crop, _ = crop_eye_region(frame, _landmarks(600, 400, ((2, 10), (82, 10)), 20), RIGHT_EYE_INDICES)
    assert crop.shape == (60, 120, 3)
    assert crop[0, 0].max() == 0 and crop[-1, -1].max() == 200
