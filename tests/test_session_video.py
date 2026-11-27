"""Recorder splits the video into parts; SessionVideo reads them back in order."""

import tempfile
from pathlib import Path

import numpy as np

import data_collection.record_session as record_session
from data_collection.session_video import SessionVideo


def test_parts_roll_over_and_read_back_in_order():
    original = record_session.PART_BYTES
    record_session.PART_BYTES = 200_000  # force several parts
    try:
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary)
            rng = np.random.default_rng(0)
            frames = [np.repeat(rng.integers(0, 256, (120, 160, 1), dtype=np.uint8), 3, axis=2) for _ in range(150)]
            for i, frame in enumerate(frames):
                frame[:20, :20] = i  # frame number, survives JPEG as a flat block
            recorder = record_session.Recorder(directory, frames[0], lossless=False, gray=True)
            for i, frame in enumerate(frames):
                recorder.write(frame, i / 30, 0)
            recorder.close()
            assert len(recorder.parts) > 1
            assert all((directory / name).is_file() for name in recorder.parts)

            video = SessionVideo(directory, {"video": recorder.parts})
            read_back = []
            while True:
                ok, frame = video.read()
                if not ok:
                    break
                read_back.append(int(round(frame[5:15, 5:15].mean())))
            video.release()
            assert read_back == list(range(150))
    finally:
        record_session.PART_BYTES = original


def test_single_name_from_older_sessions_is_accepted():
    from data_collection.session_video import video_parts
    assert video_parts(Path("s"), {"video": "video.avi"}) == [Path("s") / "video.avi"]
