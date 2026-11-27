"""Read a recorded session's video, which record_session.py writes as consecutive parts."""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np


def video_parts(session: Path, meta: dict) -> list[Path]:
    """session.json "video" is a list of part names; older sessions hold a single name."""
    names = meta["video"] if isinstance(meta["video"], list) else [meta["video"]]
    return [session / name for name in names]


class SessionVideo:
    """read() like cv2.VideoCapture, continuing from one part into the next."""

    def __init__(self, session: Path, meta: dict):
        self.parts = video_parts(session, meta)
        missing = [p for p in self.parts if not p.is_file()]
        if missing:
            raise SystemExit(f"Missing video part(s): {', '.join(str(p) for p in missing)}")
        self._next = 0
        self._capture = None
        self._open_next()

    def _open_next(self) -> bool:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        if self._next >= len(self.parts):
            return False
        path = self.parts[self._next]
        self._next += 1
        self._capture = cv2.VideoCapture(str(path))
        if not self._capture.isOpened():
            raise SystemExit(f"Could not open {path}")
        return True

    def read(self) -> tuple[bool, np.ndarray | None]:
        while self._capture is not None:
            ok, frame = self._capture.read()
            if ok:
                return True, frame
            if not self._open_next():
                break
        return False, None

    def release(self) -> None:
        if self._capture is not None:
            self._capture.release()
            self._capture = None
