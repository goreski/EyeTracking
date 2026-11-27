"""Record one participant session following the scripted protocol (protocol.py).

    python src\\data_collection\\record_session.py --subject S01 --consent-confirmed
    python src\\data_collection\\record_session.py --subject S00 --quick --consent-confirmed   (dry run)

Cues are spoken (Windows speech synthesis, or your own recordings with
--cue-audio-dir) so the participant can follow them while looking away from the
screen; a high tone means "do it now" and a low tone "back to the road". The
video is stored unmirrored, exactly as the camera delivers it; extraction mirrors
it the same way the live system does.

Writes data/sessions/<subject>/<session>/:
    video_000.avi    MJPG, split into parts below 1.5 GB (or video_000.mkv, FFV1, with --lossless)
    frames.csv       frame_index, t_s (seconds since start, taken when the frame arrived), segment_index
    segments.json    the resolved protocol with each segment's actual start/end time
    session.json     participant and recording metadata
Keys: SPACE continues at a pause, Q twice aborts (everything recorded so far is kept).
"""

from __future__ import annotations

import argparse
import csv
from datetime import datetime
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import time
import wave

import cv2
from dotenv import load_dotenv
import numpy as np

SRC = Path(__file__).resolve().parents[1]
load_dotenv(SRC.parent / ".env")  # USE_BASLER_CAMERA, BASLER_EXPOSURE_US, BASLER_GAIN
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from capture import open_capture
from data_collection.protocol import PROTOCOL_NAME, Segment, build_session, total_duration_s
from evaluation.provenance import collect_provenance

ROOT = SRC.parent
WINDOW = "DMS recording"
SPEECH_TAIL_S = 0.3  # a segment never ends before its spoken cue has finished, plus this


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--subject", required=True, help="Pseudonymous id such as S01. Never a name.")
    parser.add_argument("--session", default="1")
    parser.add_argument("--camera", type=int, default=0)
    parser.add_argument("--output", type=Path, default=ROOT / "data" / "sessions")
    parser.add_argument("--seed", type=int, default=None, help="Zone-order seed (default: derived from subject and session).")
    parser.add_argument("--quick", action="store_true", help="~5-minute dry run of the protocol.")
    parser.add_argument("--lossless", action="store_true", help="FFV1 instead of MJPG (several times larger).")
    parser.add_argument("--no-speech", action="store_true", help="Tones and on-screen text only.")
    parser.add_argument("--voice", default=None, help="Windows voice name, e.g. 'Microsoft Zira Desktop'.")
    parser.add_argument("--cue-audio-dir", type=Path, default=None,
                        help="Folder with your own <cue_id>.wav recordings (see --export-cues); used where present.")
    parser.add_argument("--export-cues", type=Path, default=None, help="Write the cue ids and texts to this CSV and exit.")
    parser.add_argument("--glasses", choices=("none", "clear"), default="none", help="Own glasses worn during recording.")
    parser.add_argument("--lighting", default="indoor", help="Free text, e.g. 'indoor', 'car daylight', 'car night IR'.")
    parser.add_argument("--setup", default="", help="Free text: car or mock-up, camera position, distance to face.")
    parser.add_argument("--notes", default="")
    parser.add_argument("--consent-confirmed", action="store_true",
                        help="Required: the participant has signed the consent form for this recording.")
    return parser.parse_args()


def cue_id(text: str) -> str:
    return hashlib.sha1(text.encode("utf-8")).hexdigest()[:8]


def default_seed(subject: str, session: str) -> int:
    return int(hashlib.sha1(f"{subject}:{session}".encode("utf-8")).hexdigest()[:8], 16)


# ------------------------------------------------------------------ audio

def _write_tone(path: Path, frequency: float, seconds: float = 0.18, rate: int = 22050) -> None:
    t = np.arange(int(rate * seconds)) / rate
    envelope = np.minimum(1.0, np.minimum(t, seconds - t) / 0.01)  # 10 ms fade in/out, no clicks
    samples = (0.6 * 32767 * envelope * np.sin(2 * np.pi * frequency * t)).astype(np.int16)
    with wave.open(str(path), "wb") as handle:
        handle.setnchannels(1)
        handle.setsampwidth(2)
        handle.setframerate(rate)
        handle.writeframes(samples.tobytes())


def _wav_seconds(path: Path) -> float:
    with wave.open(str(path), "rb") as handle:
        return handle.getnframes() / float(handle.getframerate())


_SPEAK_SCRIPT = r"""
param([string]$jobs, [string]$voice)
Add-Type -AssemblyName System.Speech
$s = New-Object System.Speech.Synthesis.SpeechSynthesizer
if ($voice) { $s.SelectVoice($voice) }
foreach ($job in (Get-Content -Raw -Encoding UTF8 $jobs | ConvertFrom-Json)) {
    $s.SetOutputToWaveFile($job.path)
    $s.Speak($job.text)
}
$s.SetOutputToNull()
$s.Dispose()
"""


def _synthesize(texts: dict[str, str], directory: Path, voice: str | None) -> None:
    """Windows speech synthesis of {cue_id: text} into directory/<cue_id>.wav."""
    with tempfile.TemporaryDirectory() as temporary:
        script = Path(temporary) / "speak.ps1"
        jobs = Path(temporary) / "jobs.json"
        script.write_text(_SPEAK_SCRIPT, encoding="utf-8")
        jobs.write_text(
            json.dumps([{"text": text, "path": str(directory / f"{cid}.wav")} for cid, text in texts.items()]),
            encoding="utf-8",
        )
        command = ["powershell", "-NoProfile", "-ExecutionPolicy", "Bypass", "-File", str(script), "-jobs", str(jobs)]
        if voice:
            command += ["-voice", voice]
        subprocess.run(command, check=True, capture_output=True, timeout=300)


class CuePlayer:
    """Plays a cue's audio asynchronously; durations are known up front."""

    def __init__(self, segments: list[Segment], directory: Path, speech: bool, voice: str | None, own_audio: Path | None):
        import winsound

        self._winsound = winsound
        directory.mkdir(parents=True, exist_ok=True)
        self.paths: dict[str, Path] = {}

        _write_tone(directory / "go.wav", 1000.0)
        _write_tone(directory / "back.wav", 520.0)
        self.paths["go"], self.paths["back"] = directory / "go.wav", directory / "back.wav"

        texts = {cue_id(s.cue): s.cue for s in segments if s.cue}
        to_synthesize = {}
        for cid, text in texts.items():
            own = own_audio / f"{cid}.wav" if own_audio else None
            if own is not None and own.is_file():
                self.paths[cid] = own
            elif speech:
                to_synthesize[cid] = text
                self.paths[cid] = directory / f"{cid}.wav"
        if to_synthesize:
            print(f"[INFO] Synthesising {len(to_synthesize)} spoken cues...")
            _synthesize(to_synthesize, directory, voice)

        self.seconds = {key: _wav_seconds(path) for key, path in self.paths.items()}

    def speech_seconds(self, segment: Segment) -> float:
        return self.seconds.get(cue_id(segment.cue), 0.0) if segment.cue else 0.0

    def play(self, segment: Segment) -> None:
        key = segment.beep if segment.beep else (cue_id(segment.cue) if segment.cue else None)
        if key in self.paths:
            flags = self._winsound.SND_FILENAME | self._winsound.SND_ASYNC
            self._winsound.PlaySound(str(self.paths[key]), flags)


# ---------------------------------------------------------------- display

def _wrap(text: str, width_px: int, scale: float, thickness: int) -> list[str]:
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if cv2.getTextSize(candidate, cv2.FONT_HERSHEY_SIMPLEX, scale, thickness)[0][0] > width_px and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    return lines + ([current] if current else [])


# Cue text shown on screen, by cue id; filled from <cue-audio-dir>/cues.json (e.g. Croatian).
DISPLAY_TEXT: dict[str, str] = {}
TONE_TEXT = {"go": "NOW", "back": "Back to the road"}
_FONT_PATH = Path("C:/Windows/Fonts/arial.ttf")


def _draw_cue(canvas: np.ndarray, text: str) -> np.ndarray:
    """Large cue text; through Pillow and Arial when available, since OpenCV's
    built-in fonts cannot draw letters such as č, ć, š, ž or đ."""
    try:
        from PIL import Image, ImageDraw, ImageFont

        font = ImageFont.truetype(str(_FONT_PATH), 56)
    except (ImportError, OSError):
        for row, line in enumerate(_wrap(text, 1180, 1.6, 3)):
            cv2.putText(canvas, line, (50, 120 + row * 70), cv2.FONT_HERSHEY_SIMPLEX, 1.6, (255, 255, 255), 3, cv2.LINE_AA)
        return canvas
    image = Image.fromarray(canvas)
    draw = ImageDraw.Draw(image)
    lines, current = [], ""
    for word in text.split():
        candidate = f"{current} {word}".strip()
        if draw.textlength(candidate, font=font) > 1180 and current:
            lines.append(current)
            current = word
        else:
            current = candidate
    for row, line in enumerate(lines + ([current] if current else [])):
        draw.text((50, 70 + row * 70), line, font=font, fill=(255, 255, 255))
    return np.asarray(image).copy()


def render(frame: np.ndarray, segment: Segment, index: int, count: int, remaining: float | None,
           elapsed: float, frames: int, fps: float, abort_armed: bool) -> np.ndarray:
    canvas = np.zeros((720, 1280, 3), dtype=np.uint8)
    if segment.cue:
        text = DISPLAY_TEXT.get(cue_id(segment.cue), segment.cue)
    else:
        text = TONE_TEXT.get(segment.beep, "")
    canvas = _draw_cue(canvas, text)

    status = "Press SPACE to continue" if remaining is None else f"{remaining:4.1f} s"
    cv2.putText(canvas, status, (50, 420), cv2.FONT_HERSHEY_SIMPLEX, 1.2, (0, 255, 255), 2, cv2.LINE_AA)
    info = f"REC  {elapsed / 60:4.1f} min  frame {frames}  {fps:4.1f} fps  segment {index + 1}/{count}  [{segment.scenario}]"
    cv2.circle(canvas, (60, 680), 10, (0, 0, 255), -1)
    cv2.putText(canvas, info, (80, 688), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (200, 200, 200), 1, cv2.LINE_AA)
    if abort_armed:
        cv2.putText(canvas, "Press Q again to abort", (50, 520), cv2.FONT_HERSHEY_SIMPLEX, 1.0, (0, 0, 255), 2, cv2.LINE_AA)

    # Mirrored preview for the experimenter, bottom right.
    preview = cv2.flip(cv2.resize(frame, (384, int(384 * frame.shape[0] / frame.shape[1]))), 1)
    h, w = preview.shape[:2]
    canvas[720 - h - 50:720 - 50, 1280 - w - 20:1280 - 20] = preview
    return canvas


# ------------------------------------------------------------------ main

PART_BYTES = 1_500_000_000  # OpenCV's AVI writer cannot close a file of several GB


class Recorder:
    """Writes the video as consecutive parts (video_000.avi, video_001.avi, ...), each
    below PART_BYTES, and the frame log, flushed every 30 frames so a crash loses little."""

    def __init__(self, directory: Path, first_frame: np.ndarray, lossless: bool, gray: bool):
        height, width = first_frame.shape[:2]
        self.directory = directory
        self.gray = gray
        self.lossless = lossless
        self.size = (width, height)
        self.parts: list[str] = []
        self.writer = None
        self._open_part()
        self.frames_file = (directory / "frames.csv").open("w", newline="", encoding="utf-8")
        self.frames = csv.writer(self.frames_file)
        self.frames.writerow(("frame_index", "t_s", "segment_index"))
        self.count = 0
        self.quality_fallbacks = 0

    def _open_part(self) -> None:
        if self.writer is not None:
            self.writer.release()
        path = self.directory / f"video_{len(self.parts):03d}.{'mkv' if self.lossless else 'avi'}"
        if self.lossless:
            self.writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 30.0, self.size, not self.gray)
        else:
            self.writer = cv2.VideoWriter(str(path), cv2.CAP_OPENCV_MJPEG, cv2.VideoWriter_fourcc(*"MJPG"),
                                          30.0, self.size, True)
            self.writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
        if not self.writer.isOpened():
            raise RuntimeError(f"Could not open a video writer for {path}")
        self.video_path = path
        self.parts.append(path.name)

    def write(self, frame: np.ndarray, t_s: float, segment_index: int) -> None:
        if self.count and self.count % 30 == 0:
            self.frames_file.flush()
            if self.video_path.stat().st_size > PART_BYTES:
                self._open_part()
        if self.lossless:
            self.writer.write(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if self.gray else frame)
        else:
            # Always 3-channel: OpenCV 5.0's built-in MJPEG encoder fails on most real
            # single-channel frames at quality >= 90 (put_bits assertion), never on BGR.
            # A mono frame is stored with three equal channels; nothing is lost.
            try:
                self.writer.write(frame)
            except cv2.error:
                self.quality_fallbacks += 1
                self.writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 80)
                self.writer.write(frame)
                self.writer.set(cv2.VIDEOWRITER_PROP_QUALITY, 95)
        self.frames.writerow((self.count, f"{t_s:.4f}", segment_index))
        self.count += 1

    def close(self) -> None:
        self.writer.release()
        self.frames_file.close()


def _camera_settings(capture) -> dict:
    """Exposure, gain and frame rate as the camera reports them, for session.json."""
    camera = getattr(capture, "camera", None)
    if camera is None:
        return {}
    settings = {}
    for name in ("ExposureAuto", "ExposureTime", "GainAuto", "Gain", "ResultingFrameRate"):
        try:
            settings[name] = getattr(camera, name).GetValue()
        except Exception:  # node missing on this model
            pass
    return settings


def _is_gray(frame: np.ndarray) -> bool:
    return frame.ndim == 3 and np.array_equal(frame[..., 0], frame[..., 1]) and np.array_equal(frame[..., 1], frame[..., 2])


def record(arguments: argparse.Namespace) -> Path:
    seed = arguments.seed if arguments.seed is not None else default_seed(arguments.subject, arguments.session)
    segments = build_session(seed, quick=arguments.quick)

    if arguments.export_cues:
        with arguments.export_cues.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.writer(handle)
            writer.writerow(("cue_id", "text"))
            for text in dict.fromkeys(s.cue for s in segments if s.cue):
                writer.writerow((cue_id(text), text))
        print(f"[SUCCESS] Cue list written to {arguments.export_cues}")
        return arguments.export_cues

    if not arguments.consent_confirmed:
        raise SystemExit("Refusing to record: confirm the signed consent form with --consent-confirmed.")

    directory = arguments.output / arguments.subject / f"session_{arguments.session}"
    if directory.exists() and any(directory.iterdir()):
        raise SystemExit(f"{directory} already holds a recording. Use another --session.")
    directory.mkdir(parents=True, exist_ok=True)

    print(f"[INFO] Protocol {PROTOCOL_NAME}, {len(segments)} segments, ~{total_duration_s(segments) / 60:.1f} min plus pauses.")
    player = CuePlayer(segments, directory / "cues", speech=not arguments.no_speech,
                       voice=arguments.voice, own_audio=arguments.cue_audio_dir)
    if arguments.cue_audio_dir and (arguments.cue_audio_dir / "cues.json").is_file():
        DISPLAY_TEXT.update(json.loads((arguments.cue_audio_dir / "cues.json").read_text(encoding="utf-8")))
        TONE_TEXT.update({"go": "SADA", "back": "Natrag na cestu"})
        missing = {cue_id(s.cue) for s in segments if s.cue} - set(DISPLAY_TEXT)
        if missing:
            raise SystemExit(f"{len(missing)} cues have no recording in {arguments.cue_audio_dir}; "
                             "run make_cues_hr.py again.")

    capture = open_capture(arguments.camera)
    if not capture.isOpened():
        raise SystemExit(f"Could not open camera {arguments.camera}.")
    ok, frame = capture.read()
    if not ok:
        capture.release()
        raise SystemExit("Could not read a first frame from the camera.")
    recorder = Recorder(directory, frame, arguments.lossless, gray=_is_gray(frame))

    started_at = datetime.now().astimezone()
    resolved = []
    aborted = False
    abort_armed = False
    t0 = time.monotonic()
    fps, last_frame_t = 0.0, None
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    try:
        for index, segment in enumerate(segments):
            segment_start = time.monotonic() - t0
            player.play(segment)
            speech = player.speech_seconds(segment)
            planned = None if segment.duration_s is None else max(segment.duration_s, speech + SPEECH_TAIL_S)
            continue_pressed = False

            while True:
                ok, frame = capture.read()
                if not ok:
                    raise RuntimeError("Camera stopped delivering frames.")
                t = time.monotonic() - t0
                recorder.write(frame, t, index)
                if last_frame_t is not None and t > last_frame_t:
                    fps = 0.9 * fps + 0.1 / (t - last_frame_t) if fps else 1.0 / (t - last_frame_t)
                last_frame_t = t

                remaining = None if planned is None else planned - (t - segment_start)
                cv2.imshow(WINDOW, render(frame, segment, index, len(segments), remaining, t,
                                          recorder.count, fps, abort_armed))
                key = cv2.waitKey(1) & 0xFF
                if key == ord("q"):
                    if abort_armed:
                        raise KeyboardInterrupt
                    abort_armed = True
                elif key != 255:
                    abort_armed = False
                if key == ord(" "):
                    continue_pressed = True

                if (planned is None and continue_pressed) or (planned is not None and remaining <= 0):
                    break

            resolved.append({**segment.to_dict(), "index": index, "start_s": round(segment_start, 4),
                             "end_s": round(time.monotonic() - t0, 4), "speech_s": round(speech, 3),
                             "cue_id": cue_id(segment.cue) if segment.cue else None})
    except KeyboardInterrupt:
        aborted = True
        print("[WARNING] Recording aborted; keeping what was recorded.")
    finally:
        end_t = time.monotonic() - t0
        if aborted and len(resolved) < len(segments):
            current = segments[len(resolved)]
            resolved.append({**current.to_dict(), "index": len(resolved), "start_s": resolved[-1]["end_s"] if resolved else 0.0,
                             "end_s": round(end_t, 4), "speech_s": None, "cue_id": cue_id(current.cue) if current.cue else None,
                             "incomplete": True})
        recorder.frames_file.flush()
        camera_settings = _camera_settings(capture)
        capture.release()
        cv2.destroyAllWindows()

        (directory / "segments.json").write_text(json.dumps(resolved, indent=2), encoding="utf-8")
        session = {
            "subject": arguments.subject,
            "session": arguments.session,
            "protocol": PROTOCOL_NAME,
            "quick": arguments.quick,
            "seed": seed,
            "started_at": started_at.isoformat(timespec="seconds"),
            "duration_s": round(end_t, 2),
            "frames": recorder.count,
            "mean_fps": round(recorder.count / end_t, 2) if end_t > 0 else None,
            "aborted": aborted,
            "video": recorder.parts,
            "video_gray": recorder.gray,
            "jpeg_quality_fallbacks": recorder.quality_fallbacks,
            "frame_size": list(recorder.size),
            "stored_mirrored": False,
            "camera": "basler" if type(capture).__name__ == "BaslerCameraCapture" else f"opencv:{arguments.camera}",
            "camera_settings": camera_settings,
            "glasses": arguments.glasses,
            "lighting": arguments.lighting,
            "setup": arguments.setup,
            "notes": arguments.notes,
            "consent_confirmed": True,
            "speech": "none" if arguments.no_speech else (arguments.voice or "windows-default"),
            "provenance": collect_provenance(ROOT, seed=seed),
        }
        (directory / "session.json").write_text(json.dumps(session, indent=2), encoding="utf-8")
        recorder.close()  # last, so a failure here cannot lose the metadata
        print(f"[SUCCESS] {recorder.count} frames in {end_t / 60:.1f} min -> {directory}")
    return directory


if __name__ == "__main__":
    record(parse_arguments())
