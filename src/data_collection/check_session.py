"""Quality check of recorded and extracted sessions, to run after every participant.

    python src\\data_collection\\check_session.py data\\sessions\\S01\\session_1
    python src\\data_collection\\check_session.py "data\\sessions\\*\\session_*"     (all, plus dataset totals)

For each session it checks that the recording is usable and that the participant
followed the script, prints PASS / WARN / FAIL per check, and writes
<session>/extracted/qc.json and qc_contact_sheet.png (sample eye crops per label,
for a ten-second visual check). Exit code 1 if any session has a FAIL.

Checks:
    recording     not aborted, not a --quick dry run, video and frame log agree
    frame rate    mean fps, and dropped frames (gaps > 2.5x the median interval)
    face          face found in the frames that matter
    eye mapping   MediaPipe's left eye maps to the same anatomical eye throughout
    closures      eyes really closed when told to: EAR clearly lower than when open
    glances       the head really moved for zone glances, left and right mirror on opposite sides
    blinks        share of "open" frames flagged as likely blinks
    labels        eye crops per class available for the classifier
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from collections import Counter, defaultdict
from pathlib import Path
import sys

import cv2
import numpy as np

CLASSES = ("open_visible", "closed", "occluded", "sunglasses")
# Scenarios where losing the face is expected and not a quality problem.
FACE_EXEMPT = {"setup", "pause", "end", "cover_both", "turn_left", "turn_right"}

# Thresholds
MIN_FPS, GOOD_FPS = 20.0, 25.0
MAX_DROPPED_SHARE = 0.01
MIN_FACE_RATE, GOOD_FACE_RATE = 0.90, 0.95
MAX_CLOSED_EAR_RATIO = 0.75   # median EAR closed / median EAR open
MIN_GLANCE_DEGREES = 3.0      # head rotation below which a glance counts as "eyes only"
MAX_BLINK_SHARE = 0.15
TARGET_CROPS = {"open_visible": 4000, "closed": 250, "occluded": 450, "sunglasses": 1000}  # per participant, every 5th frame


class Report:
    def __init__(self, name: str):
        self.name = name
        self.items: list[dict] = []
        self.values: dict = {}

    def add(self, status: str, check: str, message: str) -> None:
        self.items.append({"status": status, "check": check, "message": message})

    @property
    def verdict(self) -> str:
        statuses = {i["status"] for i in self.items}
        return "FAIL" if "FAIL" in statuses else ("WARN" if "WARN" in statuses else "PASS")

    def print(self) -> None:
        print(f"\n=== {self.name}: {self.verdict}")
        for item in self.items:
            print(f"  [{item['status']:4s}] {item['check']:11s} {item['message']}")


def _read_csv(path: Path) -> list[dict]:
    with path.open(newline="", encoding="utf-8") as handle:
        return list(csv.DictReader(handle))


def _float(row: dict, key: str) -> float | None:
    value = row.get(key, "")
    return float(value) if value not in ("", None) else None


def check(session: Path) -> Report:
    report = Report(str(session))
    required = ["session.json", "segments.json", "frames.csv", "extracted/frames.csv", "extracted/patches.csv"]
    missing = [name for name in required if not (session / name).is_file()]
    if missing:
        hint = " (run extract_session.py first)" if any(m.startswith("extracted") for m in missing) else ""
        report.add("FAIL", "files", f"missing {', '.join(missing)}{hint}")
        return report

    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    raw_frames = _read_csv(session / "frames.csv")
    frames = _read_csv(session / "extracted" / "frames.csv")
    patches = _read_csv(session / "extracted" / "patches.csv")
    report.values.update(subject=meta["subject"], session=meta["session"], frames=len(frames))

    _check_recording(report, meta, raw_frames, frames)
    _check_frame_rate(report, raw_frames)
    _check_face(report, frames)
    _check_eye_mapping(report, frames)
    _check_closures(report, frames)
    _check_glances(report, frames)
    _check_blinks(report, frames)
    _check_labels(report, patches)
    _contact_sheet(session, patches, report)

    out = session / "extracted" / "qc.json"
    out.write_text(json.dumps({"verdict": report.verdict, "checks": report.items, "values": report.values}, indent=2),
                   encoding="utf-8")
    return report


def _check_recording(report: Report, meta: dict, raw_frames: list, frames: list) -> None:
    problems = []
    if meta.get("aborted"):
        problems.append("aborted early")
    if meta.get("quick"):
        problems.append("--quick dry run, not part of the dataset")
    if problems:
        report.add("WARN", "recording", "; ".join(problems))
    else:
        report.add("PASS", "recording", f"complete, {meta.get('duration_s', 0) / 60:.1f} min, camera {meta.get('camera')}")
    if len(frames) != len(raw_frames):
        report.add("WARN", "recording", f"video gave {len(frames)} frames, frame log lists {len(raw_frames)}")


def _check_frame_rate(report: Report, raw_frames: list) -> None:
    t = np.array([float(r["t_s"]) for r in raw_frames])
    if len(t) < 2:
        report.add("FAIL", "frame rate", "fewer than 2 frames")
        return
    dt = np.diff(t)
    fps = (len(t) - 1) / (t[-1] - t[0])
    dropped = dt > 2.5 * np.median(dt)
    share = float(dropped.mean())
    report.values.update(mean_fps=fps, dropped_share=share, max_gap_s=float(dt.max()))
    status = "FAIL" if fps < MIN_FPS else ("WARN" if fps < GOOD_FPS or share > MAX_DROPPED_SHARE else "PASS")
    report.add(status, "frame rate", f"{fps:.1f} fps, {share:.1%} gaps > 2.5x normal, longest gap {dt.max() * 1000:.0f} ms")


def _check_face(report: Report, frames: list) -> None:
    core = [f for f in frames if f["scenario"] not in FACE_EXEMPT]
    rate = sum(f["face_found"] == "1" for f in core) / max(len(core), 1)
    report.values["face_rate"] = rate
    status = "FAIL" if rate < MIN_FACE_RATE else ("WARN" if rate < GOOD_FACE_RATE else "PASS")
    worst = sorted(
        ((sum(f["face_found"] == "1" for f in group) / len(group), scenario)
         for scenario, group in _by(frames, "scenario").items()),
    )[:3]
    detail = ", ".join(f"{s} {r:.0%}" for r, s in worst)
    report.add(status, "face", f"found in {rate:.1%} of frames that need it (lowest: {detail})")


def _check_eye_mapping(report: Report, frames: list) -> None:
    sides = Counter(f["mesh_left_anatomical"] for f in frames if f.get("mesh_left_anatomical"))
    if not sides:
        report.add("FAIL", "eye mapping", "no frames with both eyes located")
        return
    majority, count = sides.most_common(1)[0]
    minority = 1 - count / sum(sides.values())
    status = "PASS" if minority < 0.01 else "WARN"
    report.add(status, "eye mapping", f"mesh-left = participant's {majority} eye in {1 - minority:.1%} of frames")


def _mean_ear(frame: dict) -> float | None:
    left, right = _float(frame, "ear_mesh_left"), _float(frame, "ear_mesh_right")
    return None if left is None or right is None else (left + right) / 2


def _check_closures(report: Report, frames: list) -> None:
    scored = [f for f in frames if f["in_margin"] == "0" and f["face_found"] == "1"]
    open_ear = [e for f in scored if f["scenario"] == "natural" and f.get("blink_suspect") != "1"
                for e in [_mean_ear(f)] if e is not None]
    if not open_ear:
        report.add("WARN", "closures", "no natural-driving frames to compare with")
        return
    reference = float(np.median(open_ear))
    ratios = []
    for _, group in _by([f for f in scored if f["scenario"] == "eyes_closed_long"], "segment_index").items():
        ears = [e for f in group for e in [_mean_ear(f)] if e is not None]
        if ears:
            ratios.append(float(np.median(ears)) / reference)
    if not ratios:
        report.add("WARN", "closures", "no long-closure frames found")
        return
    missed = sum(r > MAX_CLOSED_EAR_RATIO for r in ratios)
    report.values.update(closure_ear_ratios=ratios)
    status = "PASS" if missed == 0 else ("WARN" if missed <= 1 else "FAIL")
    report.add(status, "closures", f"{len(ratios) - missed}/{len(ratios)} long closures visibly closed "
                                   f"(EAR {np.median(ratios):.0%} of open; a closure counts if below {MAX_CLOSED_EAR_RATIO:.0%})")


def _forward(frame: dict) -> np.ndarray | None:
    values = [_float(frame, k) for k in ("forward_x", "forward_y", "forward_z")]
    if any(v is None for v in values):
        return None
    vector = np.array(values)
    return vector / np.linalg.norm(vector)


def _check_glances(report: Report, frames: list) -> None:
    scored = [f for f in frames if f["in_margin"] == "0" and f["face_found"] == "1"]
    road = [v for f in scored if f["scenario"] == "calibration" for v in [_forward(f)] if v is not None]
    if not road:
        report.add("WARN", "glances", "no calibration frames with a face")
        return
    reference = np.mean(road, axis=0)
    reference /= np.linalg.norm(reference)

    by_zone: dict[str, list[tuple[float, float]]] = defaultdict(list)
    for _, group in _by([f for f in scored if f["scenario"] == "zone_glance"], "segment_index").items():
        vectors = [v for f in group for v in [_forward(f)] if v is not None]
        if not vectors:
            continue
        mean = np.mean(vectors, axis=0)
        mean /= np.linalg.norm(mean)
        angle = float(np.degrees(np.arccos(np.clip(mean @ reference, -1, 1))))
        by_zone[group[0]["zone"]].append((angle, float(mean[0] - reference[0])))

    if not by_zone:
        report.add("WARN", "glances", "no zone-glance frames found")
        return
    medians = {zone: float(np.median([a for a, _ in values])) for zone, values in by_zone.items()}
    report.values["glance_degrees"] = medians
    small = [zone for zone, degrees in medians.items() if degrees < MIN_GLANCE_DEGREES]
    detail = ", ".join(f"{zone.split(' /')[0]} {deg:.0f} deg" for zone, deg in sorted(medians.items(), key=lambda x: x[1]))
    status = "WARN" if small else "PASS"
    message = f"median head rotation per zone: {detail}"
    if small:
        message += f" | under {MIN_GLANCE_DEGREES:.0f} deg, eyes-only glances: {', '.join(small)}"
    report.add(status, "glances", message)

    # Only meaningful when both mirror glances actually turned the head.
    left = [x for _, x in by_zone.get("Left Side Mirror", [])]
    right = [x for _, x in by_zone.get("Right Side Mirror", [])]
    turned = all(medians.get(z, 0.0) >= MIN_GLANCE_DEGREES for z in ("Left Side Mirror", "Right Side Mirror"))
    if left and right and turned and np.sign(np.median(left)) == np.sign(np.median(right)):
        report.add("WARN", "glances", "left and right mirror glances turned the head to the same side: check labels")


def _check_blinks(report: Report, frames: list) -> None:
    open_frames = [f for f in frames if f["in_margin"] == "0" and f.get("mesh_left_class") == "open_visible"
                   and f.get("mesh_right_class") == "open_visible"]
    if not open_frames:
        return
    share = sum(f.get("blink_suspect") == "1" for f in open_frames) / len(open_frames)
    report.values["blink_share"] = share
    status = "WARN" if share > MAX_BLINK_SHARE else "PASS"
    report.add(status, "blinks", f"{share:.1%} of open-eye frames flagged as likely blinks (left out of classifier data)")


def _usable(patch: dict) -> bool:
    return (patch["label"] in CLASSES and patch["in_margin"] == "0"
            and not (patch["label"] == "open_visible" and patch.get("blink_suspect") == "1"))


def _check_labels(report: Report, patches: list) -> None:
    counts = Counter(p["label"] for p in patches if _usable(p))
    thinned = {c: counts.get(c, 0) // 5 for c in CLASSES}
    report.values["crops_every_5th_frame"] = thinned
    short = [c for c in CLASSES if thinned[c] < 0.7 * TARGET_CROPS[c]]
    status = "WARN" if short else "PASS"
    detail = ", ".join(f"{c} {thinned[c]}" for c in CLASSES)
    report.add(status, "labels", f"classifier crops (every 5th frame): {detail}"
                                 + (f" | low: {', '.join(short)}" if short else ""))


def _contact_sheet(session: Path, patches: list, report: Report, per_row: int = 12) -> None:
    """One row of evenly spaced sample crops per label, for a quick visual check."""
    rows = []
    for label in CLASSES:
        candidates = [p for p in patches if p["label"] == label and _usable(p)]
        picks = [candidates[int(i)] for i in np.linspace(0, len(candidates) - 1, per_row)] if candidates else []
        tiles = []
        for patch in picks:
            image = cv2.imread(str(session / "extracted" / patch["path"]))
            tile = cv2.resize(image, (128, 64)) if image is not None else np.zeros((64, 128, 3), np.uint8)
            cv2.putText(tile, patch["side"][0].upper(), (3, 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 255), 1)
            tiles.append(tile)
        tiles += [np.zeros((64, 128, 3), np.uint8)] * (per_row - len(tiles))
        caption = np.zeros((64, 150, 3), np.uint8)
        cv2.putText(caption, label, (5, 36), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        rows.append(np.hstack([caption] + tiles))
    path = session / "extracted" / "qc_contact_sheet.png"
    cv2.imwrite(str(path), np.vstack(rows))
    report.values["contact_sheet"] = str(path)


def _by(rows: list, key: str) -> dict:
    groups = defaultdict(list)
    for row in rows:
        groups[row[key]].append(row)
    return groups


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("sessions", nargs="+", help="Session folders (globs allowed).")
    args = parser.parse_args()
    sessions = sorted({Path(m) for pattern in args.sessions for m in glob.glob(pattern)} |
                      {Path(p) for p in args.sessions if Path(p).is_dir()})
    if not sessions:
        print("No session folders matched.")
        return 1

    reports = [check(session) for session in sessions]
    for report in reports:
        report.print()
        if "contact_sheet" in report.values:
            print(f"  contact sheet: {report.values['contact_sheet']}")

    if len(reports) > 1:
        good = [r for r in reports if r.verdict != "FAIL" and "crops_every_5th_frame" in r.values]
        participants = {r.values["subject"] for r in good}
        totals = Counter()
        for r in good:
            totals.update(r.values["crops_every_5th_frame"])
        print(f"\n=== Dataset so far: {len(participants)} participants without FAIL "
              f"({len(reports)} sessions checked); target 12-15")
        print("  classifier crops: " + ", ".join(f"{c} {totals[c]}" for c in CLASSES))
    return 1 if any(r.verdict == "FAIL" for r in reports) else 0


if __name__ == "__main__":
    sys.exit(main())
