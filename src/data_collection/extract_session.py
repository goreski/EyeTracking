"""Turn a recorded session into per-frame features, eye crops and labels.

    python src\\data_collection\\extract_session.py data\\sessions\\S01\\session_1

Each frame is mirrored exactly as the live system mirrors it and passed through
the same perception stage (pipeline.DriverMonitoringPipeline.perceive), so the
cached features and crops are what the running system would have seen. Writes
<session>/extracted/:
    frames.csv     one row per frame: time, protocol labels, raw head/EAR features
    landmarks.npy  float32 (frames, 478, 3) in pixel units, NaN where no face
    patches/       <frame>_ml.png and <frame>_mr.png: crops of the mesh-left/right eye
    patches.csv    one row per crop, in the manifest format of evaluation.splits

Eye naming: MediaPipe's "left"/"right" landmark sets ("mesh_left"/"mesh_right",
what the runtime calls left/right) are mapped to the participant's anatomical
eyes per frame from their image position: in a mirrored frame the participant's
left eye appears on the left.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
from pathlib import Path
import shutil
import sys

import cv2
import numpy as np

SRC = Path(__file__).resolve().parents[1]
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from detector import EYE_CROP_ASPECT, EYE_CROP_MARGIN, LEFT_EYE_INDICES, RIGHT_EYE_INDICES, calculate_ear
from evaluation.provenance import collect_provenance
from pipeline import DriverMonitoringPipeline
from data_collection.session_video import SessionVideo

# Same six-point EAR sets as metrics.extract_raw_features, per mesh eye.
MESH_LEFT_EAR = [386, 387, 374, 373, 362, 263]
MESH_RIGHT_EAR = [159, 160, 145, 144, 33, 133]
# A frame labelled open whose EAR falls below this fraction of the session's
# open-eye median is flagged as a likely blink, for label cleaning only.
BLINK_EAR_FRACTION = 0.7
# Spoken cues that only announce what comes next don't change what the participant is doing.
ANNOUNCE_SCENARIOS = {"zone_announce", "closure_announce"}
LABEL_COLUMNS = ("left_class", "right_class", "left_state", "right_state")
FEATURE_COLUMNS = ("ear", "vertical_x", "vertical_y", "vertical_z", "forward_x", "forward_y", "forward_z")


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("session", type=Path)
    parser.add_argument("--patch-stride", type=int, default=1, help="Save crops of every n-th frame (features: every frame).")
    parser.add_argument("--overwrite", action="store_true")
    return parser.parse_args()


def effective_margin(segment: dict) -> float:
    """Seconds at the start of a segment whose labels aren't trusted: the
    protocol's margin, or until the spoken cue has finished if that is later."""
    margin = float(segment.get("margin_s") or 0.0)
    if segment["scenario"] not in ANNOUNCE_SCENARIOS and segment.get("speech_s"):
        margin = max(margin, float(segment["speech_s"]) + 0.3)
    return margin


def frame_labels(segment: dict, t_s: float) -> dict:
    return {
        "scenario": segment["scenario"],
        "zone": segment.get("zone") or "",
        "sunglasses_on": int(bool(segment.get("sunglasses_on"))),
        "in_margin": int(t_s < segment["start_s"] + effective_margin(segment) or bool(segment.get("incomplete"))),
        **{column: segment.get(column) or "" for column in LABEL_COLUMNS},
    }


def _eye_center_x(landmarks: np.ndarray, indices: list[int]) -> float:
    return float(landmarks[indices, 0].mean())


def extract(session: Path, patch_stride: int = 1, overwrite: bool = False) -> Path:
    meta = json.loads((session / "session.json").read_text(encoding="utf-8"))
    segments = json.loads((session / "segments.json").read_text(encoding="utf-8"))
    with (session / "frames.csv").open(newline="", encoding="utf-8") as handle:
        frame_rows = list(csv.DictReader(handle))

    out = session / "extracted"
    if out.exists():
        if not overwrite:
            raise SystemExit(f"{out} exists; pass --overwrite to redo the extraction.")
        shutil.rmtree(out)
    (out / "patches").mkdir(parents=True)

    capture = SessionVideo(session, meta)

    pipeline = DriverMonitoringPipeline(eye_model=None)
    rows, patches, all_landmarks = [], [], []
    for position, frame_row in enumerate(frame_rows):
        ok, frame = capture.read()
        if not ok:
            print(f"[WARNING] Video ended after {position} frames; frames.csv lists {len(frame_rows)}.")
            break
        frame = cv2.flip(frame, 1)  # as the live system does
        perception = pipeline.perceive(frame)

        frame_index = int(frame_row["frame_index"])
        t_s = float(frame_row["t_s"])
        segment = segments[int(frame_row["segment_index"])]
        row = {"frame_index": frame_index, "t_s": t_s, "segment_index": int(frame_row["segment_index"]),
               **frame_labels(segment, t_s), "face_found": int(perception.face_found)}

        landmarks = np.full((478, 3), np.nan, dtype=np.float32)
        mesh_left_is_left = None
        if perception.face_found:
            height, width = frame.shape[:2]
            face = perception.landmarks_result.multi_face_landmarks[0].landmark
            landmarks = np.array([[p.x * width, p.y * height, p.z * width] for p in face], dtype=np.float32)
            mesh_left_is_left = _eye_center_x(landmarks, LEFT_EYE_INDICES) < _eye_center_x(landmarks, RIGHT_EYE_INDICES)
            row["ear_mesh_left"] = calculate_ear(landmarks.tolist(), MESH_LEFT_EAR)
            row["ear_mesh_right"] = calculate_ear(landmarks.tolist(), MESH_RIGHT_EAR)
        all_landmarks.append(landmarks)

        if perception.raw_features is not None:
            row.update(dict(zip(FEATURE_COLUMNS, map(float, perception.raw_features))))

        # Protocol labels are anatomical; attach them to the mesh eyes too.
        if mesh_left_is_left is not None:
            mesh_sides = {"mesh_left": "left" if mesh_left_is_left else "right",
                          "mesh_right": "right" if mesh_left_is_left else "left"}
            row["mesh_left_anatomical"] = mesh_sides["mesh_left"]
            for mesh, side in mesh_sides.items():
                row[f"{mesh}_class"] = row[f"{side}_class"]
                row[f"{mesh}_state"] = row[f"{side}_state"]

            if position % patch_stride == 0:
                for mesh, crop in (("mesh_left", perception.left_crop), ("mesh_right", perception.right_crop)):
                    if crop is None or crop.size == 0:
                        continue
                    name = f"{frame_index:06d}_{'ml' if mesh == 'mesh_left' else 'mr'}.png"
                    path = out / "patches" / name
                    cv2.imwrite(str(path), crop)
                    patches.append({
                        "source": "own",
                        "subject": meta["subject"],
                        "session": meta["session"],
                        "frame_id": frame_index,
                        "t_s": t_s,
                        "eye": mesh,
                        "side": mesh_sides[mesh],
                        "label": row[f"{mesh}_class"],
                        "state": row[f"{mesh}_state"],
                        "scenario": row["scenario"],
                        "segment_index": row["segment_index"],
                        "in_margin": row["in_margin"],
                        "path": f"patches/{name}",
                        "content_hash": hashlib.sha1(path.read_bytes()).hexdigest(),
                    })
        rows.append(row)
        if position % 500 == 0:
            print(f"[INFO] frame {position}/{len(frame_rows)}")
    capture.release()

    _flag_blinks(rows, patches)

    np.save(out / "landmarks.npy", np.stack(all_landmarks) if all_landmarks else np.zeros((0, 478, 3), np.float32))
    _write_csv(out / "frames.csv", rows)
    _write_csv(out / "patches.csv", patches)
    (out / "extraction.json").write_text(json.dumps({
        "eye_crop": {"method": "fixed aspect, centred on the eye corners", "aspect": EYE_CROP_ASPECT,
                     "margin_per_side": EYE_CROP_MARGIN, "stored_at": "full camera resolution"},
        "patch_stride": patch_stride,
        "provenance": collect_provenance(SRC.parent, seed=0),
    }, indent=2), encoding="utf-8")
    found = sum(r["face_found"] for r in rows)
    print(f"[SUCCESS] {len(rows)} frames ({found} with a face), {len(patches)} eye crops -> {out}")
    return out


def _flag_blinks(rows: list[dict], patches: list[dict]) -> None:
    """Marks frames labelled open in which either eye's EAR dips far below its
    open-eye median: likely blinks, i.e. likely label noise in open segments."""
    medians = {}
    for mesh in ("mesh_left", "mesh_right"):
        values = [r[f"ear_{mesh}"] for r in rows
                  if f"ear_{mesh}" in r and r.get(f"{mesh}_class") == "open_visible" and not r["in_margin"]]
        medians[mesh] = float(np.median(values)) if values else None

    for row in rows:
        row["blink_suspect"] = int(any(
            medians[mesh] is not None
            and row.get(f"{mesh}_class") == "open_visible"
            and f"ear_{mesh}" in row
            and row[f"ear_{mesh}"] < BLINK_EAR_FRACTION * medians[mesh]
            for mesh in medians
        ))
    suspect = {r["frame_index"] for r in rows if r["blink_suspect"]}
    for patch in patches:
        patch["blink_suspect"] = int(patch["frame_id"] in suspect)


def _write_csv(path: Path, rows: list[dict]) -> None:
    columns = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=columns)
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    arguments = parse_arguments()
    extract(arguments.session, arguments.patch_stride, arguments.overwrite)
