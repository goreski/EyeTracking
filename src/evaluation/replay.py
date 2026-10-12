"""Offline replay of recorded sessions through the decision pipeline, and the
metrics computed from it.

A session is replayed from its cached perception output (extract_session.py):
raw features per frame, plus the classifier's probabilities for each eye crop.
`pipeline.DriverMonitoringPipeline.step` then runs exactly as live, with the
recorded timestamps as its clock. Ground truth comes from the protocol labels;
frames inside a segment's margin (cue still playing, participant still moving)
are never scored.

Metrics are computed per subject; aggregation and significance tests across
subjects are in evaluation.stats.
"""

from __future__ import annotations

from collections import defaultdict
import csv
from dataclasses import dataclass, field
import hashlib
import json
from pathlib import Path

import numpy as np

from models.eye_quality import CLASS_NAMES, EyeQualityResult
from pipeline import DriverMonitoringPipeline, PipelineConfig
from spherical_gaze import DEFAULT_COCKPIT_AOIS
from state_monitor import EYE_STATE_UNKNOWN, EYES_CLOSED

FEATURES = ("ear", "vertical_x", "vertical_y", "vertical_z", "forward_x", "forward_y", "forward_z")
ZONE_CATEGORY = {aoi.name: aoi.category for aoi in DEFAULT_COCKPIT_AOIS}
DISTRACTION_ZONES = {name for name, category in ZONE_CATEGORY.items() if category == "distraction"}

# The method variants compared in the paper. "proposed" is the full framework.
METHODS = {
    "proposed": PipelineConfig(),
    "fusion_without_conformal": PipelineConfig(conformal_reliability=False),
    "drop_hidden_eye": PipelineConfig(eye_method="drop_hidden"),
    "average_both_eyes": PipelineConfig(eye_method="average"),
    "ear_threshold": PipelineConfig(eye_method="ear"),
    "angle_thresholds": PipelineConfig(head_method="thresholds"),
    "no_baseline_adaptation": PipelineConfig(adapt_baseline=False),
}
# Sensitivity of the fusion to the binocular agreement prior rho (0.5 = no information).
RHO_SENSITIVITY = {f"proposed_rho_{rho:g}": PipelineConfig(same_state_probability=rho)
                   for rho in (0.5, 0.7, 0.8, 0.9, 0.99)}
EYE_METHODS = ("proposed", "fusion_without_conformal", "drop_hidden_eye", "average_both_eyes", "ear_threshold")
HEAD_METHODS = ("proposed", "angle_thresholds", "no_baseline_adaptation")

LONG_CLOSURES = {"eyes_closed_long", "cover_left_closed", "cover_right_closed"}
SHORT_CLOSURES = {"eyes_closed_short"}
ALARM_GRACE_S = 0.5  # an alarm this soon after a segment ends still counts for it


# ------------------------------------------------------------------- loading

@dataclass
class Session:
    directory: Path
    meta: dict
    segments: list[dict]
    frames: list[dict]
    crops: dict[tuple[int, str], Path] = field(default_factory=dict)

    @property
    def subject(self) -> str:
        return self.meta["subject"]


def load_session(directory: Path) -> Session:
    extracted = directory / "extracted"
    with (extracted / "frames.csv").open(newline="", encoding="utf-8") as handle:
        frames = list(csv.DictReader(handle))
    crops = {}
    with (extracted / "patches.csv").open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            crops[(int(row["frame_id"]), row["eye"])] = extracted / row["path"]
    return Session(
        directory=directory,
        meta=json.loads((directory / "session.json").read_text(encoding="utf-8")),
        segments=json.loads((directory / "segments.json").read_text(encoding="utf-8")),
        frames=frames,
        crops=crops,
    )


def eye_probabilities(session: Session, model) -> dict[tuple[int, str], np.ndarray]:
    """Calibrated class probabilities for every crop, cached per model file and temperature."""
    import cv2

    key = hashlib.sha1(f"{model.model_path}:{model.temperature}".encode() + model.model_path.read_bytes()).hexdigest()[:10]
    cache = session.directory / "extracted" / f"probs_{key}.npz"
    if cache.is_file():
        stored = np.load(cache)
        return {(int(f), e): p for f, e, p in zip(stored["frame"], stored["eye"], stored["probs"])}

    probabilities = {}
    for (frame, eye), path in session.crops.items():
        result = model.predict(cv2.imread(str(path)))
        if result is not None:
            probabilities[(frame, eye)] = result.probabilities
    items = sorted(probabilities.items())
    np.savez(cache, frame=np.array([f for (f, _), _ in items]), eye=np.array([e for (_, e), _ in items]),
             probs=np.array([p for _, p in items]) if items else np.zeros((0, len(CLASS_NAMES))))
    return probabilities


# -------------------------------------------------------------------- replay

class _ProbabilitiesGiven:
    """Stands in for the classifier: replay passes probabilities to step() directly."""

    is_available = True


def replay(session: Session, probabilities: dict, config: PipelineConfig, q_hat: float | None = None) -> list[dict]:
    """Runs the decision pipeline over the session, from the calibration segment on.

    Returns one record per frame with the protocol labels and the pipeline's
    per-frame observations (before debouncing) and confirmed states (after).
    """
    pipeline = DriverMonitoringPipeline(eye_model=_ProbabilitiesGiven(), config=config)
    if q_hat is not None:
        pipeline.conformal_predictor.q_hat = float(q_hat)

    # Live, calibration starts when the app starts. In a recording, the
    # participant is told to look ahead and keep still in the calibration
    # segment, so replay starts there, once its margin has passed.
    start = next((i for i, f in enumerate(session.frames) if f["scenario"] == "calibration" and f["in_margin"] == "0"), None)
    if start is None:
        raise ValueError(f"{session.directory}: no usable calibration frames")

    records = []
    for frame in session.frames[start:]:
        index = int(frame["frame_index"])
        face_found = frame["face_found"] == "1"
        raw = np.array([float(frame[c]) for c in FEATURES]) if face_found and frame.get("ear") else None
        left = _quality(probabilities, index, "mesh_left")
        right = _quality(probabilities, index, "mesh_right")
        result = pipeline.step(face_found, raw, left, right, now=float(frame["t_s"]))

        record = {key: frame[key] for key in ("frame_index", "t_s", "segment_index", "scenario", "zone", "in_margin",
                                               "left_state", "right_state", "mesh_left_class", "mesh_right_class",
                                               "blink_suspect")
                  if key in frame}
        record["t_s"] = float(frame["t_s"])
        record["segment_index"] = int(frame["segment_index"])
        record["phase"] = result.phase
        record["closed_probability"] = result.closed_probability
        if result.state is not None:
            record["eye_observation"] = pipeline.state_monitor.eye_observation
            record["head_observation"] = pipeline.state_monitor.head_observation
            record["eye_state"] = result.state.eye_state
            record["head_state"] = result.state.head_state
            record["active_aoi"] = result.state.active_aoi
            record["is_safe_aoi"] = result.state.is_safe_aoi
        for side, quality, conformal in (("mesh_left", left, result.left_conformal),
                                         ("mesh_right", right, result.right_conformal)):
            if conformal is not None:
                record[f"{side}_set"] = conformal.prediction_set
            if quality is not None:
                record[f"{side}_probs"] = quality.probabilities
        records.append(record)
    return records


def _quality(probabilities: dict, frame: int, eye: str) -> EyeQualityResult | None:
    p = probabilities.get((frame, eye))
    return None if p is None else EyeQualityResult(probabilities=np.asarray(p, dtype=np.float64))


# ------------------------------------------------------------------- metrics

def _scored(records: list[dict]) -> list[dict]:
    return [r for r in records if r.get("in_margin") == "0" and r["phase"] == "tracking" and "eye_observation" in r]


def _truth_closed(record: dict) -> bool | None:
    states = {record.get("left_state"), record.get("right_state")}
    if states == {"closed"}:
        return True
    if states == {"open"}:
        return False
    return None


def _decision(record: dict) -> str:
    observation = record["eye_observation"]
    return "unknown" if observation == EYE_STATE_UNKNOWN else ("closed" if observation == EYES_CLOSED else "open")


VISIBLE_CLASSES = {"open_visible", "closed"}
HIDDEN_CLASSES = {"occluded", "sunglasses"}


def _visibility(record: dict) -> str | None:
    classes = [record.get("mesh_left_class"), record.get("mesh_right_class")]
    visible = sum(c in VISIBLE_CLASSES for c in classes)
    hidden = sum(c in HIDDEN_CLASSES for c in classes)
    if visible == 2:
        return "both_visible"
    if visible == 1 and hidden == 1:
        return "one_eye_covered"
    if hidden == 2:
        return "both_hidden"
    return None  # e.g. head turns, whose labels need manual review


def frame_eye_metrics(records: list[dict]) -> dict:
    """Per-frame eye-state decisions (before debouncing), by how many eyes the
    protocol says the camera can see. Likely natural blinks inside "open"
    segments are left out, as in the classifier data: their label is wrong."""
    conditions = {name: (lambda r, name=name: _visibility(r) == name and r.get("blink_suspect") != "1")
                  for name in ("both_visible", "one_eye_covered", "both_hidden")}
    out = {}
    for name, condition in conditions.items():
        rows = [r for r in _scored(records) if condition(r)]
        closed = [r for r in rows if _truth_closed(r) is True]
        opened = [r for r in rows if _truth_closed(r) is False]
        out[name] = {
            "frames": len(rows),
            "closed_frames": len(closed),
            "open_frames": len(opened),
            # Recall of closed eyes; an "unknown" decision counts as a miss.
            "closed_recall": _rate(closed, lambda r: _decision(r) == "closed"),
            "false_closed_rate": _rate(opened, lambda r: _decision(r) == "closed"),
            "unknown_rate": _rate(rows, lambda r: _decision(r) == "unknown"),
            "balanced_accuracy": _mean_or_none(
                _rate(closed, lambda r: _decision(r) == "closed"), _rate(opened, lambda r: _decision(r) == "open")
            ),
        }
    return out


def event_metrics(records: list[dict], segments: list[dict]) -> dict:
    """Debounced alarms per protocol event: detections, misses, latency, false alarms."""
    by_segment: dict[int, list[dict]] = defaultdict(list)
    for r in records:
        by_segment[r["segment_index"]].append(r)
    times = np.array([r["t_s"] for r in records])

    def window(segment):
        lo, hi = segment["start_s"], segment["end_s"] + ALARM_GRACE_S
        return [records[i] for i in np.nonzero((times >= lo) & (times <= hi))[0]]

    long_hits, latencies, short_false, distraction_hits, mirror_false = [], [], [], [], []
    for segment in segments:
        if segment["index"] not in by_segment:
            continue
        frames = window(segment)
        eye_alarm = [r for r in frames if r.get("eye_state") == EYES_CLOSED]
        if segment["scenario"] in LONG_CLOSURES:
            long_hits.append(bool(eye_alarm))
            if eye_alarm:
                latencies.append(eye_alarm[0]["t_s"] - segment["start_s"])
        elif segment["scenario"] in SHORT_CLOSURES:
            short_false.append(bool(eye_alarm))
        elif segment["scenario"] == "zone_glance" and segment.get("zone"):
            distracted = any(str(r.get("head_state", "")).startswith("Distracted") for r in frames)
            if segment["zone"] in DISTRACTION_ZONES:
                distraction_hits.append(distracted)
            else:
                mirror_false.append(distracted)

    # False alarms: rising edges of a confirmed alarm while the truth is "open"
    # and looking at the road, per hour of such time.
    open_road = [r for r in _scored(records) if _truth_closed(r) is False and r.get("zone") == "Windshield / Road Ahead"
                 and r["scenario"] in {"natural", "closure_recover", "zone_announce", "zone_return", "uncover", "turn_return"}]
    hours = _duration_hours(open_road)
    return {
        "long_closures": len(long_hits),
        "long_closure_detection_rate": _mean(long_hits),
        "detection_latency_s": _mean(latencies),
        "short_closures": len(short_false),
        "short_closure_false_alarm_rate": _mean(short_false),
        "eye_false_alarms_per_hour": _rising_edges(open_road, lambda r: r.get("eye_state") == EYES_CLOSED) / hours if hours else None,
        "distraction_glances": len(distraction_hits),
        "distraction_detection_rate": _mean(distraction_hits),
        "attentive_glances": len(mirror_false),
        "attentive_glance_false_alarm_rate": _mean(mirror_false),
        "head_false_alarms_per_hour": _rising_edges(open_road, lambda r: str(r.get("head_state", "")).startswith("Distracted")) / hours if hours else None,
        "open_road_hours": hours,
        # After a head turn the reading should return to attentive (baseline drift).
        "attentive_after_turn_rate": _rate([r for r in _scored(records) if r["scenario"] == "turn_return"],
                                           lambda r: r.get("head_observation") == "Attentive"),
    }


def zone_metrics(records: list[dict]) -> dict:
    """Frame-level zone accuracy where the participant was told where to look."""
    rows = [r for r in _scored(records) if r.get("zone") and r["scenario"] in {"zone_glance", "zone_return"}]
    per_zone: dict[str, list[bool]] = defaultdict(list)
    category_correct = []
    for r in rows:
        truth_safe = ZONE_CATEGORY[r["zone"]] != "distraction"
        if r.get("active_aoi") is not None:
            per_zone[r["zone"]].append(r["active_aoi"] == r["zone"])
            predicted_safe = bool(r.get("is_safe_aoi"))
        else:  # angle thresholds give no zone, only attentive vs distracted
            predicted_safe = r.get("head_observation") == "Attentive"
        category_correct.append(predicted_safe == truth_safe)
    zone_accuracy = {zone: _mean(hits) for zone, hits in sorted(per_zone.items())}
    return {
        "frames": len(rows),
        "zone_accuracy": zone_accuracy,
        "zone_macro_accuracy": _mean([v for v in zone_accuracy.values() if v is not None]) if zone_accuracy else None,
        "attentive_vs_distracted_accuracy": _mean(category_correct),
    }


def conformal_online_metrics(records: list[dict], q_hat: float, alpha: float, gamma: float = 0.005) -> dict:
    """Coverage of the per-eye conformal sets over time, with the fixed threshold
    and with Adaptive Conformal Inference updated from the protocol labels."""
    from conformal_prediction import ConformalEyePredictor

    aci = ConformalEyePredictor(alpha=alpha, default_quantile=q_hat, gamma=gamma)
    fixed_hits, aci_hits, aci_sizes, fixed_sizes = [], [], [], []
    for r in _scored(records):
        for side in ("mesh_left", "mesh_right"):
            label, prediction_set = r.get(f"{side}_class"), r.get(f"{side}_set")
            probs = r.get(f"{side}_probs")
            if label not in CLASS_NAMES or prediction_set is None or probs is None:
                continue
            fixed_hits.append(label in prediction_set)
            fixed_sizes.append(len(prediction_set))
            aci_set = aci.predict(EyeQualityResult(np.asarray(probs)))
            covered = label in aci_set.prediction_set
            aci_hits.append(covered)
            aci_sizes.append(aci_set.set_size)
            aci.adapt_online(covered)
    return {
        "crops": len(fixed_hits),
        "fixed_coverage": _mean(fixed_hits),
        "fixed_mean_set_size": _mean(fixed_sizes),
        "aci_coverage": _mean(aci_hits),
        "aci_mean_set_size": _mean(aci_sizes),
        "aci_final_q_hat": aci.q_hat,
    }


# ------------------------------------------------------------------- helpers

def _rate(rows, predicate):
    return None if not rows else sum(1 for r in rows if predicate(r)) / len(rows)


def _mean(values):
    values = [float(v) for v in values if v is not None]
    return None if not values else float(np.mean(values))


def _mean_or_none(a, b):
    return None if a is None or b is None else (a + b) / 2


def _duration_hours(rows: list[dict]) -> float:
    """Total time covered by these frames, from the gaps between consecutive frames (gaps > 0.5 s not counted)."""
    t = sorted(r["t_s"] for r in rows)
    gaps = np.diff(t) if len(t) > 1 else np.array([])
    return float(gaps[gaps < 0.5].sum()) / 3600.0


def _rising_edges(rows: list[dict], predicate) -> int:
    edges, previous = 0, False
    last_t = None
    for r in sorted(rows, key=lambda r: r["t_s"]):
        current = predicate(r)
        contiguous = last_t is not None and r["t_s"] - last_t < 0.5
        if current and not (previous and contiguous):
            edges += 1
        previous, last_t = current, r["t_s"]
    return edges
