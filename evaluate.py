"""Single entry point that produces every number reported for this project.

    python evaluate.py eye     [--data DIR] [--model-dir DIR] [--cal-split conf_cal] [--test-split test]
    python evaluate.py replay  SESSION_DIR... [--split-dir DIR] [--model-dir DIR]
    python evaluate.py latency [--video FILE | --camera N] [--frames 600]
    python evaluate.py aggregate REPORT...

eye      Eye-state classifier on a split folder: accuracy, per-class F1, calibration
         (ECE, NLL, Brier), split-conformal coverage; per subject when the split
         has a subject manifest (prepare_dataset.py --manifest).
replay   Replays recorded sessions (extract_session.py) through the decision
         pipeline for every method variant: eye-state decisions with one or both
         eyes hidden, alarms per protocol event, cockpit zones, and conformal
         coverage with and without ACI. One result per subject, with paired
         Wilcoxon tests against the proposed method and a Friedman test.
latency  Per-stage processing time of the live pipeline on a video or camera.
aggregate  Pools the per-fold eye and replay reports of a cross-validation run
         (run_cv.py): one value per subject, averaged over seeds, with the tests.

Each command writes a JSON report to reports/ containing the metrics AND the provenance
(git commit, dirty flag, package versions, file hashes, seed) needed to trace a figure in
the paper back to the code and data that produced it. Tables in the paper should be
generated from these reports, never typed by hand.
"""

from __future__ import annotations

import argparse
import csv
import glob
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parent
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

import numpy as np

from evaluation.metrics import (
    accuracy_with_ci,
    brier_score,
    conformal_coverage_and_size,
    expected_calibration_error,
    negative_log_likelihood,
    per_class_metrics,
    split_conformal_quantile,
)
from evaluation.provenance import collect_provenance, sha256_of_directory, sha256_of_file
from models.eye_quality import CLASS_NAMES, DEFAULT_CALIBRATION_PATH, DEFAULT_MODEL_PATH, EyeQualityModel

from pipeline import CONFORMAL_CALIBRATION_FILE as CONFORMAL_FILE


def _load_model(model_dir: Path | None) -> tuple[EyeQualityModel, Path, Path]:
    if model_dir is None:
        model = EyeQualityModel.from_environment()
        model_path, calibration_path = DEFAULT_MODEL_PATH, DEFAULT_CALIBRATION_PATH
    else:
        model_path, calibration_path = model_dir / "eye_quality.onnx", model_dir / "eye_quality_calibration.json"
        model = EyeQualityModel(model_path, temperature=EyeQualityModel._load_temperature(calibration_path))
    if not model.is_available:
        raise SystemExit(f"Eye-quality model unavailable: {model.load_error}")
    return model, model_path, calibration_path


def _write_report(out: Path, name: str, report: dict) -> Path:
    out.mkdir(parents=True, exist_ok=True)
    path = out / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2, default=_json_default), encoding="utf-8")
    return path


def _json_default(value):
    if isinstance(value, (np.floating, np.integer)):
        return value.item()
    if isinstance(value, (np.ndarray, tuple, set)):
        return list(value)
    raise TypeError(f"Not JSON serialisable: {type(value).__name__}")


# ------------------------------------------------------------------------ eye

def _load_split(model: EyeQualityModel, data: Path, split: str):
    import cv2

    probs, labels, paths, count_by_class = [], [], [], {}
    for index, name in enumerate(CLASS_NAMES):
        files = sorted((data / split / name).glob("*.jpg")) + sorted((data / split / name).glob("*.png"))
        count_by_class[name] = len(files)
        for path in files:
            result = model.predict(cv2.imread(str(path)))
            if result is None:
                raise RuntimeError(f"Model returned no prediction for {path}")
            probs.append(result.probabilities)
            labels.append(index)
            paths.append(path.resolve())
    if not labels:
        raise FileNotFoundError(f"No images found under {data / split}")
    return np.array(probs), np.array(labels), paths, count_by_class


def _untempered(probs: np.ndarray, temperature: float) -> np.ndarray:
    """Softmax probabilities at T = 1 from those at T: p_1 is proportional to p_T ** T."""
    logits = temperature * np.log(np.clip(probs, 1e-300, 1.0))
    logits -= logits.max(axis=1, keepdims=True)
    exp = np.exp(logits)
    return exp / exp.sum(axis=1, keepdims=True)


def _calibration_metrics(probs: np.ndarray, labels: np.ndarray) -> dict:
    return {"ece": expected_calibration_error(probs, labels), "nll": negative_log_likelihood(probs, labels),
            "brier": brier_score(probs, labels)}


def _subjects_by_path(data: Path) -> dict[Path, str] | None:
    manifest = data / "split_manifest.csv"
    if not manifest.is_file():
        return None
    with manifest.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    if not rows or "subject" not in rows[0]:
        return None
    return {Path(r["destination"]).resolve(): f"{r['source']}:{r['subject']}" for r in rows}


def command_eye(args: argparse.Namespace) -> Path:
    model, model_path, calibration_path = _load_model(args.model_dir)
    cal_split = args.cal_split or ("conf_cal" if (args.data / "conf_cal").is_dir() else "val")

    cal_probs, cal_labels, _, cal_counts = _load_split(model, args.data, cal_split)
    test_probs, test_labels, test_paths, test_counts = _load_split(model, args.data, args.test_split)
    predictions = test_probs.argmax(axis=1)

    q_hat = split_conformal_quantile(cal_probs, cal_labels, args.alpha)
    default_q_hat = 0.88  # the uncalibrated placeholder in ConformalEyePredictor

    subjects = _subjects_by_path(args.data)
    subject_independent = subjects is not None
    warnings = []
    if not subject_independent:
        warnings.append(
            "Image-level split: images of the same subject can appear on both sides, so these numbers are "
            "optimistic and are NOT subject-independent. Use a manifest split (prepare_dataset.py --manifest)."
        )
    if cal_split == "val":
        warnings.append(
            "The conformal calibration split is the validation split, which checkpoint selection already used; "
            "conformal scores computed on it are slightly optimistic."
        )

    per_subject = {}
    if subjects is not None:
        test_subjects = np.array([subjects.get(p, "unknown") for p in test_paths])
        for subject in sorted(set(test_subjects)):
            mask = test_subjects == subject
            per_subject[subject] = {
                "n": int(mask.sum()),
                "accuracy": float((predictions[mask] == test_labels[mask]).mean()),
                "conformal_coverage": conformal_coverage_and_size(test_probs[mask], test_labels[mask], q_hat)["coverage"],
                "mean_set_size": conformal_coverage_and_size(test_probs[mask], test_labels[mask], q_hat)["mean_set_size"],
            }

    report = {
        "command": "eye",
        "data": {"path": str(args.data), "cal_split": cal_split, "test_split": args.test_split,
                 "cal_counts": cal_counts, "test_counts": test_counts, "subject_independent": subject_independent},
        "warnings": warnings,
        "temperature": model.temperature,
        "classifier": {
            **accuracy_with_ci(test_labels, predictions),
            "per_class": per_class_metrics(test_labels, predictions, CLASS_NAMES),
            "macro_f1": float(np.mean([m["f1"] for m in per_class_metrics(test_labels, predictions, CLASS_NAMES).values()])),
            "ece": expected_calibration_error(test_probs, test_labels),
            "nll": negative_log_likelihood(test_probs, test_labels),
            "brier": brier_score(test_probs, test_labels),
            "before_temperature_scaling": _calibration_metrics(_untempered(test_probs, model.temperature), test_labels),
        },
        "conformal": {
            "alpha": args.alpha,
            "n_cal": int(len(cal_labels)),
            "q_hat_calibrated": q_hat,
            "calibrated": conformal_coverage_and_size(test_probs, test_labels, q_hat),
            "q_hat_default": default_q_hat,
            "default_uncalibrated": conformal_coverage_and_size(test_probs, test_labels, default_q_hat),
        },
        "per_subject": per_subject,
        "provenance": collect_provenance(
            ROOT,
            seed=args.seed,
            files={"model": model_path, "temperature_json": calibration_path,
                   "split_manifest": args.data / "split_manifest.csv"},
            extra={"data_sha256": sha256_of_directory(args.data, "*.*g")},
        ),
    }

    # The conformal threshold belongs to the model it was calibrated for; replay
    # and the live app read it from next to the model.
    if args.write_conformal:
        conformal_path = model_path.parent / CONFORMAL_FILE
        conformal_path.write_text(json.dumps({
            "conformal_quantile": q_hat, "alpha": args.alpha, "calibration_split": cal_split,
            "n_cal": int(len(cal_labels)), "data": str(args.data), "model_sha256": sha256_of_file(model_path),
        }, indent=2), encoding="utf-8")
        report["conformal"]["written_to"] = str(conformal_path)

    path = _write_report(args.out, "eye", report)
    _print_eye_summary(report, path)
    return path


def _print_eye_summary(report: dict, path: Path) -> None:
    c, q = report["classifier"], report["conformal"]
    print(f"accuracy {c['accuracy']:.3f}  95% CI [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]  n={c['n']}")
    for name, m in c["per_class"].items():
        print(f"  {name:13s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} n={m['support']}")
    b = c["before_temperature_scaling"]
    print(f"ECE {c['ece']:.3f}  NLL {c['nll']:.3f}  Brier {c['brier']:.3f}   "
          f"(T=1: ECE {b['ece']:.3f}  NLL {b['nll']:.3f}  Brier {b['brier']:.3f})")
    cal, default = q["calibrated"], q["default_uncalibrated"]
    print(f"conformal (alpha={q['alpha']}, n_cal={q['n_cal']}): q_hat={q['q_hat_calibrated']:.3f}  "
          f"test coverage {cal['coverage']:.3f}  mean set size {cal['mean_set_size']:.2f}")
    print(f"  uncalibrated default q_hat={q['q_hat_default']}: coverage {default['coverage']:.3f}  "
          f"mean set size {default['mean_set_size']:.2f}")
    for subject, m in report["per_subject"].items():
        print(f"  {subject:12s} n={m['n']:5d} accuracy {m['accuracy']:.3f} coverage {m['conformal_coverage']:.3f}")
    for warning in report["warnings"]:
        print(f"[WARNING] {warning}")
    _print_provenance(report, path)


def _print_provenance(report: dict, path: Path) -> None:
    prov = report["provenance"]
    print(f"provenance: commit {str(prov['git_commit'])[:10]} dirty={prov['git_dirty']}")
    print(f"report written to {path}")


# --------------------------------------------------------------------- replay

def _test_subjects(split_dir: Path) -> set[str]:
    with (split_dir / "split_manifest.csv").open(newline="", encoding="utf-8") as handle:
        return {row["subject"] for row in csv.DictReader(handle) if row["split"] == "test"}


def command_replay(args: argparse.Namespace) -> Path:
    from evaluation import replay as rp

    model, model_path, calibration_path = _load_model(args.model_dir)
    conformal_path = model_path.parent / CONFORMAL_FILE
    q_hat = args.q_hat
    if q_hat is None and conformal_path.is_file():
        q_hat = json.loads(conformal_path.read_text(encoding="utf-8"))["conformal_quantile"]
    warnings = []
    if q_hat is None:
        q_hat = 0.88
        warnings.append("No conformal calibration for this model (run `evaluate.py eye --write-conformal`); "
                        "used the uncalibrated placeholder q_hat = 0.88.")

    directories = sorted({Path(m) for pattern in args.sessions for m in glob.glob(pattern)} |
                         {Path(p) for p in args.sessions if Path(p).is_dir()})
    sessions = [rp.load_session(d) for d in directories]
    if args.split_dir:
        keep = _test_subjects(args.split_dir)
        sessions = [s for s in sessions if s.subject in keep]
        if not sessions:
            raise SystemExit(f"None of the sessions belongs to a test subject of {args.split_dir}.")
    else:
        warnings.append("No --split-dir: sessions were not checked against the model's training subjects.")
    if not sessions:
        raise SystemExit("No sessions found.")

    available = {**rp.METHODS, **(rp.RHO_SENSITIVITY if args.rho_sensitivity else {})}
    methods = args.methods or list(available)
    results: dict[str, dict[str, dict]] = {m: {} for m in methods}
    for session in sessions:
        print(f"[INFO] {session.subject} ({session.directory.name}): {len(session.frames)} frames")
        probabilities = rp.eye_probabilities(session, model)
        for method in methods:
            records = rp.replay(session, probabilities, available[method], q_hat=q_hat)
            entry = {
                "frames": rp.frame_eye_metrics(records),
                "events": rp.event_metrics(records, session.segments),
                "zones": rp.zone_metrics(records),
            }
            if method == "proposed":
                entry["conformal_online"] = rp.conformal_online_metrics(records, q_hat=q_hat, alpha=args.alpha)
            # Several sessions of one subject are pooled by averaging their metrics.
            results[method].setdefault(session.subject, []).append(entry)

    per_subject = {m: {s: _average_entries(entries) for s, entries in by_subject.items()}
                   for m, by_subject in results.items()}
    summary, tests = _summarise_replay(per_subject)

    report = {
        "command": "replay",
        "sessions": [str(s.directory) for s in sessions],
        "subjects": sorted({s.subject for s in sessions}),
        "q_hat": q_hat,
        "alpha": args.alpha,
        "warnings": warnings,
        "methods": {m: available[m].__dict__ for m in methods},
        "summary": summary,
        "tests": tests,
        "per_subject": per_subject,
        "provenance": collect_provenance(
            ROOT, seed=args.seed,
            files={"model": model_path, "temperature_json": calibration_path, "conformal_json": conformal_path},
            extra={"session_manifests": {str(s.directory): sha256_of_file(s.directory / "extracted" / "frames.csv")
                                         for s in sessions}},
        ),
    }
    path = _write_report(args.out, "replay", report)
    _print_replay_summary(report["summary"])
    for warning in warnings:
        print(f"[WARNING] {warning}")
    _print_provenance(report, path)
    return path


KEY_METRICS = ("frames.one_eye_covered.balanced_accuracy", "frames.both_hidden.unknown_rate",
               "events.long_closure_detection_rate", "events.eye_false_alarms_per_hour",
               "zones.zone_macro_accuracy", "zones.attentive_vs_distracted_accuracy")


def _summarise_replay(per_subject: dict) -> tuple[dict, dict]:
    """Mean and std over subjects for every metric, and paired tests against the
    proposed method among the methods that differ on that channel (eye or head)."""
    from evaluation import replay as rp
    from evaluation.stats import friedman, mean_std, wilcoxon_vs_reference

    summary, tests = {}, {}
    for metric in _metric_paths(per_subject):
        values = {m: {s: _get(e, metric) for s, e in per_subject[m].items()} for m in per_subject}
        name = ".".join(metric)
        summary[name] = {m: mean_std(list(v.values())) for m, v in values.items()}
        eye_metric = metric[0] == "frames" or "closure" in metric[-1] or metric[-1].startswith("eye_") \
            or metric[0] == "conformal_online"
        candidates = rp.EYE_METHODS if eye_metric else rp.HEAD_METHODS
        compared = {m: v for m, v in values.items() if m in candidates and any(x is not None for x in v.values())}
        if "proposed" in compared and len(compared) > 1:
            tests[name] = {"wilcoxon_vs_proposed": wilcoxon_vs_reference(compared, "proposed"),
                           "friedman": friedman(compared)}
    return summary, tests


def _print_replay_summary(summary: dict) -> None:
    for key in KEY_METRICS:
        if key in summary:
            row = "  ".join(f"{m}={_fmt(v['mean'])}" for m, v in summary[key].items())
            print(f"{key:42s} {row}")


# ------------------------------------------------------------------ aggregate

def command_aggregate(args: argparse.Namespace) -> Path:
    """Pools per-fold reports: every subject is tested in exactly one fold, so the
    union of the folds' per-subject results covers every subject once per seed.
    Each subject's value is then averaged over seeds before the paired tests, and
    the spread of the per-seed means is reported as seed variability."""
    from evaluation.stats import mean_std

    paths = sorted({Path(m) for pattern in args.reports for m in glob.glob(pattern)})
    reports = [json.loads(p.read_text(encoding="utf-8")) for p in paths]
    out = {"command": "aggregate", "inputs": [str(p) for p in paths]}

    replays = [r for r in reports if r["command"] == "replay"]
    if replays:
        by_seed: dict[int, dict] = {}
        for report in replays:
            merged = by_seed.setdefault(report["provenance"]["seed"], {})
            for method, subjects in report["per_subject"].items():
                for subject, entry in subjects.items():
                    if subject in merged.setdefault(method, {}):
                        raise SystemExit(f"Subject {subject} appears in two replay reports for one seed.")
                    merged[method][subject] = entry
        seeds = sorted(by_seed)
        methods = sorted(set.intersection(*(set(by_seed[s]) for s in seeds)))
        subjects = sorted(set.intersection(*(set(by_seed[s][m]) for s in seeds for m in methods)))
        averaged = {m: {subj: _average_entries([by_seed[s][m][subj] for s in seeds]) for subj in subjects}
                    for m in methods}
        summary, tests = _summarise_replay(averaged)
        seed_means = {}
        for seed in seeds:
            seed_summary, _ = _summarise_replay({m: {subj: by_seed[seed][m][subj] for subj in subjects} for m in methods})
            for metric, by_method in seed_summary.items():
                for method, stats in by_method.items():
                    seed_means.setdefault(metric, {}).setdefault(method, []).append(stats["mean"])
        out["replay"] = {
            "seeds": seeds, "subjects": subjects, "summary": summary, "tests": tests,
            "seed_variability": {metric: {m: mean_std(v) for m, v in by_method.items()}
                                 for metric, by_method in seed_means.items()},
            "per_subject": averaged,
        }
        print(f"replay: {len(subjects)} subjects x {len(seeds)} seeds")
        _print_replay_summary(summary)

    eyes = [r for r in reports if r["command"] == "eye" and r.get("per_subject")]
    if eyes:
        by_seed = {}
        for report in eyes:
            by_seed.setdefault(report["provenance"]["seed"], {}).update(report["per_subject"])
        seeds = sorted(by_seed)
        subjects = sorted(set.intersection(*(set(v) for v in by_seed.values())))
        metrics = ("accuracy", "conformal_coverage", "mean_set_size")
        per_seed = {m: [float(np.mean([by_seed[s][subj][m] for subj in subjects])) for s in seeds] for m in metrics}
        out["eye"] = {
            "seeds": seeds, "subjects": subjects,
            "over_subjects": {m: mean_std([float(np.mean([by_seed[s][subj][m] for s in seeds])) for subj in subjects])
                              for m in metrics},
            "seed_variability": {m: mean_std(v) for m, v in per_seed.items()},
            "per_subject_coverage": {subj: float(np.mean([by_seed[s][subj]["conformal_coverage"] for s in seeds]))
                                     for subj in subjects},
        }
        e = out["eye"]["over_subjects"]
        print(f"eye: {len(subjects)} subjects x {len(seeds)} seeds  accuracy {_fmt(e['accuracy']['mean'])} "
              f"+- {_fmt(e['accuracy']['std'])}  coverage {_fmt(e['conformal_coverage']['mean'])}")

    if not replays and not eyes:
        raise SystemExit("No replay reports, or eye reports with per-subject results, matched.")
    out["provenance"] = collect_provenance(ROOT, seed=-1, extra={"input_sha256": {str(p): sha256_of_file(p) for p in paths}})
    path = _write_report(args.out, "aggregate", out)
    _print_provenance(out, path)
    return path


def _average_entries(entries: list[dict]) -> dict:
    if len(entries) == 1:
        return entries[0]
    out = {}
    for key in entries[0]:
        values = [e.get(key) for e in entries]
        if isinstance(values[0], dict):
            out[key] = _average_entries(values)
        elif all(isinstance(v, (int, float)) and not isinstance(v, bool) for v in values if v is not None) \
                and any(v is not None for v in values):
            present = [v for v in values if v is not None]
            out[key] = float(np.mean(present))
        else:
            out[key] = values[0]
    return out


def _metric_paths(per_subject: dict) -> list[tuple[str, ...]]:
    paths = set()

    def walk(node, prefix):
        for key, value in node.items():
            if isinstance(value, dict):
                walk(value, prefix + (key,))
            elif isinstance(value, (int, float)) and not isinstance(value, bool):
                paths.add(prefix + (key,))

    for by_subject in per_subject.values():
        for entry in by_subject.values():
            walk(entry, ())
    return sorted(paths)


def _get(entry: dict, path: tuple[str, ...]):
    for key in path:
        if not isinstance(entry, dict) or key not in entry:
            return None
        entry = entry[key]
    return entry


def _fmt(value) -> str:
    return "n/a" if value is None else f"{value:.3f}"


# -------------------------------------------------------------------- latency

def command_latency(args: argparse.Namespace) -> Path:
    import cv2

    from capture import open_capture
    from pipeline import DriverMonitoringPipeline, PipelineConfig

    model, model_path, calibration_path = _load_model(args.model_dir)
    pipeline = DriverMonitoringPipeline(model, PipelineConfig())
    source = cv2.VideoCapture(str(args.video)) if args.video else open_capture(args.camera)
    if not source.isOpened():
        raise SystemExit("Could not open the video or camera.")

    stages: dict[str, list[float]] = {}
    phases: dict[str, int] = {}
    processed = 0
    try:
        while processed < args.warmup + args.frames:
            ok, frame = source.read()
            if not ok:
                break
            result = pipeline.process(cv2.flip(frame, 1))
            processed += 1
            if processed <= args.warmup:
                continue
            phases[result.phase] = phases.get(result.phase, 0) + 1
            for stage, ms in result.timings_ms.items():
                stages.setdefault(stage, []).append(ms)
    finally:
        source.release()

    if not stages:
        raise SystemExit("No frames were timed.")
    timings = {stage: {"mean_ms": float(np.mean(v)), "median_ms": float(np.median(v)),
                       "p95_ms": float(np.percentile(v, 95)), "n": len(v)} for stage, v in stages.items()}
    total = np.array(stages["total"])
    report = {
        "command": "latency",
        "source": str(args.video) if args.video else f"camera {args.camera}",
        "frame_size": list(frame.shape[1::-1]) if processed else None,
        "warmup_frames": args.warmup,
        "phases": phases,
        "timings": timings,
        "throughput_fps_from_mean": 1000.0 / float(total.mean()),
        "note": "Processing time per frame on this machine, excluding capture, mirroring and drawing.",
        "provenance": collect_provenance(ROOT, seed=0, files={"model": model_path, "temperature_json": calibration_path},
                                         extra={"cpu": _cpu_name()}),
    }
    path = _write_report(args.out, "latency", report)
    for stage, t in timings.items():
        print(f"  {stage:17s} mean {t['mean_ms']:6.2f} ms  median {t['median_ms']:6.2f}  p95 {t['p95_ms']:6.2f}  n={t['n']}")
    print(f"throughput {report['throughput_fps_from_mean']:.1f} frames/s  phases {phases}  cpu {report['provenance']['cpu']}")
    _print_provenance(report, path)
    return path


def _cpu_name() -> str:
    import platform
    import subprocess

    try:
        output = subprocess.run(["powershell", "-NoProfile", "-Command", "(Get-CimInstance Win32_Processor).Name"],
                                capture_output=True, text=True, timeout=20).stdout.strip()
        return output or platform.processor()
    except (OSError, subprocess.TimeoutExpired):
        return platform.processor()


# ----------------------------------------------------------------------- main

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    eye = sub.add_parser("eye", help="Eye-state classifier accuracy, calibration and conformal coverage")
    eye.add_argument("--data", type=Path, default=ROOT / "data" / "eye_quality_split")
    eye.add_argument("--model-dir", type=Path, default=None, help="Folder with eye_quality.onnx and its calibration json.")
    eye.add_argument("--cal-split", default=None, help="Conformal calibration split (default: conf_cal if present, else val).")
    eye.add_argument("--test-split", default="test")
    eye.add_argument("--alpha", type=float, default=0.05)
    eye.add_argument("--write-conformal", action="store_true",
                     help=f"Save the calibrated threshold as {CONFORMAL_FILE} next to the model.")
    eye.add_argument("--seed", type=int, default=0)
    eye.add_argument("--out", type=Path, default=ROOT / "reports")
    eye.set_defaults(func=command_eye)

    rep = sub.add_parser("replay", help="Fusion, alarm, zone and online-conformal metrics on recorded sessions")
    rep.add_argument("sessions", nargs="+", help="Session folders (globs allowed), each with an extracted/ folder.")
    rep.add_argument("--split-dir", type=Path, default=None,
                     help="Split the model was trained on; only its test subjects are replayed.")
    rep.add_argument("--model-dir", type=Path, default=None)
    rep.add_argument("--q-hat", type=float, default=None, help="Override the conformal threshold.")
    rep.add_argument("--alpha", type=float, default=0.05)
    rep.add_argument("--methods", nargs="*", default=None)
    rep.add_argument("--rho-sensitivity", action="store_true",
                     help="Also replay the proposed method with rho in {0.5, 0.7, 0.8, 0.9, 0.99}.")
    rep.add_argument("--seed", type=int, default=0)
    rep.add_argument("--out", type=Path, default=ROOT / "reports")
    rep.set_defaults(func=command_replay)

    lat = sub.add_parser("latency", help="Per-stage processing time of the live pipeline")
    lat.add_argument("--video", type=Path, default=None, help="Video file (frames are mirrored as live).")
    lat.add_argument("--camera", type=int, default=0)
    lat.add_argument("--frames", type=int, default=600)
    lat.add_argument("--warmup", type=int, default=30)
    lat.add_argument("--model-dir", type=Path, default=None)
    lat.add_argument("--out", type=Path, default=ROOT / "reports")
    lat.set_defaults(func=command_latency)

    agg = sub.add_parser("aggregate", help="Pool per-fold eye/replay reports over subjects and seeds")
    agg.add_argument("reports", nargs="+", help="Report files (globs allowed).")
    agg.add_argument("--out", type=Path, default=ROOT / "reports")
    agg.set_defaults(func=command_aggregate)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
