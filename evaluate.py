"""Single entry point that produces every number reported for this project.

    python evaluate.py eye [--data data/eye_quality_split] [--cal-split val] [--test-split test]

Each command writes a JSON report to reports/ containing the metrics AND the provenance
(git commit, dirty flag, package versions, file hashes, seed) needed to trace a figure in
the paper back to the code and data that produced it. Tables in the paper should be
generated from these reports, never typed by hand.

Further commands (fusion, AOI, temporal, latency) are added as their stages are built.
"""

from __future__ import annotations

import argparse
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
from evaluation.provenance import collect_provenance, sha256_of_directory
from models.eye_quality import CLASS_NAMES, DEFAULT_CALIBRATION_PATH, DEFAULT_MODEL_PATH, EyeQualityModel


def _load_split(model: EyeQualityModel, data: Path, split: str):
    import cv2

    probs, labels, count_by_class = [], [], {}
    for index, name in enumerate(CLASS_NAMES):
        paths = sorted((data / split / name).glob("*.jpg")) + sorted((data / split / name).glob("*.png"))
        count_by_class[name] = len(paths)
        for path in paths:
            image = cv2.imread(str(path))
            result = model.predict(image)
            if result is None:
                raise RuntimeError(f"Model returned no prediction for {path}")
            probs.append(result.probabilities)
            labels.append(index)
    if not labels:
        raise FileNotFoundError(f"No images found under {data / split}")
    return np.array(probs), np.array(labels), count_by_class


def command_eye(args: argparse.Namespace) -> Path:
    model = EyeQualityModel.from_environment()
    if not model.is_available:
        raise SystemExit(f"Eye-quality model unavailable: {model.load_error}")

    cal_probs, cal_labels, cal_counts = _load_split(model, args.data, args.cal_split)
    test_probs, test_labels, test_counts = _load_split(model, args.data, args.test_split)
    predictions = test_probs.argmax(axis=1)

    q_hat = split_conformal_quantile(cal_probs, cal_labels, args.alpha)
    default_q_hat = 0.88  # the uncalibrated placeholder in ConformalEyePredictor

    warnings = []
    if args.image_level:
        warnings.append(
            "Image-level split: images of the same subject can appear on both sides, so these numbers are "
            "optimistic and are NOT subject-independent. Use a manifest split (evaluation.splits) for reported results."
        )
    if args.cal_split == "val":
        warnings.append(
            "The calibration split is the validation split, which the deployed temperature and the checkpoint "
            "selection already used; conformal scores computed on it are slightly optimistic."
        )

    report = {
        "command": "eye",
        "data": {"path": str(args.data), "cal_split": args.cal_split, "test_split": args.test_split,
                 "cal_counts": cal_counts, "test_counts": test_counts, "subject_independent": not args.image_level},
        "warnings": warnings,
        "temperature": model.temperature,
        "classifier": {
            **accuracy_with_ci(test_labels, predictions),
            "per_class": per_class_metrics(test_labels, predictions, CLASS_NAMES),
            "ece": expected_calibration_error(test_probs, test_labels),
            "nll": negative_log_likelihood(test_probs, test_labels),
            "brier": brier_score(test_probs, test_labels),
        },
        "conformal": {
            "alpha": args.alpha,
            "n_cal": int(len(cal_labels)),
            "q_hat_calibrated": q_hat,
            "calibrated": conformal_coverage_and_size(test_probs, test_labels, q_hat),
            "q_hat_default": default_q_hat,
            "default_uncalibrated": conformal_coverage_and_size(test_probs, test_labels, default_q_hat),
        },
        "provenance": collect_provenance(
            ROOT,
            seed=args.seed,
            files={"model": DEFAULT_MODEL_PATH, "temperature_json": DEFAULT_CALIBRATION_PATH},
            extra={"data_sha256": sha256_of_directory(args.data, "*.jpg")},
        ),
    }

    args.out.mkdir(parents=True, exist_ok=True)
    path = args.out / f"eye_{time.strftime('%Y%m%d_%H%M%S')}.json"
    path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    _print_eye_summary(report, path)
    return path


def _print_eye_summary(report: dict, path: Path) -> None:
    c, q = report["classifier"], report["conformal"]
    print(f"accuracy {c['accuracy']:.3f}  95% CI [{c['ci95'][0]:.3f}, {c['ci95'][1]:.3f}]  n={c['n']}")
    for name, m in c["per_class"].items():
        print(f"  {name:13s} P={m['precision']:.3f} R={m['recall']:.3f} F1={m['f1']:.3f} n={m['support']}")
    print(f"ECE {c['ece']:.3f}  NLL {c['nll']:.3f}  Brier {c['brier']:.3f}")
    cal, default = q["calibrated"], q["default_uncalibrated"]
    print(f"conformal (alpha={q['alpha']}, n_cal={q['n_cal']}): q_hat={q['q_hat_calibrated']:.3f}  "
          f"test coverage {cal['coverage']:.3f}  mean set size {cal['mean_set_size']:.2f}")
    print(f"  uncalibrated default q_hat={q['q_hat_default']}: coverage {default['coverage']:.3f}  "
          f"mean set size {default['mean_set_size']:.2f}")
    for warning in report["warnings"]:
        print(f"[WARNING] {warning}")
    prov = report["provenance"]
    print(f"provenance: commit {str(prov['git_commit'])[:10]} dirty={prov['git_dirty']}")
    print(f"report written to {path}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)

    eye = sub.add_parser("eye", help="Eye-state classifier accuracy, calibration and conformal coverage")
    eye.add_argument("--data", type=Path, default=ROOT / "data" / "eye_quality_split")
    eye.add_argument("--cal-split", default="val")
    eye.add_argument("--test-split", default="test")
    eye.add_argument("--alpha", type=float, default=0.05)
    eye.add_argument("--seed", type=int, default=0)
    eye.add_argument("--out", type=Path, default=ROOT / "reports")
    eye.add_argument(
        "--subject-independent", dest="image_level", action="store_false",
        help="Assert the split folders are subject-independent (default: warn that they are image-level).",
    )
    eye.set_defaults(func=command_eye, image_level=True)

    args = parser.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
