"""Runs the full subject-level cross-validation that produces the paper's results.

    python run_cv.py --sessions "data/sessions/*/session_*" --folds 5 --seeds 0 1 2

For every fold: build the subject-level split from the extracted sessions, then for
every seed train the classifier, calibrate the conformal threshold on the fold's
conf_cal subjects (evaluate.py eye --write-conformal) and replay the fold's test
subjects' sessions (evaluate.py replay). Finally all reports are pooled with
evaluate.py aggregate, so every subject is tested once per seed.

Training runs in the training environment (.venv-eye-training), evaluation in the
runtime environment (.venv). Steps whose output already exists are skipped, so an
interrupted run can be resumed by running the same command again.
"""

from __future__ import annotations

import argparse
import glob
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parent


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--sessions", default=str(ROOT / "data" / "sessions" / "*" / "session_*"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--seeds", type=int, nargs="+", default=[0, 1, 2])
    parser.add_argument("--split-seed", type=int, default=0, help="Seed of the subject-to-fold assignment.")
    parser.add_argument("--work", type=Path, default=ROOT / "artifacts" / "cv")
    parser.add_argument("--reports", type=Path, default=ROOT / "reports" / "cv")
    parser.add_argument("--runtime-python", type=Path, default=ROOT / ".venv" / "Scripts" / "python.exe")
    parser.add_argument("--training-python", type=Path, default=ROOT / ".venv-eye-training" / "Scripts" / "python.exe")
    return parser.parse_args()


def run(command: list, cwd: Path = ROOT) -> None:
    print("\n$ " + " ".join(str(c) for c in command), flush=True)
    subprocess.run([str(c) for c in command], cwd=cwd, check=True)


def main() -> None:
    args = parse_arguments()
    sessions = sorted(glob.glob(args.sessions))
    missing = [s for s in sessions if not (Path(s) / "extracted" / "patches.csv").is_file()]
    if not sessions:
        raise SystemExit(f"No sessions match {args.sessions}")
    if missing:
        raise SystemExit("Not extracted yet (run src/data_collection/extract_session.py):\n  " + "\n  ".join(missing))
    manifests = [str(Path(s) / "extracted" / "patches.csv") for s in sessions]
    training_dir = ROOT / "src" / "eye_quality_training"

    for fold in range(args.folds):
        split = args.work / f"fold_{fold}" / "data"
        if not (split / "split_manifest.csv").is_file():
            run([args.runtime_python, training_dir / "prepare_dataset.py", "--manifest", *manifests,
                 "--folds", args.folds, "--fold", fold, "--seed", args.split_seed, "--output", split, "--overwrite"],
                cwd=training_dir)

        for seed in args.seeds:
            model_dir = args.work / f"fold_{fold}" / f"seed_{seed}"
            reports = args.reports / f"fold_{fold}" / f"seed_{seed}"
            if not (model_dir / "eye_quality.onnx").is_file():
                run([args.training_python, training_dir / "train_eye_quality.py", "--data", split,
                     "--output", model_dir, "--seed", seed], cwd=training_dir)
            if not list(reports.glob("eye_*.json")):
                run([args.runtime_python, ROOT / "evaluate.py", "eye", "--data", split, "--model-dir", model_dir,
                     "--write-conformal", "--seed", seed, "--out", reports])
            if not list(reports.glob("replay_*.json")):
                run([args.runtime_python, ROOT / "evaluate.py", "replay", *sessions, "--split-dir", split,
                     "--model-dir", model_dir, "--seed", seed, "--out", reports])

    run([args.runtime_python, ROOT / "evaluate.py", "aggregate",
         str(args.reports / "fold_*" / "seed_*" / "*.json"), "--out", args.reports])


if __name__ == "__main__":
    sys.exit(main())
