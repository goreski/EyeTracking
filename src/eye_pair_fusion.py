"""Bayesian fusion of left/right eye-quality predictions.

Blinks are almost always binocular, so when one eye's own classifier read is
unreliable (occluded), the other eye's open/closed distribution is an
informative prior for the hidden eye's true state.

The correlation strength (P(this eye open | other eye open)) is fitted from
data whenever it's available: collect_eye_patches.py can freeze a frame (the
'Z' key) so both eyes are labelled from the exact same instant, and
estimate_pair_correlation.py turns those paired frames into
artifacts/eye_quality/eye_pair_correlation.json. Until that file exists,
DEFAULT_SAME_STATE_PROBABILITY below is used as a documented assumption,
not a measured one.
"""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import os

from models.eye_quality import CLASS_NAMES, EyeQualityResult

OPEN_INDEX = CLASS_NAMES.index("open_visible")
CLOSED_INDEX = CLASS_NAMES.index("closed")
OCCLUDED_INDEX = CLASS_NAMES.index("occluded")
SUNGLASSES_INDEX = CLASS_NAMES.index("sunglasses")

# P(this eye open | other eye open), used symmetrically for P(closed | closed)
# too. Falls back to this assumption until a fitted value is available.
DEFAULT_SAME_STATE_PROBABILITY = 0.93

PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_CORRELATION_PATH = PROJECT_ROOT / "artifacts" / "eye_quality" / "eye_pair_correlation.json"


def _load_same_state_probability() -> float:
    """Reads a fitted correlation from disk, falling back safely to the default."""
    correlation_path = Path(os.getenv("EYE_PAIR_CORRELATION_PATH", str(DEFAULT_CORRELATION_PATH)))

    if not correlation_path.is_file():
        return DEFAULT_SAME_STATE_PROBABILITY

    try:
        correlation = json.loads(correlation_path.read_text(encoding="utf-8"))
        probability = float(correlation["same_state_probability"])
        return probability if 0.0 < probability < 1.0 else DEFAULT_SAME_STATE_PROBABILITY
    except (OSError, ValueError, KeyError, json.JSONDecodeError):
        return DEFAULT_SAME_STATE_PROBABILITY


SAME_STATE_PROBABILITY = _load_same_state_probability()

# P(occluded) + P(sunglasses) at or above which an eye counts as hidden: the
# classifier thinks it more likely cannot be seen than can, so its own
# open/closed read is discarded.
HIDDEN_PROBABILITY_THRESHOLD = 0.5

READABLE_CLASSES = ("open_visible", "closed")
UNREADABLE_CLASSES = ("occluded", "sunglasses")


@dataclass(frozen=True)
class FusedEyeEstimate:
    """A probability that this eye is open, plus where that number came from."""

    open_probability: float
    inferred_from_other_eye: bool


def _open_closed_distribution(result: EyeQualityResult | None) -> tuple[float, float] | None:
    """Returns (P(open), P(closed)) renormalized over just those two classes."""
    if result is None:
        return None

    open_probability = result.probabilities[OPEN_INDEX]
    closed_probability = result.probabilities[CLOSED_INDEX]
    total = open_probability + closed_probability

    if total < 1e-6:
        return None

    return open_probability / total, closed_probability / total


def is_hidden(result: EyeQualityResult) -> bool:
    """True when the classifier thinks this eye is more likely occluded or behind
    sunglasses than visible, so its open/closed probabilities carry no evidence."""
    hidden_probability = result.probabilities[OCCLUDED_INDEX] + result.probabilities[SUNGLASSES_INDEX]
    return hidden_probability >= HIDDEN_PROBABILITY_THRESHOLD


def _is_readable_singleton(conformal) -> bool:
    """True when the conformal set is exactly {open} or {closed}."""
    return (
        conformal is not None
        and conformal.is_singleton
        and conformal.prediction_set[0] in READABLE_CLASSES
    )


def is_unreliable(this_eye: EyeQualityResult, this_conformal=None, other_conformal=None) -> bool:
    """An eye's own read is set aside if it is hidden, or if occlusion/sunglasses
    can't be ruled out at the conformal level while the other eye is clearly
    readable (so borrowing from it is the better bet)."""
    if is_hidden(this_eye):
        return True

    return (
        this_conformal is not None
        and this_conformal.is_ambiguous
        and any(cls in this_conformal.prediction_set for cls in UNREADABLE_CLASSES)
        and _is_readable_singleton(other_conformal)
    )


def _fuse_one_eye(
    this_eye: EyeQualityResult | None,
    other_eye: EyeQualityResult | None,
    this_conformal=None,
    other_conformal=None,
    same_state_probability: float = SAME_STATE_PROBABILITY,
) -> FusedEyeEstimate | None:
    if this_eye is None:
        return None

    if not is_unreliable(this_eye, this_conformal, other_conformal):
        own_distribution = _open_closed_distribution(this_eye)
        if own_distribution is None:
            return None
        return FusedEyeEstimate(open_probability=own_distribution[0], inferred_from_other_eye=False)

    # This eye's own read is discarded. Borrow from the other eye only if that
    # eye can itself be seen: two hidden eyes carry no evidence about each
    # other, so the estimate is left unknown rather than inferred circularly.
    if other_eye is None or is_hidden(other_eye):
        return None

    other_distribution = _open_closed_distribution(other_eye)
    if other_distribution is None:
        return None

    other_open, other_closed = other_distribution

    # Marginalize over the other eye's open/closed state using the assumed
    # binocular correlation: P(this=open) = sum_s P(this=open | other=s) P(other=s)
    inferred_open_probability = (
        other_open * same_state_probability + other_closed * (1.0 - same_state_probability)
    )
    return FusedEyeEstimate(open_probability=inferred_open_probability, inferred_from_other_eye=True)


def fuse_eye_pair(
    left: EyeQualityResult | None,
    right: EyeQualityResult | None,
    left_conformal=None,
    right_conformal=None,
    same_state_probability: float | None = None,
) -> tuple[FusedEyeEstimate | None, FusedEyeEstimate | None]:
    """Infers each eye's open-probability, borrowing from the other eye when
    this eye is occluded/ambiguous and the other eye is not.

    An eye gets None when it has no usable evidence: no crop, or hidden while
    the other eye is hidden too (bilateral occlusion or sunglasses).
    `same_state_probability` (rho) defaults to the fitted or assumed module value.
    """
    rho = SAME_STATE_PROBABILITY if same_state_probability is None else same_state_probability
    return (
        _fuse_one_eye(left, right, left_conformal, right_conformal, rho),
        _fuse_one_eye(right, left, right_conformal, left_conformal, rho),
    )


def _own_reading(result: EyeQualityResult | None) -> FusedEyeEstimate | None:
    distribution = _open_closed_distribution(result)
    return None if distribution is None else FusedEyeEstimate(distribution[0], inferred_from_other_eye=False)


def average_eye_pair(
    left: EyeQualityResult | None, right: EyeQualityResult | None
) -> tuple[FusedEyeEstimate | None, FusedEyeEstimate | None]:
    """Baseline: each eye's own open/closed reading, with no occlusion handling."""
    return _own_reading(left), _own_reading(right)


def drop_hidden_eye_pair(
    left: EyeQualityResult | None, right: EyeQualityResult | None
) -> tuple[FusedEyeEstimate | None, FusedEyeEstimate | None]:
    """Baseline: a hidden eye is dropped rather than inferred from the other eye."""
    return (
        None if left is None or is_hidden(left) else _own_reading(left),
        None if right is None or is_hidden(right) else _own_reading(right),
    )


def eyes_closed_probability(
    left_fused: FusedEyeEstimate | None, right_fused: FusedEyeEstimate | None
) -> float | None:
    """Averages both eyes' closed-probability into one drowsiness signal.

    Returns None when neither eye has an estimate (model unavailable, no eye
    crop this frame, or both eyes hidden) so callers report the eye state as
    unknown instead of silently treating "unknown" as "eyes open".
    """
    open_probabilities = [
        estimate.open_probability for estimate in (left_fused, right_fused) if estimate is not None
    ]

    if not open_probabilities:
        return None

    return 1.0 - (sum(open_probabilities) / len(open_probabilities))
