"""The scripted recording protocol: what the participant is asked to do, when,
and the ground-truth labels that follow from it.

Each Segment is one stretch of time with constant labels. A recording session is
the resolved list of segments (zone order shuffled per session with a recorded
seed); record_session.py stores that list next to the video, and the per-frame
labels are derived from it, so the protocol, not a person scrubbing through the
video, is the source of truth for scenario, zone and instructed eye states.

Labels per eye are anatomical (the participant's own left/right) and come in two
kinds:
    *_class  what the camera can see: open_visible | closed | occluded | sunglasses,
             or "review" when it depends on the person (e.g. the far eye in a head
             turn) and must be labelled by hand before use
    *_state  what the eye is actually doing: open | closed, or None if unknown
             (e.g. under both hands)
The fusion experiment needs both: a covered eye is "occluded" to the camera but
"open" or "closed" in truth.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass
import random

PROTOCOL_NAME = "dms-v1"

# Zone names exactly as in spherical_gaze.DEFAULT_COCKPIT_AOIS, with spoken cue text.
ZONE_CUES = {
    "Rear-view Mirror": "the rear-view mirror",
    "Left Side Mirror": "the left side mirror",
    "Right Side Mirror": "the right side mirror",
    "Instrument Cluster": "the speedometer",
    "Infotainment / Center Console": "the center screen",
    "Lap / Mobile Phone": "your phone, in your lap",
}
ROAD = "Windshield / Road Ahead"

OPEN, CLOSED = "open", "closed"
VISIBLE_OPEN, VISIBLE_CLOSED, OCCLUDED, SUNGLASSES, REVIEW = (
    "open_visible", "closed", "occluded", "sunglasses", "review",
)


@dataclass(frozen=True)
class Segment:
    scenario: str
    cue: str                       # spoken at the start of the segment (and shown on screen)
    duration_s: float | None       # None: wait for the experimenter to press SPACE
    zone: str | None = ROAD        # where the participant is asked to look; None = not instructed
    left_class: str | None = VISIBLE_OPEN
    right_class: str | None = VISIBLE_OPEN
    left_state: str | None = OPEN
    right_state: str | None = OPEN
    # Seconds after the segment starts that are excluded from evaluation, to let
    # the participant hear the cue and move. Labels are only trusted after it.
    margin_s: float = 0.5
    beep: str | None = None        # "go" (high) or "back" (low) tone at the start
    sunglasses_on: bool = False
    occluder: str | None = None    # "hand" or "phone" in the one-eye-covered block

    def to_dict(self) -> dict:
        return asdict(self)


def _eyes(left_class, right_class, left_state, right_state) -> dict:
    return dict(left_class=left_class, right_class=right_class, left_state=left_state, right_state=right_state)


def _closure_block(count: int, closed_s: float, scenario: str, sunglasses: bool = False) -> list[Segment]:
    """Announce, close at the high tone, open at the low tone; `count` times."""
    seen_open = SUNGLASSES if sunglasses else VISIBLE_OPEN
    seen_closed = SUNGLASSES if sunglasses else VISIBLE_CLOSED
    out = []
    for _ in range(count):
        out.append(Segment("closure_announce", "Next, close your eyes at the high tone.", 3.0,
                           sunglasses_on=sunglasses, **_eyes(seen_open, seen_open, OPEN, OPEN)))
        out.append(Segment(scenario, "", closed_s, beep="go", margin_s=0.3, sunglasses_on=sunglasses,
                           **_eyes(seen_closed, seen_closed, CLOSED, CLOSED)))
        out.append(Segment("closure_recover", "", 3.0, beep="back", sunglasses_on=sunglasses,
                           **_eyes(seen_open, seen_open, OPEN, OPEN)))
    return out


def _zone_block(rng: random.Random, repetitions: int, sunglasses: bool = False) -> list[Segment]:
    seen = SUNGLASSES if sunglasses else VISIBLE_OPEN
    zones = [zone for zone in ZONE_CUES for _ in range(repetitions)]
    rng.shuffle(zones)
    out = []
    for zone in zones:
        out.append(Segment("zone_announce", f"Next, {ZONE_CUES[zone]}.", 3.0, sunglasses_on=sunglasses,
                           **_eyes(seen, seen, OPEN, OPEN)))
        out.append(Segment("zone_glance", "", 3.0, zone=zone, beep="go", margin_s=0.8, sunglasses_on=sunglasses,
                           **_eyes(seen, seen, OPEN, OPEN)))
        out.append(Segment("zone_return", "", 3.0, beep="back", margin_s=0.8, sunglasses_on=sunglasses,
                           **_eyes(seen, seen, OPEN, OPEN)))
    return out


# Alternating occluders, so the "occluded" class is not just one hand.
OCCLUDERS = ("hand", "phone", "hand")
COVER_CUES = {
    "hand": ("Cover your {side} eye with your {side} hand. Keep both eyes open.", "Lower your hand and look at the road."),
    "phone": ("Hold your phone in front of your {side} eye. Keep both eyes open.", "Put the phone back in your lap and look at the road."),
}


def _unilateral_occlusion_block(side: str, repetitions: int) -> list[Segment]:
    """Cover one eye (hand or phone); both eyes open, then both closed behind the cover."""
    covered_open = _eyes(OCCLUDED, VISIBLE_OPEN, OPEN, OPEN) if side == "left" else _eyes(VISIBLE_OPEN, OCCLUDED, OPEN, OPEN)
    covered_closed = (_eyes(OCCLUDED, VISIBLE_CLOSED, CLOSED, CLOSED) if side == "left"
                      else _eyes(VISIBLE_CLOSED, OCCLUDED, CLOSED, CLOSED))
    out = []
    for repetition in range(repetitions):
        occluder = OCCLUDERS[repetition % len(OCCLUDERS)]
        cover, uncover = (cue.format(side=side) for cue in COVER_CUES[occluder])
        out.append(Segment(f"cover_{side}_open", cover, 8.0, margin_s=5.0, occluder=occluder, **covered_open))
        out.append(Segment("closure_announce", "Keep covering. Close both eyes at the high tone.", 3.0,
                           margin_s=0.0, occluder=occluder, **covered_open))
        out.append(Segment(f"cover_{side}_closed", "", 2.5, beep="go", margin_s=0.3, occluder=occluder, **covered_closed))
        out.append(Segment(f"cover_{side}_open", "", 3.0, beep="back", margin_s=0.5, occluder=occluder, **covered_open))
        out.append(Segment("uncover", uncover, 5.0, margin_s=3.5))
    return out


def build_session(seed: int, quick: bool = False) -> list[Segment]:
    """The full protocol (about 11 minutes plus two pauses), or a ~5-minute version for a dry run."""
    rng = random.Random(seed)
    reps = 1 if quick else 3
    segments = [
        Segment("setup", "Sit as you would drive. Press space when ready.", None, margin_s=0.0),
        # The first ~3 s of calibration frames are what the live system uses to
        # calibrate; the participant just looks ahead and keeps still.
        Segment("calibration", "Look straight at the road and keep still.", 6.0, margin_s=2.5),
        Segment("natural", "Now look at the road and behave naturally. Blink as you normally do.",
                30.0 if quick else 90.0, margin_s=4.0),
    ]
    segments += _zone_block(rng, reps)
    # Long closures should raise an alarm (> 1.2 s); short ones should not.
    segments += _closure_block(2 if quick else 5, 3.0, "eyes_closed_long")
    segments += _closure_block(2 if quick else 5, 0.7, "eyes_closed_short")
    for side in ("left", "right"):
        segments += _unilateral_occlusion_block(side, reps)
    segments += [
        Segment("cover_both", "Cover both eyes with your hands.", 7.0, margin_s=3.5,
                **_eyes(OCCLUDED, OCCLUDED, None, None)),
        Segment("uncover", "Lower your hands and look at the road.", 5.0, margin_s=3.5),
        # Head turns: the far eye is partly hidden by the face itself; how much
        # depends on the person, so those labels are left for manual review.
        Segment("turn_left", "Look over your left shoulder.", 5.0, zone=None, margin_s=2.5,
                **_eyes(REVIEW, REVIEW, OPEN, OPEN)),
        Segment("turn_return", "Look back at the road.", 6.0, margin_s=2.5),
        Segment("turn_right", "Look over your right shoulder.", 5.0, zone=None, margin_s=2.5,
                **_eyes(REVIEW, REVIEW, OPEN, OPEN)),
        Segment("turn_return", "Look back at the road.", 6.0, margin_s=2.5),
        Segment("pause", "Please put on the sunglasses. Press space when ready.", None, zone=None,
                margin_s=0.0, **_eyes(None, None, None, None)),
        Segment("sunglasses_natural", "Look at the road and behave naturally.", 20.0, margin_s=3.0,
                sunglasses_on=True, **_eyes(SUNGLASSES, SUNGLASSES, OPEN, OPEN)),
    ]
    segments += _closure_block(2 if quick else 3, 3.0, "sunglasses_closed", sunglasses=True)
    segments += _zone_block(rng, 1, sunglasses=True)
    segments += [
        Segment("pause", "Please take off the sunglasses. Press space when ready.", None, zone=None,
                margin_s=0.0, **_eyes(None, None, None, None)),
        Segment("natural", "Look at the road and behave naturally.", 30.0, margin_s=3.0),
        Segment("end", "Thank you, the recording is complete.", 2.0, zone=None, margin_s=2.0),
    ]
    return segments


def total_duration_s(segments: list[Segment]) -> float:
    return sum(segment.duration_s or 0.0 for segment in segments)
