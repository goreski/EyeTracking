import time
from dataclasses import dataclass

EYES_CLOSED = "Drowsy / Eyes Closed"
EYES_OPEN = "Eyes Open"
EYE_STATE_UNKNOWN = "Eye State Unknown"


@dataclass
class SingleStateResult:
    state: str
    color: tuple[int, int, int]
    duration: float
    confirmed: bool


@dataclass
class DriverStateResult:
    """Head-direction and eye-state are independent -- a driver can be
    looking sideways with eyes open, looking forward with eyes closed, or
    any other combination, so each gets its own state/color/duration rather
    than being collapsed into one label.
    """

    head_state: str
    head_color: tuple[int, int, int]
    head_duration: float
    head_confirmed: bool

    eye_state: str
    eye_color: tuple[int, int, int]
    eye_duration: float
    eye_confirmed: bool

    active_aoi: str | None = None
    aoi_probability: float | None = None
    is_safe_aoi: bool | None = None


class _DebouncedObservation:
    """Tracks one noisy per-frame signal, requiring it to persist for a
    configured duration before it's treated as confirmed. This reduces false
    alarms caused by blinks, mirror checks, brief head movements, and
    landmark jitter.

    `now` defaults to the monotonic clock; offline replay of a recorded session
    passes each frame's recorded timestamp instead, so durations are measured
    in recording time rather than in however long the replay takes.
    """

    def __init__(self, required_durations: dict[str, float], default_state: str):
        self.required_durations = required_durations
        self.default_state = default_state
        self.current_observation = default_state
        self.observation_started_at: float | None = None
        self.confirmed_state = default_state

    def reset(self):
        self.current_observation = self.default_state
        self.observation_started_at = None
        self.confirmed_state = self.default_state

    def update(self, observation: str, now: float | None = None) -> tuple[str, float, bool]:
        if now is None:
            now = time.monotonic()

        if self.observation_started_at is None or observation != self.current_observation:
            self.current_observation = observation
            self.observation_started_at = now

        duration = now - self.observation_started_at
        required_duration = self.required_durations.get(observation, 1.5)
        confirmed = duration >= required_duration

        if confirmed:
            self.confirmed_state = observation

        # Return to the default state immediately once the signal clears.
        if observation == self.default_state:
            self.confirmed_state = self.default_state
            confirmed = True

        return self.confirmed_state, duration, confirmed


class DriverStateMonitor:
    """
    Converts noisy frame-by-frame observations into stable driver states.

    Head-direction (sideways/down) and eye-state (open/closed) are tracked
    as two independent debounced signals -- see `_DebouncedObservation` --
    since a driver's head direction and eye state can combine in any way.
    """

    def __init__(
        self,
        sideways_threshold=0.08,
        downward_threshold=0.12,
        upward_threshold=-0.12,
        eyes_closed_probability_threshold=0.5,
        eye_closed_threshold=0.20,
        sideways_duration=1.5,
        downward_duration=1.5,
        upward_duration=1.5,
        eyes_closed_duration=1.2,
        eye_unknown_duration=1.0,
    ):
        self.sideways_threshold = sideways_threshold
        # vertical_deviation is read from FORWARD_Y_INDEX (see metrics.py):
        # positive = looking down, negative = looking up.
        self.downward_threshold = downward_threshold
        self.upward_threshold = upward_threshold
        self.eyes_closed_probability_threshold = eyes_closed_probability_threshold
        # Geometric EAR fallback, used only when the caller passes an EAR
        # because the eye-quality model is off. With the model on, landmarks
        # of hidden eyes are guesses too, so no EAR is passed.
        self.eye_closed_threshold = eye_closed_threshold

        self._head_tracker = _DebouncedObservation(
            required_durations={
                "Distracted (Looking Sideways)": sideways_duration,
                "Distracted (Looking Down)": downward_duration,
                "Distracted (Looking Up)": upward_duration,
                "Attentive": 0.0,
            },
            default_state="Attentive",
        )
        self._eye_tracker = _DebouncedObservation(
            required_durations={
                EYES_CLOSED: eyes_closed_duration,
                EYE_STATE_UNKNOWN: eye_unknown_duration,
                EYES_OPEN: 0.0,
            },
            default_state=EYES_OPEN,
        )

        self.face_missing_started_at = None
        self.face_missing_duration = 1.0
        self._face_missing_confirmed_state = "Attentive"

    @property
    def head_observation(self) -> str:
        return self._head_tracker.current_observation

    @property
    def eye_observation(self) -> str:
        return self._eye_tracker.current_observation

    def reset(self):
        """
        Clears all temporal state.
        """
        self._head_tracker.reset()
        self._eye_tracker.reset()

    def _eyes_closed(self, eyes_closed_probability, avg_ear) -> bool | None:
        """
        Decides eye-closure from the ML classifier's probability when it's
        available, falling back to the geometric EAR threshold only when an
        EAR is passed instead. None means there is no evidence either way.
        """
        if eyes_closed_probability is not None:
            return eyes_closed_probability >= self.eyes_closed_probability_threshold

        if avg_ear is not None:
            return avg_ear < self.eye_closed_threshold

        return None

    def is_horizontal_neutral(self, horizontal_deviation) -> bool:
        """True when this frame's sideways reading is within the attentive range."""
        return abs(horizontal_deviation) <= self.sideways_threshold

    def is_vertical_neutral(self, vertical_deviation) -> bool:
        """True when this frame's up/down reading is within the attentive range."""
        return self.upward_threshold <= vertical_deviation <= self.downward_threshold

    def classify_head_direction(
        self,
        horizontal_deviation,
        vertical_deviation,
        spherical_attention=None,
    ):
        """Produces the raw head-direction observation for one frame.

        If spherical_attention is provided, utilizes the von Mises-Fisher (vMF)
        cockpit Area of Interest posterior. Otherwise falls back to scalar geometric
        thresholds.
        """
        if spherical_attention is not None:
            if spherical_attention.is_safe:
                if spherical_attention.active_aoi_category == "mirror":
                    return f"Checking Mirror ({spherical_attention.active_aoi})"
                return "Attentive"
            else:
                return f"Distracted ({spherical_attention.active_aoi})"

        if abs(horizontal_deviation) > self.sideways_threshold:
            return "Distracted (Looking Sideways)"

        if vertical_deviation > self.downward_threshold:
            return "Distracted (Looking Down)"

        if vertical_deviation < self.upward_threshold:
            return "Distracted (Looking Up)"

        return "Attentive"

    def classify_eye_state(self, eyes_closed_probability=None, avg_ear=None):
        """Produces the raw eye-state observation for one frame.

        With no evidence (both eyes hidden, or nothing to read) the state is
        unknown -- never silently "open" -- and the head monitor carries on alone.
        """
        closed = self._eyes_closed(eyes_closed_probability, avg_ear)
        if closed is None:
            return EYE_STATE_UNKNOWN

        return EYES_CLOSED if closed else EYES_OPEN

    def update(
        self,
        horizontal_deviation,
        vertical_deviation,
        eyes_closed_probability=None,
        avg_ear=None,
        spherical_attention=None,
        now: float | None = None,
    ):
        """
        Updates both temporal tracks and returns their independent results.
        """
        head_observation = self.classify_head_direction(
            horizontal_deviation, vertical_deviation, spherical_attention
        )
        eye_observation = self.classify_eye_state(eyes_closed_probability, avg_ear)

        head_state, head_duration, head_confirmed = self._head_tracker.update(head_observation, now)
        eye_state, eye_duration, eye_confirmed = self._eye_tracker.update(eye_observation, now)

        return DriverStateResult(
            head_state=head_state,
            head_color=self.get_state_color(head_state),
            head_duration=head_duration,
            head_confirmed=head_confirmed,
            eye_state=eye_state,
            eye_color=self.get_state_color(eye_state),
            eye_duration=eye_duration,
            eye_confirmed=eye_confirmed,
            active_aoi=spherical_attention.active_aoi if spherical_attention else None,
            aoi_probability=spherical_attention.active_probability if spherical_attention else None,
            is_safe_aoi=spherical_attention.is_safe if spherical_attention else None,
        )

    def update_face_missing(self, now: float | None = None):
        if now is None:
            now = time.monotonic()

        if self.face_missing_started_at is None:
            self.face_missing_started_at = now

        duration = now - self.face_missing_started_at

        if duration >= self.face_missing_duration:
            self._face_missing_confirmed_state = "Driver Face Unavailable"

        return SingleStateResult(
            state=self._face_missing_confirmed_state,
            color=(0, 0, 255),
            duration=duration,
            confirmed=duration >= self.face_missing_duration,
        )

    def mark_face_detected(self):
        self.face_missing_started_at = None
        self._face_missing_confirmed_state = "Attentive"

    @staticmethod
    def get_state_color(state):
        if state == EYES_CLOSED:
            return 0, 165, 255

        if state == EYE_STATE_UNKNOWN:
            return 160, 160, 160

        if state.startswith("Checking Mirror"):
            return 255, 200, 0

        if state.startswith("Distracted"):
            return 0, 0, 255

        return 0, 255, 0
