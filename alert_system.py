"""In-memory, cooldown-limited potential review-event history."""

from dataclasses import dataclass
from datetime import datetime
import time


@dataclass(frozen=True)
class AlertEvent:
    """A timestamped change to a non-neutral head direction."""

    timestamp: str
    direction: str


class AlertSystem:
    """Record direction transitions without persisting session data."""

    def __init__(self, cooldown_seconds: float = 2.0) -> None:
        if cooldown_seconds < 0:
            raise ValueError("cooldown_seconds cannot be negative")
        self._cooldown_seconds = cooldown_seconds
        self._last_event_at: float | None = None
        self._last_direction: str | None = None
        self._pending_direction: str | None = None
        self._history: list[AlertEvent] = []

    @property
    def history(self) -> tuple[AlertEvent, ...]:
        """Return the events recorded during this in-memory session."""
        return tuple(self._history)

    def observe(
        self, direction: str | None, now: float | None = None
    ) -> AlertEvent | None:
        """Record a new non-neutral direction if it is outside the cooldown."""
        if direction is None or direction == "Looking Straight":
            self._last_direction = direction
            self._pending_direction = None
            return None

        if direction != self._last_direction:
            self._last_direction = direction
            self._pending_direction = direction
        if self._pending_direction != direction:
            return None

        current_time = time.monotonic() if now is None else now
        if (
            self._last_event_at is not None
            and current_time - self._last_event_at < self._cooldown_seconds
        ):
            return None

        event = AlertEvent(
            timestamp=datetime.now().astimezone().strftime("%H:%M:%S"),
            direction=direction,
        )
        self._last_event_at = current_time
        self._pending_direction = None
        self._history.append(event)
        return event
