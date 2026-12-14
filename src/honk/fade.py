"""Deterministic fade state machine for honkd."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

T = TypeVar("T")


class FadeState(str, Enum):
    IDLE = "IDLE"
    FADING = "FADING"


def compute_alpha(elapsed_s: float, duration_s: float, curve: str = "linear") -> float:
    """Compute foreground opacity alpha in [0.0, 1.0] for the given elapsed time."""
    if duration_s <= 0.0:
        return 1.0 if elapsed_s <= 0.0 else 0.0
    if elapsed_s <= 0.0:
        return 1.0
    if elapsed_s >= duration_s:
        return 0.0
    progress = elapsed_s / duration_s
    if curve == "linear":
        return 1.0 - progress
    if curve == "ease-out":
        remaining = 1.0 - progress
        return remaining * remaining
    if curve == "ease-in-out":
        smooth = progress * progress * (3.0 - 2.0 * progress)
        return 1.0 - smooth
    raise ValueError(f"Unsupported fade curve: {curve!r}")


@dataclass(frozen=True)
class FadeSample(Generic[T]):
    state: FadeState
    asset: T | None
    alpha: float
    finished_asset: T | None = None


class FadeStateMachine(Generic[T]):
    """Tracks IDLE -> FADING -> IDLE transitions and mid-fade preemption."""

    def __init__(self) -> None:
        self._state: FadeState = FadeState.IDLE
        self._asset: T | None = None
        self._t0: float = 0.0
        self._duration_s: float = 1.0
        self._curve: str = "linear"

    @property
    def state(self) -> FadeState:
        return self._state

    @property
    def active_asset(self) -> T | None:
        return self._asset

    @property
    def start_time(self) -> float:
        return self._t0

    def trigger(
        self,
        asset: T,
        now: float,
        duration_s: float,
        curve: str = "linear",
    ) -> bool:
        """Start or preempt a fade at monotonic timestamp `now`.

        Returns True if an in-progress fade was preempted.
        """
        preempted = self._state == FadeState.FADING
        self._state = FadeState.FADING
        self._asset = asset
        self._t0 = now
        self._duration_s = max(0.0, duration_s)
        self._curve = curve
        return preempted

    def sample(self, now: float) -> FadeSample[T]:
        """Evaluate current state and opacity at monotonic timestamp `now`."""
        if self._state == FadeState.IDLE or self._asset is None:
            return FadeSample(state=FadeState.IDLE, asset=None, alpha=0.0)

        elapsed = now - self._t0
        if elapsed < 0.0:
            elapsed = 0.0

        if (self._duration_s <= 0.0 and elapsed > 0.0) or (
            self._duration_s > 0.0 and elapsed >= self._duration_s
        ):
            finished = self._asset
            self._state = FadeState.IDLE
            self._asset = None
            return FadeSample(
                state=FadeState.IDLE,
                asset=None,
                alpha=0.0,
                finished_asset=finished,
            )

        alpha = compute_alpha(elapsed, self._duration_s, self._curve)
        return FadeSample(state=FadeState.FADING, asset=self._asset, alpha=alpha)

    def reset(self) -> None:
        """Force transition back to IDLE."""
        self._state = FadeState.IDLE
        self._asset = None
