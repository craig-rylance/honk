"""Deterministic fade state machine for honkd."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import Generic, TypeVar

T = TypeVar("T")


class FadeState(str, Enum):
    IDLE = "IDLE"
    HOLDING = "HOLDING"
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
    elapsed_s: float = 0.0
    finished_asset: T | None = None


class FadeStateMachine(Generic[T]):
    """Tracks IDLE -> HOLDING -> FADING -> IDLE transitions and preemption."""

    def __init__(self) -> None:
        self._state: FadeState = FadeState.IDLE
        self._asset: T | None = None
        self._t0: float = 0.0
        self._hold_s: float = 0.0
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
        *,
        hold_s: float = 0.0,
    ) -> bool:
        """Start or preempt a display+fade cycle at monotonic timestamp `now`.

        Returns True if an in-progress display or fade was preempted.
        """
        preempted = self._state != FadeState.IDLE
        self._hold_s = max(0.0, hold_s)
        self._duration_s = max(0.0, duration_s)
        self._state = FadeState.HOLDING if self._hold_s > 0.0 else FadeState.FADING
        self._asset = asset
        self._t0 = now
        self._curve = curve
        return preempted

    def sample(self, now: float) -> FadeSample[T]:
        """Evaluate current state and opacity at monotonic timestamp `now`."""
        if self._state == FadeState.IDLE or self._asset is None:
            return FadeSample(state=FadeState.IDLE, asset=None, alpha=0.0)

        elapsed = now - self._t0
        if elapsed < 0.0:
            elapsed = 0.0

        total_s = self._hold_s + self._duration_s
        if (total_s <= 0.0 and elapsed > 0.0) or (total_s > 0.0 and elapsed >= total_s):
            finished = self._asset
            self._state = FadeState.IDLE
            self._asset = None
            return FadeSample(
                state=FadeState.IDLE,
                asset=None,
                alpha=0.0,
                finished_asset=finished,
            )

        if self._hold_s > 0.0 and elapsed < self._hold_s:
            self._state = FadeState.HOLDING
            return FadeSample(
                state=FadeState.HOLDING, asset=self._asset, alpha=1.0, elapsed_s=elapsed
            )

        self._state = FadeState.FADING
        fade_elapsed = elapsed - self._hold_s
        alpha = compute_alpha(fade_elapsed, self._duration_s, self._curve)
        return FadeSample(
            state=FadeState.FADING, asset=self._asset, alpha=alpha, elapsed_s=elapsed
        )

    def reset(self) -> None:
        """Force transition back to IDLE."""
        self._state = FadeState.IDLE
        self._asset = None
