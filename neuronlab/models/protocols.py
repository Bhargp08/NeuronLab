"""Step-current protocols: piecewise-constant input currents ``I(t)``.

A protocol is a callable ``I(t) -> float`` with a ``breakpoints`` attribute (times inside the
run where the value jumps). ``simulate`` splits the run at the breakpoints so that no solver
step straddles a jump. Intervals are closed on the left: ``I(breakpoint)`` is the new value.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Tuple


def _finite(**values: float) -> None:
    for name, x in values.items():
        if not math.isfinite(x):
            raise ValueError(f"{name} must be finite, got {x!r}")


@dataclass(frozen=True)
class StepCurrent:
    """``amplitude`` on ``t_on <= t < t_off``, ``baseline`` elsewhere."""

    amplitude: float
    t_on: float = 0.0
    t_off: float = math.inf
    baseline: float = 0.0

    def __post_init__(self):
        _finite(amplitude=self.amplitude, t_on=self.t_on, baseline=self.baseline)
        if math.isnan(self.t_off) or not self.t_off > self.t_on:
            raise ValueError("t_off must be greater than t_on")

    def __call__(self, t: float) -> float:
        return self.amplitude if self.t_on <= t < self.t_off else self.baseline

    @property
    def breakpoints(self) -> Tuple[float, ...]:
        return tuple(x for x in (self.t_on, self.t_off) if math.isfinite(x))


@dataclass(frozen=True)
class Staircase:
    """Consecutive levels of equal ``duration`` starting at ``t_on``; ``baseline`` outside them."""

    levels: Tuple[float, ...]
    duration: float
    t_on: float = 0.0
    baseline: float = 0.0

    def __post_init__(self):
        levels = tuple(float(x) for x in self.levels)
        if not levels:
            raise ValueError("levels must not be empty")
        object.__setattr__(self, "levels", levels)
        _finite(duration=self.duration, t_on=self.t_on, baseline=self.baseline, **{f"levels[{i}]": x for i, x in enumerate(levels)})
        if not self.duration > 0:
            raise ValueError("duration must be positive")

    def __call__(self, t: float) -> float:
        k = math.floor((t - self.t_on) / self.duration)
        return self.levels[k] if 0 <= k < len(self.levels) else self.baseline

    @property
    def breakpoints(self) -> Tuple[float, ...]:
        return tuple(self.t_on + k * self.duration for k in range(len(self.levels) + 1))


def constant(amplitude: float) -> StepCurrent:
    """A current that is ``amplitude`` for the whole run."""
    return StepCurrent(amplitude)
