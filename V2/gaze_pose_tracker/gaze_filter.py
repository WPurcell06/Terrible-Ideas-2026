"""
OneEuro filter for smoothing 2-D gaze/pointer positions.

OneEuro adapts its cutoff frequency to the speed of movement:
  - Stationary: high smoothing (low cutoff) → noise suppressed
  - Fast movement: low smoothing (high cutoff) → lag suppressed

Parameters (good defaults for a wall-pointing application at ~30 fps):
  min_cutoff  – Hz, controls smoothing when still (lower → smoother but more lag)
  beta        – speed coefficient (higher → faster adaptation, less lag on fast moves)
  d_cutoff    – Hz cutoff for the derivative low-pass (keep at 1.0)

Reference: Casiez et al. 2012, "1€ Filter: A Simple Speed-based Low-pass Filter
           for Noisy Input in Interactive Systems"
"""
from __future__ import annotations

import math
import time


class _LowPassFilter:
    def __init__(self) -> None:
        self._y: float | None = None

    def __call__(self, x: float, alpha: float) -> float:
        if self._y is None:
            self._y = x
        else:
            self._y = alpha * x + (1.0 - alpha) * self._y
        return self._y

    def reset(self) -> None:
        self._y = None

    @property
    def value(self) -> float | None:
        return self._y


class OneEuroFilter:
    """Single-axis OneEuro filter."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self._min_cutoff = min_cutoff
        self._beta       = beta
        self._d_cutoff   = d_cutoff
        self._x_filt  = _LowPassFilter()
        self._dx_filt = _LowPassFilter()
        self._last_t: float | None = None

    @staticmethod
    def _alpha(cutoff: float, dt: float) -> float:
        tau = 1.0 / (2.0 * math.pi * cutoff)
        return 1.0 / (1.0 + tau / dt)

    def filter(self, x: float, t: float | None = None) -> float:
        if t is None:
            t = time.monotonic()
        dt = (t - self._last_t) if self._last_t is not None else (1.0 / 30.0)
        dt = max(dt, 1e-6)
        self._last_t = t

        a_d  = self._alpha(self._d_cutoff, dt)
        prev = self._x_filt.value if self._x_filt.value is not None else x
        dx   = (x - prev) / dt
        dx_hat = self._dx_filt(dx, a_d)

        cutoff = self._min_cutoff + self._beta * abs(dx_hat)
        return self._x_filt(x, self._alpha(cutoff, dt))

    def reset(self) -> None:
        self._x_filt.reset()
        self._dx_filt.reset()
        self._last_t = None


class OneEuroFilter2D:
    """Two-axis OneEuro filter for (x, y) positions."""

    def __init__(
        self,
        min_cutoff: float = 1.0,
        beta: float = 0.007,
        d_cutoff: float = 1.0,
    ) -> None:
        self._fx = OneEuroFilter(min_cutoff, beta, d_cutoff)
        self._fy = OneEuroFilter(min_cutoff, beta, d_cutoff)

    def filter(
        self,
        x: float,
        y: float,
        t: float | None = None,
    ) -> tuple[float, float]:
        if t is None:
            t = time.monotonic()
        return self._fx.filter(x, t), self._fy.filter(y, t)

    def reset(self) -> None:
        self._fx.reset()
        self._fy.reset()
