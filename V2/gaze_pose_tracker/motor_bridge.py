"""
motor_bridge.py — 1D horizontal differential cable drive with motion prediction.

Physical model
──────────────
    Pulley A (left) ──cable──╮
                              gondola
    Pulley B (right)──cable──╯

    Move RIGHT  →  +BREL n  /  -AREL n   (tighten B, loosen A)
    Move LEFT   →  +AREL n  /  -BREL n   (tighten A, loosen B)

Position is a single signed int (steps from the zeroed centre):
    positive = right of centre
    negative = left of centre
    0        = centre (set by zero())

Limits are set during calibration:
    max_right  (positive int)
    max_left   (negative int)

Motion prediction
─────────────────
AccelStepper uses a trapezoidal velocity profile:

    speed  (steps/s)  — set by bridge.v_max  (default 12000)
    accel  (steps/s²) — set by bridge.accel  (default 2000)

After every move command the bridge records the start time, start position
and target position.  predicted_pos() integrates the profile forward in
time so the virtual display viewport tracks where the gondola physically is,
not just where it was last commanded to go.

Call bridge.tick() on a ~50 ms timer to push fresh predictions to
/tmp/vd_position.json between gaze updates.

Eye-tracking
────────────
    on_gaze(x_norm)  — x_norm in [0,1], 0.5 = centre
    deadband_norm    — fraction of gaze range with no movement (default 0.10)
    sensitivity      — overall scale factor (default 1.0)

IPC
───
    /tmp/vd_position.json  — read by viewer.swift every 100 ms to pan viewport
"""
from __future__ import annotations

import json
import math
import os
import time

from serial_client import SerialClient

VD_POSITION_FILE = "/tmp/vd_position.json"

DEFAULT_MAX_RIGHT =  800
DEFAULT_MAX_LEFT  = -800


class MotorBridge:

    def __init__(self, client: SerialClient) -> None:
        self._client = client

        # Software-tracked commanded position (steps from centre)
        self._cur_pos: int = 0

        # Calibrated travel limits
        self.max_right: int = DEFAULT_MAX_RIGHT
        self.max_left:  int = DEFAULT_MAX_LEFT

        # Motion profile parameters — keep in sync with Arduino SPEED / ACCEL
        self.v_max: float = 20000.0   # steps / s
        self.accel: float = 10000.0   # steps / s²

        # Motion prediction state
        self._move_start_t:   float = 0.0
        self._move_start_pos: float = 0.0
        self._move_target:    float = 0.0

        # Eye-tracking
        self.eye_enabled:   bool  = False
        self.deadband_norm: float = 0.10
        self.sensitivity:   float = 1.0

        # Streaming move state
        self._goal_pos: int = 0          # ultimate target (set by on_gaze / set_goal)
        self.chunk_steps: int = 500      # steps sent per tick
        self._last_chunk_t: float = 0.0
        self.chunk_interval: float = 0.35 # seconds between chunks

    # ── Zeroing ───────────────────────────────────────────────────────────────

    def zero(self) -> None:
        """Zero Arduino step counters and reset internal state to centre."""
        self._client.zero()
        self._cur_pos       = 0
        self._move_start_pos = 0.0
        self._move_target    = 0.0
        self._move_start_t   = time.monotonic()
        self._write_vd_position()

    # ── Motion prediction ─────────────────────────────────────────────────────

    def predicted_pos(self) -> float:
        """
        Estimate the gondola's current physical position (steps from centre)
        using AccelStepper's trapezoidal velocity profile.

        Triangular profile  (short moves — never reaches v_max):
            v_peak = sqrt(accel × |d|)
            t_total = 2 × v_peak / accel

        Trapezoidal profile (longer moves):
            t_accel  = v_max / accel
            d_accel  = ½ × accel × t_accel²
            d_cruise = |d| − 2 × d_accel
            t_cruise = d_cruise / v_max
            t_total  = 2 × t_accel + t_cruise
        """
        d_total = self._move_target - self._move_start_pos
        if d_total == 0.0:
            return float(self._cur_pos)

        elapsed  = time.monotonic() - self._move_start_t
        abs_d    = abs(d_total)
        direction = 1.0 if d_total > 0 else -1.0

        a  = self.accel
        vm = self.v_max

        # --- triangular vs trapezoidal ---
        v_peak = math.sqrt(a * abs_d)

        if v_peak <= vm:
            # Triangular profile
            t_half  = v_peak / a
            t_total = 2.0 * t_half
            if elapsed >= t_total:
                return float(self._move_target)
            if elapsed <= t_half:
                x = 0.5 * a * elapsed ** 2
            else:
                t2 = elapsed - t_half
                x  = abs_d / 2.0 + v_peak * t2 - 0.5 * a * t2 ** 2
        else:
            # Trapezoidal profile
            t1      = vm / a
            d1      = 0.5 * a * t1 ** 2        # distance during accel/decel
            d_cruise = abs_d - 2.0 * d1
            t_cruise = d_cruise / vm
            t_total  = 2.0 * t1 + t_cruise

            if elapsed >= t_total:
                return float(self._move_target)
            elif elapsed <= t1:
                x = 0.5 * a * elapsed ** 2
            elif elapsed <= t1 + t_cruise:
                t2 = elapsed - t1
                x  = d1 + vm * t2
            else:
                t3 = elapsed - t1 - t_cruise
                x  = d1 + d_cruise + vm * t3 - 0.5 * a * t3 ** 2

        return self._move_start_pos + direction * x

    def tick(self) -> None:
        """
        Called every ~50 ms — writes the current predicted position to
        /tmp/vd_position.json so viewer.swift tracks the gondola smoothly.
        """
        self._write_vd_position()

    def step_towards_goal(self) -> bool:
        """
        Called every ~1 second.  Sends at most chunk_steps toward _goal_pos
        so each chunk fully completes before the next is dispatched.

        500 steps at accel=2000 → triangular profile, completes in ~1 s.
        Returns True if a chunk was sent.
        """
        if not self._client.connected:
            return False

        remaining = self._goal_pos - self._cur_pos
        if remaining == 0:
            return False

        chunk = min(abs(remaining), self.chunk_steps) * (1 if remaining > 0 else -1)

        # Record this chunk for motion prediction
        self._move_start_pos = float(self.predicted_pos())
        self._move_start_t   = time.monotonic()
        self._move_target    = float(self._cur_pos + chunk)

        # Differential: right = +B/-A, left = +A/-B
        self._client.brel( chunk)
        self._client.arel(-chunk)

        self._cur_pos += chunk
        self._last_chunk_t = time.monotonic()
        self._write_vd_position()
        return True

    # ── Movement ──────────────────────────────────────────────────────────────

    def set_goal(self, target_steps: int) -> None:
        """Set the ultimate destination; step_towards_goal() advances toward it."""
        self._goal_pos = max(self.max_left, min(self.max_right, target_steps))

    def jog(self, steps: int) -> str:
        """
        Immediate differential jog (positive = right, negative = left).
        Sends all steps at once — intended for manual calibration only.
        Also updates the goal so streaming doesn't fight the jog.
        """
        if not self._client.connected:
            return ""
        self._move_start_pos = float(self.predicted_pos())
        self._move_start_t   = time.monotonic()
        self._move_target    = float(self._cur_pos + steps)

        resp_b = self._client.brel( steps)
        resp_a = self._client.arel(-steps)
        self._cur_pos  += steps
        self._goal_pos  = self._cur_pos   # sync goal so streaming doesn't re-move
        self._write_vd_position()
        return f"B:{resp_b}  A:{resp_a}"

    def jog_a_only(self, steps: int) -> str:
        """Single-motor raw jog — fine tension adjustment only."""
        return self._client.arel(steps)

    def jog_b_only(self, steps: int) -> str:
        return self._client.brel(steps)

    def stop(self) -> str:
        """Stop motors and freeze goal at current predicted position."""
        now_pos = self.predicted_pos()
        self._cur_pos        = int(round(now_pos))
        self._goal_pos       = self._cur_pos
        self._move_start_pos = now_pos
        self._move_target    = now_pos
        self._move_start_t   = time.monotonic()
        self._write_vd_position()
        return self._client.stop()

    # ── Eye-tracking ──────────────────────────────────────────────────────────

    def on_gaze(self, x_norm: float) -> bool:
        """
        Map normalised gaze x [0..1] (0.5 = centre) to a goal position.
        step_towards_goal() will stream chunks toward it on each 1 s tick.
        """
        if not self.eye_enabled:
            return False

        deviation = x_norm - 0.5
        half_db   = self.deadband_norm / 2.0

        if abs(deviation) <= half_db:
            self.set_goal(0)
            return False

        if deviation > 0:
            t = (deviation - half_db) / (0.5 - half_db)
            target = int(t * self.max_right * self.sensitivity)
        else:
            t = (-deviation - half_db) / (0.5 - half_db)
            target = int(-t * abs(self.max_left) * self.sensitivity)

        old_goal = self._goal_pos
        self.set_goal(target)
        return self._goal_pos != old_goal

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def current_pos(self) -> int:
        return self._cur_pos

    @property
    def range_steps(self) -> tuple[int, int]:
        return self.max_left, self.max_right

    # ── IPC ──────────────────────────────────────────────────────────────────

    def _write_vd_position(self) -> None:
        """
        Write /tmp/vd_position.json using the PREDICTED physical position,
        not the commanded target.  This makes the viewer viewport track
        where the gondola actually is mid-travel.

        Mapping (horizontal only, y fixed at centre):
            norm_x = (predicted − max_left) / (max_right − max_left)
            x_mm   = norm_x × 5760        ← ultrawide virtual width in mm-equiv
            y_mm   = 540                  ← fixed (1080 / 2)
        """
        span = self.max_right - self.max_left
        if span == 0:
            norm_x = 0.5
        else:
            norm_x = (self.predicted_pos() - self.max_left) / span

        norm_x = max(0.0, min(1.0, norm_x))

        try:
            payload = {
                "x_mm":    norm_x * 5760.0,   # virtual display width (mm-equiv)
                "y_mm":    540.0,              # fixed vertical centre
                "board_w": 5760.0,
                "board_h": 1080.0,
            }
            tmp = VD_POSITION_FILE + ".tmp"
            with open(tmp, "w") as f:
                json.dump(payload, f)
            os.replace(tmp, VD_POSITION_FILE)
        except OSError:
            pass
