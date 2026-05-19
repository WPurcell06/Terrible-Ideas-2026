"""
Multi-round nine-point calibration for gaze mapping.

State machine (per round)
─────────────────────────
start() ──► ROUND_INTRO ──(timer)──► COUNTDOWN ──(timer)──► COLLECTING
                                                                  │
                                                     (N frames collected)
                                                                  │
                                                          more points?
                                                         yes ◄───┘└──► no
                                                          │              │
                                                       COUNTDOWN    more rounds?
                                                                   yes ──► ROUND_INTRO
                                                                   no  ──► FITTING ──► DONE

N_ROUNDS rounds × 9 points each → N_ROUNDS×9 samples fed into one lstsq fit.
Feature vector includes both gaze angles and head-pose angles (12 features),
giving the regression enough information to correct head-position-induced drift.
With 27 samples (3×9) the 12-parameter system is well overdetermined.

Round instructions:
  Round 1 – head straight
  Round 2 – head turned slightly LEFT
  Round 3 – head turned slightly RIGHT
"""
from __future__ import annotations

import json
import time
from enum import Enum, auto
from typing import Optional

import numpy as np

from config import (
    CALIBRATION_FILE,
    CALIBRATION_POINTS_NORM,
    CALIBRATION_FRAMES_PER_POINT,
    CALIBRATION_COUNTDOWN_SECS,
)

# ── Feature vector ─────────────────────────────────────────────────────────────
# Degree-2 polynomial in (gaze_yaw, gaze_pitch, head_yaw, head_pitch).
# All angles in radians.
N_FEATURES = 12

ROUND_INSTRUCTIONS = [
    "Head straight – look at each dot",
    "Turn head slightly LEFT – keep eyes on each dot",
    "Turn head slightly RIGHT – keep eyes on each dot",
]
N_ROUNDS = len(ROUND_INSTRUCTIONS)
ROUND_INTRO_SECS = 4.0   # announcement pause between rounds


def build_feature_vector(
    gaze_yaw:   float,
    gaze_pitch: float,
    head_yaw:   float = 0.0,
    head_pitch: float = 0.0,
) -> np.ndarray:
    gy, gp, hy, hp = gaze_yaw, gaze_pitch, head_yaw, head_pitch
    return np.array([
        1.0,
        gy,  gp,  hy,  hp,
        gy * gy, gp * gp, hy * hy, hp * hp,
        gy * gp, gy * hy, gp * hp,
    ], dtype=np.float64)


# ── State machine ──────────────────────────────────────────────────────────────

class CalibState(Enum):
    IDLE        = auto()
    ROUND_INTRO = auto()   # brief announcement before each round starts
    COUNTDOWN   = auto()
    COLLECTING  = auto()
    FITTING     = auto()
    DONE        = auto()


class CalibrationManager:

    def __init__(self) -> None:
        self._state    = CalibState.IDLE
        self._weights: Optional[np.ndarray] = None   # (2, N_FEATURES)
        self._round_idx       = 0
        self._point_idx       = 0
        self._countdown_start = 0.0
        self._round_intro_start = 0.0
        self._samples_feat:   list[np.ndarray] = []
        self._samples_target: list[np.ndarray] = []
        self._buf_feat:       list[np.ndarray] = []
        self._load()

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._round_idx       = 0
        self._point_idx       = 0
        self._samples_feat    = []
        self._samples_target  = []
        self._buf_feat        = []
        self._state           = CalibState.ROUND_INTRO
        self._round_intro_start = time.monotonic()

    def reset(self) -> None:
        self._weights = None
        self._state   = CalibState.IDLE
        try:
            CALIBRATION_FILE.unlink(missing_ok=True)
        except Exception:
            pass

    def is_active(self) -> bool:
        return self._state not in (CalibState.IDLE, CalibState.DONE)

    def is_calibrated(self) -> bool:
        return self._weights is not None

    @property
    def state(self) -> CalibState:
        return self._state

    @property
    def weights(self) -> Optional[np.ndarray]:
        return self._weights

    @property
    def round_index(self) -> int:
        return self._round_idx

    @property
    def n_rounds(self) -> int:
        return N_ROUNDS

    @property
    def round_instruction(self) -> str:
        if self._round_idx < len(ROUND_INSTRUCTIONS):
            return ROUND_INSTRUCTIONS[self._round_idx]
        return ""

    @property
    def current_target_norm(self) -> Optional[tuple[float, float]]:
        if self._state in (CalibState.COUNTDOWN, CalibState.COLLECTING):
            if self._point_idx < len(CALIBRATION_POINTS_NORM):
                return CALIBRATION_POINTS_NORM[self._point_idx]
        return None

    @property
    def round_intro_remaining(self) -> float:
        if self._state != CalibState.ROUND_INTRO:
            return 0.0
        return max(0.0, ROUND_INTRO_SECS - (time.monotonic() - self._round_intro_start))

    @property
    def countdown_remaining(self) -> float:
        if self._state != CalibState.COUNTDOWN:
            return 0.0
        return max(0.0, CALIBRATION_COUNTDOWN_SECS - (time.monotonic() - self._countdown_start))

    @property
    def collect_progress(self) -> float:
        return len(self._buf_feat) / CALIBRATION_FRAMES_PER_POINT

    @property
    def point_index(self) -> int:
        return self._point_idx

    @property
    def n_points(self) -> int:
        return len(CALIBRATION_POINTS_NORM)

    def status_text(self) -> str:
        rnd = f"Round {self._round_idx + 1}/{N_ROUNDS}"
        if self._state == CalibState.IDLE:
            if self._weights is None:
                return "Not calibrated"
            return f"Calibrated  ({N_ROUNDS} rounds × {self.n_points} pts)"
        if self._state == CalibState.ROUND_INTRO:
            t = self.round_intro_remaining
            return f"{rnd}: {self.round_instruction}  ({t:.0f}s)"
        if self._state == CalibState.COUNTDOWN:
            t = self.countdown_remaining
            return f"{rnd}  –  Pt {self._point_idx + 1}/{self.n_points}  –  look at dot  ({t:.1f}s)"
        if self._state == CalibState.COLLECTING:
            pct = int(self.collect_progress * 100)
            return f"{rnd}  –  Pt {self._point_idx + 1}/{self.n_points}  –  {pct}%"
        if self._state == CalibState.FITTING:
            return "Fitting model…"
        if self._state == CalibState.DONE:
            n = N_ROUNDS * self.n_points
            return f"Calibration complete  ({n} samples, {N_FEATURES} features)"
        return ""

    def process_frame(
        self,
        gaze_yaw:   float,
        gaze_pitch: float,
        head_yaw:   float = 0.0,
        head_pitch: float = 0.0,
    ) -> None:
        """
        Drive the state machine and collect one frame of data.
        All angles in radians.
        """
        if self._state == CalibState.ROUND_INTRO:
            if self.round_intro_remaining <= 0:
                self._buf_feat        = []
                self._state           = CalibState.COUNTDOWN
                self._countdown_start = time.monotonic()

        elif self._state == CalibState.COUNTDOWN:
            if self.countdown_remaining <= 0:
                self._buf_feat = []
                self._state    = CalibState.COLLECTING

        elif self._state == CalibState.COLLECTING:
            feat = build_feature_vector(gaze_yaw, gaze_pitch, head_yaw, head_pitch)
            self._buf_feat.append(feat)

            if len(self._buf_feat) >= CALIBRATION_FRAMES_PER_POINT:
                # Commit this point.
                mean_feat = np.mean(self._buf_feat, axis=0)
                tx, ty    = CALIBRATION_POINTS_NORM[self._point_idx]
                self._samples_feat.append(mean_feat)
                self._samples_target.append(np.array([tx, ty]))
                self._point_idx += 1
                self._buf_feat  = []

                if self._point_idx >= len(CALIBRATION_POINTS_NORM):
                    # Finished all points in this round.
                    self._point_idx  = 0
                    self._round_idx += 1

                    if self._round_idx >= N_ROUNDS:
                        self._state = CalibState.FITTING
                        self._fit()
                    else:
                        # Start next round.
                        self._state             = CalibState.ROUND_INTRO
                        self._round_intro_start = time.monotonic()
                else:
                    self._state           = CalibState.COUNTDOWN
                    self._countdown_start = time.monotonic()

    # ── Internal ──────────────────────────────────────────────────────────────

    def _fit(self) -> None:
        try:
            F = np.stack(self._samples_feat,   axis=0)   # (N_ROUNDS×9, N_FEATURES)
            T = np.stack(self._samples_target, axis=0)   # (N_ROUNDS×9, 2)
            W, _, _, _ = np.linalg.lstsq(F, T, rcond=None)
            self._weights = W.T                           # (2, N_FEATURES)
            self._state   = CalibState.DONE
            self._save()
        except Exception as exc:
            print(f"[Calibration] Fit failed: {exc}")
            self._state = CalibState.IDLE

    def _save(self) -> None:
        if self._weights is None:
            return
        try:
            CALIBRATION_FILE.write_text(json.dumps({
                "weights":    self._weights.tolist(),
                "n_features": N_FEATURES,
                "n_rounds":   N_ROUNDS,
            }, indent=2))
        except Exception as exc:
            print(f"[Calibration] Save failed: {exc}")

    def _load(self) -> None:
        if not CALIBRATION_FILE.exists():
            return
        try:
            data = json.loads(CALIBRATION_FILE.read_text())
            W = np.array(data["weights"], dtype=np.float64)
            if W.shape == (2, N_FEATURES):
                self._weights = W
                rounds = data.get("n_rounds", "?")
                print(f"[Calibration] Loaded  ({rounds} rounds, {N_FEATURES} features)")
            else:
                print(f"[Calibration] Shape mismatch {W.shape} vs (2, {N_FEATURES}) – ignoring.")
        except Exception as exc:
            print(f"[Calibration] Load failed: {exc}")
