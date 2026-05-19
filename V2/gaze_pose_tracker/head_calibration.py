"""
Head-tilt correction calibration.

After the eye calibration maps gaze angles → normalised wall position [0,1]²,
residual drift may remain when the user moves their head.  This module fits a
simple additive correction:

    corrected_x_norm = eye_x_norm + kx * head_yaw_rad
    corrected_y_norm = eye_y_norm + ky * head_pitch_rad

kx and ky are two scalars (units: normalised-wall-position per radian).

Calibration procedure
─────────────────────
The user fixates on the wall centre (0.5, 0.5 in normalised coords) and slowly
rotates their head left/right and up/down while the app collects frames.
We solve:

    kx = lstsq( head_yaw_samples,   (0.5 - eye_x_norm_samples) )
    ky = lstsq( head_pitch_samples, (0.5 - eye_y_norm_samples) )

Because the target is always 0.5, we need enough variation in head angle
(≥ 3° std dev) for a stable fit.  The app collects 90 frames (~3 s at 30 fps)
and checks this condition before accepting the result.

Storage: ~/.gaze_tracker/head_calibration.json
"""
from __future__ import annotations

import json
import pathlib
from enum import Enum, auto
from typing import Optional

import numpy as np

HEAD_CAL_FILE = pathlib.Path.home() / ".gaze_tracker" / "head_calibration.json"

COLLECT_FRAMES  = 90           # frames to collect (~3 s at 30 fps)
MIN_HEAD_STD_DEG = 3.0         # minimum head movement needed for a stable fit


class HeadCalState(Enum):
    IDLE       = auto()
    COLLECTING = auto()
    DONE       = auto()


class HeadCalibration:
    """
    Two-parameter additive head-tilt correction on top of the eye calibration.

    Must have a fitted eye calibration before this is meaningful: the eye_x/y
    values passed to process_frame should come from applying the eye-calibration
    weights to the current gaze feature vector.
    """

    def __init__(self) -> None:
        self._kx: float = 0.0
        self._ky: float = 0.0
        self._state = HeadCalState.IDLE
        self._buf_hy:  list[float] = []
        self._buf_hp:  list[float] = []
        self._buf_ex:  list[float] = []
        self._buf_ey:  list[float] = []
        self._load()

    # ── Public API ────────────────────────────────────────────────────────────

    def start(self) -> None:
        self._buf_hy  = []
        self._buf_hp  = []
        self._buf_ex  = []
        self._buf_ey  = []
        self._state   = HeadCalState.COLLECTING

    def reset(self) -> None:
        self._kx    = 0.0
        self._ky    = 0.0
        self._state = HeadCalState.IDLE
        try:
            HEAD_CAL_FILE.unlink(missing_ok=True)
        except Exception:
            pass

    @property
    def state(self) -> HeadCalState:
        return self._state

    @property
    def is_calibrated(self) -> bool:
        return self._kx != 0.0 or self._ky != 0.0

    @property
    def kx(self) -> float:
        return self._kx

    @property
    def ky(self) -> float:
        return self._ky

    @property
    def collect_progress(self) -> float:
        return min(len(self._buf_hy) / COLLECT_FRAMES, 1.0)

    def process_frame(
        self,
        head_yaw_rad:   float,
        head_pitch_rad: float,
        eye_x_norm:     float,
        eye_y_norm:     float,
    ) -> None:
        """
        Collect a sample.  eye_x/y_norm should be what the eye calibration
        predicts for the current frame (in [0,1] normalised wall space).
        The assumption is that the user is fixating the wall centre (0.5, 0.5).
        """
        if self._state != HeadCalState.COLLECTING:
            return
        self._buf_hy.append(head_yaw_rad)
        self._buf_hp.append(head_pitch_rad)
        self._buf_ex.append(eye_x_norm)
        self._buf_ey.append(eye_y_norm)
        if len(self._buf_hy) >= COLLECT_FRAMES:
            self._fit()

    def correct(
        self,
        wall_x_norm:    float,
        wall_y_norm:    float,
        head_yaw_rad:   float,
        head_pitch_rad: float,
    ) -> tuple[float, float]:
        """Apply the additive head-tilt correction (no-op if not calibrated)."""
        return (
            wall_x_norm + self._kx * head_yaw_rad,
            wall_y_norm + self._ky * head_pitch_rad,
        )

    def status_text(self) -> str:
        if self._state == HeadCalState.COLLECTING:
            pct = int(self.collect_progress * 100)
            return f"Head cal collecting…  {pct}%"
        if self.is_calibrated:
            return f"Head cal ✓  kx={self._kx:+.2f}  ky={self._ky:+.2f}"
        return "Head cal: none"

    # ── Internal ──────────────────────────────────────────────────────────────

    def _fit(self) -> None:
        hy = np.array(self._buf_hy)
        hp = np.array(self._buf_hp)
        ex = np.array(self._buf_ex)
        ey = np.array(self._buf_ey)

        target_x = 0.5 - ex   # how far off eye-cal is from wall centre
        target_y = 0.5 - ey

        if np.degrees(np.std(hy)) >= MIN_HEAD_STD_DEG:
            kx, _, _, _ = np.linalg.lstsq(hy[:, None], target_x, rcond=None)
            self._kx = float(kx[0])

        if np.degrees(np.std(hp)) >= MIN_HEAD_STD_DEG:
            ky, _, _, _ = np.linalg.lstsq(hp[:, None], target_y, rcond=None)
            self._ky = float(ky[0])

        self._state = HeadCalState.DONE
        self._save()

    def _save(self) -> None:
        HEAD_CAL_FILE.parent.mkdir(parents=True, exist_ok=True)
        HEAD_CAL_FILE.write_text(
            json.dumps({"kx": self._kx, "ky": self._ky}, indent=2)
        )

    def _load(self) -> None:
        if not HEAD_CAL_FILE.exists():
            return
        try:
            data = json.loads(HEAD_CAL_FILE.read_text())
            self._kx = float(data.get("kx", 0.0))
            self._ky = float(data.get("ky", 0.0))
        except Exception:
            pass
