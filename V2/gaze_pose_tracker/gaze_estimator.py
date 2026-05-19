"""
Gaze estimator backed by ptgaze (ETH-XGaze, ResNet-18).

Why the numpy patch
───────────────────
ptgaze was written against numpy < 1.24 which allowed  np.float, np.int, etc.
Those aliases were removed in numpy 2.0.  We restore them before importing any
ptgaze symbol so that the underlying solvePnP calls inside ptgaze work.

Architecture
────────────
ptgaze runs its own face detector (dlib) on the raw BGR frame and normalises
the eye-patch image for head pose before feeding it to the gaze network.
This is completely separate from our MediaPipe face tracker, which is kept
only for the head-pose-axes / landmark overlay.

Output: GazeResult with
  gaze_yaw_rad   – yaw   in camera space, radians (+→ right in mirror view)
  gaze_pitch_rad – pitch in camera space, radians (+→ downward)
  gaze_x_px / gaze_y_px – EMA-smoothed projected point in frame pixels
  is_calibrated  – whether calibration weights were applied
  feature_vec    – (N_FEATURES,) for use by CalibrationManager
"""
from __future__ import annotations

# ── Numpy compatibility patch for ptgaze (must come first) ───────────────────
import numpy as _np
_np.float   = _np.float64    # type: ignore[attr-defined]
_np.int     = _np.int64      # type: ignore[attr-defined]
_np.bool    = _np.bool_      # type: ignore[attr-defined]
_np.complex = _np.complex128 # type: ignore[attr-defined]

import pathlib
import logging
from dataclasses import dataclass
from typing import Optional

import numpy as np
import ptgaze
from omegaconf import OmegaConf
from ptgaze.utils import expanduser_all, download_ethxgaze_model
from ptgaze.gaze_estimator import GazeEstimator as _PtGaze
from ptgaze.common.face_parts import FaceParts

from config import GAZE_SMOOTH_ALPHA

logger = logging.getLogger(__name__)

# Number of polynomial features – must match calibration.py.
N_FEATURES = 6

_PTGAZE_ROOT = pathlib.Path(ptgaze.__file__).parent


# ── Feature vector ─────────────────────────────────────────────────────────────

def build_feature_vector(gaze_yaw: float, gaze_pitch: float) -> np.ndarray:
    """
    Degree-2 polynomial expansion of the two gaze angles (radians).

    Features: [1, yaw, pitch, yaw², pitch², yaw·pitch]

    These are the raw output of the neural-network gaze estimator, NOT iris
    pixel positions, so they are already head-pose-corrected and have real
    physical meaning (direction in camera space).
    """
    return np.array([
        1.0,
        gaze_yaw,
        gaze_pitch,
        gaze_yaw   ** 2,
        gaze_pitch  ** 2,
        gaze_yaw * gaze_pitch,
    ], dtype=np.float64)


# ── Result dataclass ──────────────────────────────────────────────────────────

@dataclass
class GazeResult:
    gaze_x_px:     float           # projected gaze point, pixel x
    gaze_y_px:     float           # projected gaze point, pixel y
    gaze_yaw_rad:  float           # neural-net yaw   (radians)
    gaze_pitch_rad: float          # neural-net pitch (radians)
    is_calibrated: bool
    feature_vec:   Optional[np.ndarray]  # (N_FEATURES,) for CalibrationManager


# ── Estimator ─────────────────────────────────────────────────────────────────

class GazeEstimator:
    """
    Wraps ptgaze's ETH-XGaze ResNet-18 gaze estimator.

    On first instantiation the model weights (~43 MB) are downloaded once to
    ~/.ptgaze/models/ and cached for all future sessions.
    """

    def __init__(self) -> None:
        download_ethxgaze_model()

        config = OmegaConf.load(str(_PTGAZE_ROOT / "data/configs/eth-xgaze.yaml"))
        config.PACKAGE_ROOT = str(_PTGAZE_ROOT)
        config.device = "cpu"
        # Use dlib face detector: avoids the broken mediapipe.solutions API
        # in newer mediapipe (0.10+) while still using FaceModel68 internally.
        config.face_detector.mode = "dlib"
        config.face_detector.mediapipe_max_num_faces = 1
        expanduser_all(config)
        OmegaConf.set_readonly(config, True)

        self._pt     = _PtGaze(config)
        self._smooth_x: Optional[float] = None
        self._smooth_y: Optional[float] = None

    def reset(self) -> None:
        """Reset the EMA smoother (call when tracking is lost / restarted)."""
        self._smooth_x = None
        self._smooth_y = None

    def estimate(
        self,
        frame_bgr: np.ndarray,
        weights: Optional[np.ndarray],
        frame_w: int,
        frame_h: int,
    ) -> Optional[GazeResult]:
        """
        Run gaze estimation on a BGR frame.

        Parameters
        ----------
        frame_bgr : BGR frame (after horizontal flip for mirror display)
        weights   : calibration weight matrix (2, N_FEATURES) or None
        frame_w/h : frame dimensions (should match frame_bgr.shape)

        Returns None when no face is detected in this frame.
        """
        try:
            faces = self._pt.detect_faces(frame_bgr)
        except Exception as exc:
            logger.warning("ptgaze detect_faces: %s", exc)
            return None

        if not faces:
            return None

        face = faces[0]
        try:
            self._pt.estimate_gaze(frame_bgr, face)
        except Exception as exc:
            logger.warning("ptgaze estimate_gaze: %s", exc)
            return None

        if face.gaze_vector is None:
            return None

        # Convert the 3-D gaze unit-vector to (pitch, yaw) angles in radians.
        # vector_to_angle: pitch = arcsin(-y),  yaw = arctan2(-x, -z)
        #   pitch > 0 → looking downward (positive y in camera = downward in image)
        #   yaw   > 0 → looking to the right in camera space
        angles = FaceParts.vector_to_angle(face.gaze_vector)
        gaze_pitch_rad = float(angles[0])
        gaze_yaw_rad   = float(angles[1])

        feat = build_feature_vector(gaze_yaw_rad, gaze_pitch_rad)

        # ── Screen-space mapping ──────────────────────────────────────────────
        if weights is not None:
            gaze_norm = weights @ feat                 # shape (2,)
            raw_x = float(np.clip(gaze_norm[0], 0.0, 1.0)) * frame_w
            raw_y = float(np.clip(gaze_norm[1], 0.0, 1.0)) * frame_h
            is_cal = True
        else:
            raw_x, raw_y = self._heuristic(gaze_yaw_rad, gaze_pitch_rad, frame_w, frame_h)
            is_cal = False

        # ── EMA smoothing ─────────────────────────────────────────────────────
        alpha = GAZE_SMOOTH_ALPHA
        if self._smooth_x is None:
            self._smooth_x, self._smooth_y = raw_x, raw_y
        else:
            self._smooth_x = alpha * raw_x + (1 - alpha) * self._smooth_x
            self._smooth_y = alpha * raw_y + (1 - alpha) * self._smooth_y

        return GazeResult(
            gaze_x_px      = self._smooth_x,
            gaze_y_px      = self._smooth_y,
            gaze_yaw_rad   = gaze_yaw_rad,
            gaze_pitch_rad = gaze_pitch_rad,
            is_calibrated  = is_cal,
            feature_vec    = feat,
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _heuristic(yaw: float, pitch: float, w: int, h: int) -> tuple[float, float]:
        """
        Rule-of-thumb uncalibrated screen mapping.

        ETH-XGaze outputs gaze in the normalised camera coordinate system
        (after head-pose correction).  yaw=0, pitch=0 means looking straight
        at the camera.  The field-of-view of a typical webcam is ~60° H / 40°
        V, so ±30° yaw fills the full horizontal range.

        The sign of the yaw correction below (−yaw) is chosen so that
        looking to the *right* in the mirrored view moves the dot rightward.
        This may be off by a sign depending on which way the frame was flipped;
        calibration will correct it automatically.
        """
        gaze_x = np.clip(0.5 - yaw   / np.radians(50), 0.0, 1.0)
        gaze_y = np.clip(0.5 + pitch / np.radians(35), 0.0, 1.0)
        return float(gaze_x * w), float(gaze_y * h)
