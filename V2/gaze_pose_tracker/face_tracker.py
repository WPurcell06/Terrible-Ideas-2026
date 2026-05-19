"""
MediaPipe Face Landmarker wrapper (Tasks API, mediapipe ≥ 0.10).

The legacy  mp.solutions.face_mesh  API was removed in 0.10.  This module
uses the new  mp.tasks.vision.FaceLandmarker  API instead.

On first run the face_landmarker.task model (~5 MB) is downloaded once from
Google's public model-garden and saved next to this file.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Optional
import urllib.request

import cv2
import numpy as np
import mediapipe as mp
from mediapipe.tasks import python as mp_python
from mediapipe.tasks.python import vision as mp_vision

from config import (
    POSE_LANDMARK_INDICES,
    LEFT_IRIS_CENTER, RIGHT_IRIS_CENTER,
    LEFT_EYE_OUTER,  LEFT_EYE_INNER,
    RIGHT_EYE_OUTER, RIGHT_EYE_INNER,
    LEFT_EYE_TOP,    LEFT_EYE_BOTTOM,
    RIGHT_EYE_TOP,   RIGHT_EYE_BOTTOM,
)

# ── Model download ─────────────────────────────────────────────────────────────
_MODEL_PATH = Path(__file__).parent / "face_landmarker.task"
_MODEL_URL  = (
    "https://storage.googleapis.com/mediapipe-models/"
    "face_landmarker/face_landmarker/float16/1/face_landmarker.task"
)
_N_WITH_IRIS = 478    # full mesh (468) + iris (10)


def _ensure_model() -> None:
    if _MODEL_PATH.exists():
        return
    print(f"[FaceTracker] Downloading face landmarker model (~5 MB) …")
    urllib.request.urlretrieve(_MODEL_URL, _MODEL_PATH)
    print(f"[FaceTracker] Model saved to {_MODEL_PATH}")


# ── Data structures ────────────────────────────────────────────────────────────

@dataclass
class EyeData:
    iris_px:     np.ndarray   # (2,) iris centre, pixel coords
    outer_px:    np.ndarray   # (2,) temporal corner
    inner_px:    np.ndarray   # (2,) nasal corner
    top_px:      np.ndarray   # (2,) upper eyelid mid-point
    bottom_px:   np.ndarray   # (2,) lower eyelid mid-point
    iris_x_norm: float = 0.5  # 0 = outer corner, 1 = inner corner
    iris_y_norm: float = 0.5  # 0 = top eyelid,   1 = bottom eyelid


@dataclass
class FaceData:
    landmarks_norm: list        # raw NormalizedLandmark list from MediaPipe
    landmarks_px:   np.ndarray  # shape (N, 2), pixel coords
    has_iris:       bool
    left_eye:       Optional[EyeData]
    right_eye:      Optional[EyeData]
    pose_points_px: np.ndarray  # (6, 2) for solvePnP anchors
    frame_width:    int
    frame_height:   int


# ── Tracker ────────────────────────────────────────────────────────────────────

class FaceTracker:
    """One-shot IMAGE-mode face landmarker (no video-mode timestamp needed)."""

    def __init__(self) -> None:
        _ensure_model()
        base_opts = mp_python.BaseOptions(model_asset_path=str(_MODEL_PATH))
        opts = mp_vision.FaceLandmarkerOptions(
            base_options              = base_opts,
            running_mode              = mp_vision.RunningMode.IMAGE,
            num_faces                 = 1,
            min_face_detection_confidence = 0.5,
            min_face_presence_confidence  = 0.5,
            min_tracking_confidence       = 0.5,
            output_face_blendshapes          = False,
            output_facial_transformation_matrixes = False,
        )
        self._detector = mp_vision.FaceLandmarker.create_from_options(opts)

    def process(self, frame_bgr: np.ndarray) -> Optional[FaceData]:
        """Run detection on a BGR frame.  Returns None when no face found."""
        h, w = frame_bgr.shape[:2]

        # MediaPipe Tasks expect an mp.Image in SRGB format.
        rgb      = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb)
        result   = self._detector.detect(mp_image)

        if not result.face_landmarks:
            return None

        # face_landmarks[0] is a list of NormalizedLandmark objects.
        lms = result.face_landmarks[0]

        # Pixel coords for every landmark, shape (N, 2).
        lms_px = np.array(
            [[lm.x * w, lm.y * h] for lm in lms], dtype=np.float32
        )

        has_iris = len(lms) >= _N_WITH_IRIS

        if has_iris:
            left_eye  = self._build_eye(lms_px,
                                        LEFT_IRIS_CENTER,
                                        LEFT_EYE_OUTER,  LEFT_EYE_INNER,
                                        LEFT_EYE_TOP,    LEFT_EYE_BOTTOM)
            right_eye = self._build_eye(lms_px,
                                        RIGHT_IRIS_CENTER,
                                        RIGHT_EYE_OUTER, RIGHT_EYE_INNER,
                                        RIGHT_EYE_TOP,   RIGHT_EYE_BOTTOM)
        else:
            left_eye  = self._build_eye_no_iris(lms_px,
                                                 LEFT_EYE_OUTER,  LEFT_EYE_INNER,
                                                 LEFT_EYE_TOP,    LEFT_EYE_BOTTOM)
            right_eye = self._build_eye_no_iris(lms_px,
                                                 RIGHT_EYE_OUTER, RIGHT_EYE_INNER,
                                                 RIGHT_EYE_TOP,   RIGHT_EYE_BOTTOM)

        return FaceData(
            landmarks_norm  = lms,
            landmarks_px    = lms_px,
            has_iris        = has_iris,
            left_eye        = left_eye,
            right_eye       = right_eye,
            pose_points_px  = lms_px[POSE_LANDMARK_INDICES],
            frame_width     = w,
            frame_height    = h,
        )

    def close(self) -> None:
        self._detector.close()

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _build_eye(lms_px: np.ndarray,
                   iris_idx, outer_idx, inner_idx, top_idx, bot_idx) -> EyeData:
        iris   = lms_px[iris_idx]
        outer  = lms_px[outer_idx]
        inner  = lms_px[inner_idx]
        top    = lms_px[top_idx]
        bottom = lms_px[bot_idx]

        eye_w = inner[0] - outer[0]   # positive after horizontal flip
        eye_h = bottom[1] - top[1]    # positive (pixel y increases downward)

        ix_n = float((iris[0] - outer[0]) / eye_w) if abs(eye_w) > 2 else 0.5
        iy_n = float((iris[1] - top[1])   / eye_h) if abs(eye_h) > 2 else 0.5

        return EyeData(
            iris_px     = iris,
            outer_px    = outer,
            inner_px    = inner,
            top_px      = top,
            bottom_px   = bottom,
            iris_x_norm = float(np.clip(ix_n, -0.2, 1.2)),
            iris_y_norm = float(np.clip(iy_n, -0.2, 1.2)),
        )

    @staticmethod
    def _build_eye_no_iris(lms_px: np.ndarray,
                            outer_idx, inner_idx, top_idx, bot_idx) -> EyeData:
        outer  = lms_px[outer_idx]
        inner  = lms_px[inner_idx]
        top    = lms_px[top_idx]
        bottom = lms_px[bot_idx]
        iris   = (outer + inner + top + bottom) / 4
        return EyeData(
            iris_px     = iris,
            outer_px    = outer,
            inner_px    = inner,
            top_px      = top,
            bottom_px   = bottom,
            iris_x_norm = 0.5,
            iris_y_norm = 0.5,
        )
