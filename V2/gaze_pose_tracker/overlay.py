"""
OpenCV drawing routines for the augmented-reality overlay.

All functions take a *frame* (BGR ndarray) and draw in-place, then return it.
"""
from __future__ import annotations

import math
from typing import Optional

import cv2
import numpy as np

from config import (
    COLOR_LANDMARKS, COLOR_IRIS,
    COLOR_GAZE_VECTOR, COLOR_POSE_X, COLOR_POSE_Y, COLOR_POSE_Z,
    COLOR_GAZE_POINT,
    CALIBRATION_POINTS_NORM,
)
from face_tracker import FaceData
from head_pose import PoseData
from gaze_estimator import GazeResult
from calibration import CalibrationManager, CalibState, N_ROUNDS


# ── Landmark key indices to draw (subset of 468 for clarity) ─────────────────
# Face oval + eyes + nose + mouth – keeps the overlay readable.
_FACE_OVAL = [
    10,  338, 297, 332, 284, 251, 389, 356, 454,
    323, 361, 288, 397, 365, 379, 378, 400, 377,
    152, 148, 176, 149, 150, 136, 172, 58,  132,
    93,  234, 127, 162, 21,  54,  103, 67,  109,
]
_LEFT_EYE_CONTOUR  = [33, 7, 163, 144, 145, 153, 154, 155, 133,
                       246, 161, 160, 159, 158, 157, 173]
_RIGHT_EYE_CONTOUR = [263, 249, 390, 373, 374, 380, 381, 382, 362,
                       466, 388, 387, 386, 385, 384, 398]
_NOSE_CONTOUR      = [1, 2, 5, 4, 45, 275, 197, 195, 5]
_MOUTH_CONTOUR     = [61, 185, 40, 39, 37, 0, 267, 269, 270,
                      409, 291, 375, 321, 405, 314, 17, 84, 181, 91, 146]


def draw_landmarks(frame: np.ndarray, face: FaceData) -> np.ndarray:
    """Draw the face-mesh key-point overlay."""
    lms = face.landmarks_px

    def draw_loop(indices: list[int], color, closed: bool = True) -> None:
        pts = lms[indices].astype(np.int32).reshape(-1, 1, 2)
        cv2.polylines(frame, [pts], closed, color, 1, cv2.LINE_AA)

    draw_loop(_FACE_OVAL,         COLOR_LANDMARKS)
    draw_loop(_LEFT_EYE_CONTOUR,  COLOR_LANDMARKS)
    draw_loop(_RIGHT_EYE_CONTOUR, COLOR_LANDMARKS)
    draw_loop(_NOSE_CONTOUR,      COLOR_LANDMARKS, closed=False)
    draw_loop(_MOUTH_CONTOUR,     COLOR_LANDMARKS)
    return frame


def draw_iris(frame: np.ndarray, face: FaceData) -> np.ndarray:
    """Draw iris centres and eye-corner anchors."""
    if face.left_eye is not None:
        cx, cy = face.left_eye.iris_px.astype(int)
        cv2.circle(frame, (cx, cy), 4, COLOR_IRIS, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 10, COLOR_IRIS, 1,  cv2.LINE_AA)

    if face.right_eye is not None:
        cx, cy = face.right_eye.iris_px.astype(int)
        cv2.circle(frame, (cx, cy), 4, COLOR_IRIS, -1, cv2.LINE_AA)
        cv2.circle(frame, (cx, cy), 10, COLOR_IRIS, 1,  cv2.LINE_AA)
    return frame


def draw_head_pose_axes(frame: np.ndarray, pose: PoseData) -> np.ndarray:
    """
    Draw three colour-coded 3-D axes originating at the nose tip.
      Red   → X  (head's right)
      Green → Y  (head's down)
      Blue  → Z  (out of the nose, toward the camera)
    """
    o  = pose.axis_origin_px
    px = pose.axis_x_px
    py = pose.axis_y_px
    pz = pose.axis_z_px

    cv2.arrowedLine(frame, o, px, COLOR_POSE_X, 2, cv2.LINE_AA, tipLength=0.3)
    cv2.arrowedLine(frame, o, py, COLOR_POSE_Y, 2, cv2.LINE_AA, tipLength=0.3)
    cv2.arrowedLine(frame, o, pz, COLOR_POSE_Z, 2, cv2.LINE_AA, tipLength=0.3)

    # Labels
    cv2.putText(frame, "X", px, cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_POSE_X, 1, cv2.LINE_AA)
    cv2.putText(frame, "Y", py, cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_POSE_Y, 1, cv2.LINE_AA)
    cv2.putText(frame, "Z", pz, cv2.FONT_HERSHEY_SIMPLEX, 0.45, COLOR_POSE_Z, 1, cv2.LINE_AA)
    return frame


def draw_gaze_vector(frame: np.ndarray, face: FaceData, gaze: GazeResult) -> np.ndarray:
    """
    Draw a line from the iris mid-point toward the estimated gaze target.
    """
    # Mid-point between both irises (or fallback to frame centre).
    pts = []
    if face.left_eye  is not None: pts.append(face.left_eye.iris_px)
    if face.right_eye is not None: pts.append(face.right_eye.iris_px)
    if not pts:
        return frame
    eye_mid = np.mean(pts, axis=0).astype(int)

    gaze_pt = (int(gaze.gaze_x_px), int(gaze.gaze_y_px))
    cv2.arrowedLine(frame, tuple(eye_mid), gaze_pt, COLOR_GAZE_VECTOR,
                    2, cv2.LINE_AA, tipLength=0.06)
    return frame


def draw_gaze_point(frame: np.ndarray, gaze: GazeResult) -> np.ndarray:
    """Draw the projected gaze point as a crosshair + circle."""
    gx = int(gaze.gaze_x_px)
    gy = int(gaze.gaze_y_px)
    r  = 18
    cv2.circle(frame, (gx, gy), r, COLOR_GAZE_POINT, 2, cv2.LINE_AA)
    cv2.circle(frame, (gx, gy), 3, COLOR_GAZE_POINT, -1, cv2.LINE_AA)
    cv2.line(frame, (gx - r - 6, gy), (gx + r + 6, gy), COLOR_GAZE_POINT, 1, cv2.LINE_AA)
    cv2.line(frame, (gx, gy - r - 6), (gx, gy + r + 6), COLOR_GAZE_POINT, 1, cv2.LINE_AA)
    label = f"({gx}, {gy})"
    cv2.putText(frame, label, (gx + r + 8, gy + 5),
                cv2.FONT_HERSHEY_SIMPLEX, 0.4, COLOR_GAZE_POINT, 1, cv2.LINE_AA)
    return frame


def draw_smoothed_gaze_point(
    frame: np.ndarray, x: float, y: float
) -> np.ndarray:
    """
    Draw the slow-moving average gaze dot — a larger, semi-transparent filled
    circle in orange to distinguish it from the live crosshair.
    """
    gx, gy = int(x), int(y)
    r = 28
    # Semi-transparent fill via addWeighted.
    ovl = frame.copy()
    cv2.circle(ovl, (gx, gy), r, (0, 140, 255), -1, cv2.LINE_AA)   # orange fill
    cv2.addWeighted(ovl, 0.35, frame, 0.65, 0, frame)
    cv2.circle(frame, (gx, gy), r, (0, 140, 255), 2, cv2.LINE_AA)  # solid ring
    return frame


def draw_calibration_overlay(
    frame: np.ndarray,
    calib: CalibrationManager,
) -> np.ndarray:
    """
    Draw the calibration target dot and status text during calibration.
    """
    h, w = frame.shape[:2]
    state = calib.state
    target = calib.current_target_norm

    if target is None:
        # ROUND_INTRO: no dot yet — just show the instruction banner and return.
        if state == CalibState.ROUND_INTRO:
            banner_h = 60
            ovl = frame.copy()
            cv2.rectangle(ovl, (0, 0), (w, banner_h), (0, 0, 0), -1)
            cv2.addWeighted(ovl, 0.6, frame, 0.4, 0, frame)
            rnd_str = f"Round {calib.round_index + 1}/{N_ROUNDS}"
            cv2.putText(frame, rnd_str, (10, 22),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.65, (0, 220, 255), 1, cv2.LINE_AA)
            cv2.putText(frame, calib.round_instruction, (10, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
            t = calib.round_intro_remaining
            cv2.putText(frame, f"Starting in {t:.0f}s…", (w - 200, 48),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.5, (180, 180, 180), 1, cv2.LINE_AA)
        return frame

    tx = int(target[0] * w)
    ty = int(target[1] * h)

    if state == CalibState.COUNTDOWN:
        secs = calib.countdown_remaining
        # Pulsing yellow dot: size shrinks as countdown nears zero.
        frac  = secs / 2.5
        radius = int(30 * frac + 10)
        color  = (0, 200, 255)   # yellow
        cv2.circle(frame, (tx, ty), radius + 4, (0, 0, 0), 2, cv2.LINE_AA)  # shadow
        cv2.circle(frame, (tx, ty), radius, color, -1, cv2.LINE_AA)
        cv2.putText(frame, f"{secs:.1f}s", (tx + radius + 6, ty + 6),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.55, color, 1, cv2.LINE_AA)

    elif state == CalibState.COLLECTING:
        # Green filled dot with a progress arc.
        cv2.circle(frame, (tx, ty), 14, (0, 200, 0), -1, cv2.LINE_AA)
        # Arc showing collection progress.
        pct   = calib.collect_progress
        angle = int(360 * pct)
        cv2.ellipse(frame, (tx, ty), (22, 22), -90, 0, angle,
                    (0, 255, 100), 3, cv2.LINE_AA)

    # Dark semi-transparent instruction banner at top.
    banner_h = 34
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, 0), (w, banner_h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.5, frame, 0.5, 0, frame)
    msg = calib.status_text()
    cv2.putText(frame, msg, (10, 23),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 1, cv2.LINE_AA)

    return frame


def draw_status_bar(
    frame: np.ndarray,
    status: str,
    pose: Optional[PoseData],
    gaze: Optional[GazeResult],
) -> np.ndarray:
    """
    Translucent HUD at the bottom of the frame with tracking stats.
    """
    h, w = frame.shape[:2]
    bar_h = 26
    overlay = frame.copy()
    cv2.rectangle(overlay, (0, h - bar_h), (w, h), (0, 0, 0), -1)
    cv2.addWeighted(overlay, 0.55, frame, 0.45, 0, frame)

    parts = [f"  {status}"]
    if pose is not None:
        parts.append(
            f"  yaw {pose.yaw:+.1f}°  pitch {pose.pitch:+.1f}°  roll {pose.roll:+.1f}°"
        )
    if gaze is not None:
        parts.append(
            f"  gaze ({gaze.gaze_x_px:.0f}, {gaze.gaze_y_px:.0f})"
            + ("  [CAL]" if gaze.is_calibrated else "")
        )
    text = "  |  ".join(parts)
    cv2.putText(frame, text, (6, h - 8),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (220, 220, 220), 1, cv2.LINE_AA)
    return frame
