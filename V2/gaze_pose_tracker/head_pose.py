"""
Head-pose estimation via OpenCV solvePnP.

Math overview
─────────────
We supply six 2-D facial landmark positions (pixels) and corresponding
approximate 3-D positions on a generic face model (mm).  OpenCV's solvePnP()
finds the rotation vector (rvec) and translation vector (tvec) that maps the
3-D model onto the 2-D image, i.e. the camera-relative pose of the face.

The rotation vector is converted to a 3×3 rotation matrix with Rodrigues(), then
decomposed into intrinsic XYZ Euler angles:

  • Pitch – nod (+ = nose down)
  • Yaw   – turn (+ = face turning to its left = viewer's right in mirror mode)
  • Roll  – tilt (+ = head tilted to the subject's right = viewer's left)

Camera intrinsics are approximated as:
  focal_length ≈ image_width_px  (reasonable for a typical webcam FOV ~60°)
  principal_point = image centre
  no lens distortion
"""
from __future__ import annotations
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np

from config import MODEL_POINTS_3D
from face_tracker import FaceData


@dataclass
class PoseData:
    rvec:  np.ndarray   # (3, 1) rotation vector from solvePnP
    tvec:  np.ndarray   # (3, 1) translation vector
    yaw:   float        # degrees
    pitch: float        # degrees
    roll:  float        # degrees
    nose_px: np.ndarray # (2,)  nose tip in pixel space
    # 2-D projections of the three axis end-points (pixel space, int)
    axis_x_px: Tuple[int, int]
    axis_y_px: Tuple[int, int]
    axis_z_px: Tuple[int, int]
    axis_origin_px: Tuple[int, int]


class HeadPoseEstimator:

    AXIS_LEN_MM = 60.0   # length of the drawn 3-D axes in mm

    def estimate(self, face: FaceData) -> Optional[PoseData]:
        """Return PoseData or None if solvePnP fails."""
        w, h = face.frame_width, face.frame_height

        camera_matrix, dist_coeffs = self._camera_intrinsics(w, h)

        points_2d = face.pose_points_px.astype(np.float64)

        ok, rvec, tvec = cv2.solvePnP(
            MODEL_POINTS_3D,
            points_2d,
            camera_matrix,
            dist_coeffs,
            flags=cv2.SOLVEPNP_ITERATIVE,
        )
        if not ok:
            return None

        yaw, pitch, roll = self._euler_from_rvec(rvec)

        # Project 3-D axes onto 2-D for drawing.
        L = self.AXIS_LEN_MM
        axes_3d = np.float32([
            [0, 0,  0],      # origin (nose tip)
            [L, 0,  0],      # +X  →  head's right
            [0, L,  0],      # +Y  →  head's down
            [0, 0, -L],      # -Z  →  out of the nose toward the camera
        ])
        proj, _ = cv2.projectPoints(axes_3d, rvec, tvec, camera_matrix, dist_coeffs)
        proj = proj.reshape(-1, 2).astype(int)

        return PoseData(
            rvec            = rvec,
            tvec            = tvec,
            yaw             = float(yaw),
            pitch           = float(pitch),
            roll            = float(roll),
            nose_px         = face.pose_points_px[0],
            axis_origin_px  = tuple(proj[0]),
            axis_x_px       = tuple(proj[1]),
            axis_y_px       = tuple(proj[2]),
            axis_z_px       = tuple(proj[3]),
        )

    # ── Helpers ───────────────────────────────────────────────────────────────

    @staticmethod
    def _camera_intrinsics(
        w: int, h: int
    ) -> Tuple[np.ndarray, np.ndarray]:
        """
        Approximate camera matrix for a standard webcam.

        focal_length ≈ image_width assumes the horizontal FOV is ~52°,
        which is typical for built-in webcams.
        """
        f = float(w)
        camera_matrix = np.array([
            [f,    0,  w / 2.0],
            [0,    f,  h / 2.0],
            [0,    0,  1.0     ],
        ], dtype=np.float64)
        dist_coeffs = np.zeros((4, 1), dtype=np.float64)
        return camera_matrix, dist_coeffs

    @staticmethod
    def _euler_from_rvec(rvec: np.ndarray) -> Tuple[float, float, float]:
        """
        Convert a Rodrigues rotation vector to (yaw, pitch, roll) in degrees.

        Uses the ZYX convention (intrinsic rotations applied R_z → R_y → R_x).

        Returns (yaw_deg, pitch_deg, roll_deg).
        """
        R, _ = cv2.Rodrigues(rvec)

        # R is a 3×3 rotation matrix.
        # We decompose as R = Rz(yaw) * Ry(pitch) * Rx(roll).
        sy = np.sqrt(R[0, 0] ** 2 + R[1, 0] ** 2)
        singular = sy < 1e-6

        if not singular:
            roll  = np.arctan2( R[2, 1],  R[2, 2])
            pitch = np.arctan2(-R[2, 0],  sy)
            yaw   = np.arctan2( R[1, 0],  R[0, 0])
        else:
            # Gimbal lock – yaw is indeterminate.
            roll  = np.arctan2(-R[1, 2],  R[1, 1])
            pitch = np.arctan2(-R[2, 0],  sy)
            yaw   = 0.0

        return (
            float(np.degrees(yaw)),
            float(np.degrees(pitch)),
            float(np.degrees(roll)),
        )
