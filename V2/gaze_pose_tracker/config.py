"""
Global constants and configuration for the gaze / head-pose tracker.
"""
from pathlib import Path
import numpy as np

# ── Paths ─────────────────────────────────────────────────────────────────────
CALIBRATION_FILE = Path("calibration_data.json")

# ── Camera ────────────────────────────────────────────────────────────────────
CAMERA_INDEX  = 0
FRAME_WIDTH   = 1280
FRAME_HEIGHT  = 720
CAMERA_FPS    = 30

# ── Smoothing ─────────────────────────────────────────────────────────────────
# Exponential moving average alpha for the gaze point.
# Lower  →  smoother but more lag (0.05–0.3 is a practical range).
GAZE_SMOOTH_ALPHA = 0.15

# ── Head-pose 3-D face model ──────────────────────────────────────────────────
# Approximate landmark positions (mm) from a generic face model.
# Coordinate system: x right, y down, z away from camera (OpenCV convention).
# Ordered to match POSE_LANDMARK_INDICES below.
MODEL_POINTS_3D = np.array([
    [  0.0,    0.0,    0.0 ],   # Nose tip          – MP landmark 1
    [  0.0,   63.6,  -12.5 ],   # Chin              – MP landmark 152  (y is down, so chin is +y)
    [ 43.3,  -32.7,  -26.0 ],   # R eye outer corner – MP landmark  33
    [-43.3,  -32.7,  -26.0 ],   # L eye outer corner – MP landmark 263
    [ 28.9,   28.9,  -24.1 ],   # R mouth corner     – MP landmark  57
    [-28.9,   28.9,  -24.1 ],   # L mouth corner     – MP landmark 287
], dtype=np.float64)

# MediaPipe Face Mesh landmark indices corresponding to the rows above.
POSE_LANDMARK_INDICES = [1, 152, 33, 263, 57, 287]

# ── Iris / eye landmark indices ───────────────────────────────────────────────
# Iris landmarks require  refine_landmarks=True  in FaceMesh (MediaPipe ≥0.8.3).
# 468 landmarks for the mesh + 10 for irises → indices 468-477.
LEFT_IRIS_CENTER  = 468    # person's left iris  (viewer's right)
RIGHT_IRIS_CENTER = 473    # person's right iris (viewer's left)

LEFT_IRIS_ALL  = [468, 469, 470, 471, 472]
RIGHT_IRIS_ALL = [473, 474, 475, 476, 477]

# Eye corners for normalising iris displacement.
# After horizontal flip (mirror mode) used in the app:
#   person's left eye  →  left side of screen
#   person's right eye →  right side of screen
LEFT_EYE_OUTER  =  33   # temporal corner, person's left
LEFT_EYE_INNER  = 133   # nasal corner,    person's left
RIGHT_EYE_INNER = 362   # nasal corner,    person's right
RIGHT_EYE_OUTER = 263   # temporal corner, person's right

LEFT_EYE_TOP    = 159
LEFT_EYE_BOTTOM = 145
RIGHT_EYE_TOP   = 386
RIGHT_EYE_BOTTOM = 374

# ── Overlay colours (BGR for OpenCV) ─────────────────────────────────────────
COLOR_LANDMARKS   = (0,   200,   0)    # green
COLOR_IRIS        = (0,    80, 255)    # orange-red
COLOR_GAZE_VECTOR = (0,   200, 255)    # yellow
COLOR_POSE_X      = (0,     0, 255)    # red   – X axis
COLOR_POSE_Y      = (0,   255,   0)    # green – Y axis
COLOR_POSE_Z      = (255,   0,   0)    # blue  – Z axis (out of nose)
COLOR_GAZE_POINT  = (255,   0, 255)    # magenta

# ── Calibration ───────────────────────────────────────────────────────────────
# Nine target points expressed as normalised (x, y) in [0, 1] relative to the
# video-frame dimensions.  Order: centre first so the user has an easy start.
CALIBRATION_POINTS_NORM: list[tuple[float, float]] = [
    (0.5, 0.5),    # centre
    (0.1, 0.1),    # top-left
    (0.9, 0.1),    # top-right
    (0.1, 0.9),    # bottom-left
    (0.9, 0.9),    # bottom-right
    (0.1, 0.5),    # mid-left
    (0.9, 0.5),    # mid-right
    (0.5, 0.1),    # top-centre
    (0.5, 0.9),    # bottom-centre
]

CALIBRATION_FRAMES_PER_POINT = 30    # frames collected while user holds gaze
CALIBRATION_COUNTDOWN_SECS   = 2.5  # seconds user has to fixate before collection

# Spoken label for each calibration point (order matches CALIBRATION_POINTS_NORM).
CALIBRATION_POINT_LABELS: list[str] = [
    "center",
    "top left",
    "top right",
    "bottom left",
    "bottom right",
    "left",
    "right",
    "top center",
    "bottom center",
]
