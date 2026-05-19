"""
Wall geometry configuration and geometric gaze projection.

The wall is modelled as a flat plane perpendicular to the camera's Z axis at
distance `distance_m`.  The camera sits at the origin.  Gaze angles (yaw, pitch)
from ptgaze (radians) project onto the wall via simple tangent geometry:

    x_wall = tan(gaze_yaw)   * distance_m  - camera_offset_x_m
    y_wall = tan(gaze_pitch) * distance_m  - camera_offset_y_m

x_wall is positive to the right, y_wall positive downward (matching the
gaze estimator's sign convention after the mirror flip applied in app.py).

The result is normalised by the physical wall dimensions and scaled to a
virtual pixel grid (default 1920 × 1080) so the output is a familiar
pixel coordinate regardless of physical wall size.

Calibration corrects any residual systematic errors (camera not centred,
sign flips, lens distortion, etc.).
"""
from __future__ import annotations

import json
import math
import pathlib
from dataclasses import asdict, dataclass, field

WALL_CONFIG_FILE = pathlib.Path.home() / ".gaze_tracker" / "wall_config.json"


@dataclass
class WallConfig:
    distance_m: float = 2.0        # camera → wall distance (metres)
    width_m: float    = 2.0        # physical wall width  (metres)
    height_m: float   = 1.5        # physical wall height (metres)
    pixel_width: int  = 1920       # virtual wall resolution – x
    pixel_height: int = 1080       # virtual wall resolution – y
    camera_offset_x_m: float = 0.0  # camera x-offset from wall centre (+ = right)
    camera_offset_y_m: float = 0.0  # camera y-offset from wall centre (+ = down)

    def project(
        self, gaze_yaw_rad: float, gaze_pitch_rad: float
    ) -> tuple[float, float]:
        """
        Geometric tangent projection of gaze angles onto the wall plane.

        Returns (wall_x_px, wall_y_px) in virtual wall pixels.
        Values outside [0, wall_pixel_*] mean the gaze is off the wall edge.
        """
        x_m = math.tan(gaze_yaw_rad)   * self.distance_m - self.camera_offset_x_m
        y_m = math.tan(gaze_pitch_rad) * self.distance_m - self.camera_offset_y_m
        x_norm = x_m / self.width_m  + 0.5
        y_norm = y_m / self.height_m + 0.5
        return x_norm * self.pixel_width, y_norm * self.pixel_height

    # ── Persistence ────────────────────────────────────────────────────────────

    def save(self) -> None:
        WALL_CONFIG_FILE.parent.mkdir(parents=True, exist_ok=True)
        WALL_CONFIG_FILE.write_text(json.dumps(asdict(self), indent=2))

    @classmethod
    def load(cls) -> WallConfig:
        if not WALL_CONFIG_FILE.exists():
            return cls()
        try:
            data = json.loads(WALL_CONFIG_FILE.read_text())
            # Tolerate unknown keys from future versions.
            known = {f for f in cls.__dataclass_fields__}
            return cls(**{k: v for k, v in data.items() if k in known})
        except Exception:
            return cls()
