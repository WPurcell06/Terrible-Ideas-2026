# Head Pose & Gaze Tracker

A real-time desktop prototype that detects head pose and estimates gaze direction
from a standard webcam, with a live GUI overlay.

---

## Requirements

| Dependency | Version |
|---|---|
| Python | 3.9 – 3.12 (3.13 not yet supported by MediaPipe) |
| opencv-python | ≥ 4.8 |
| mediapipe | ≥ 0.10 |
| numpy | ≥ 1.24 |
| PyQt6 | ≥ 6.5 |

---

## Installation

```bash
# 1. Clone / download the project
cd gaze_pose_tracker

# 2. Create and activate a virtual environment
python3 -m venv .venv
source .venv/bin/activate          # macOS / Linux
# .venv\Scripts\activate           # Windows

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Running

```bash
python main.py
```

On **macOS** you may need to grant camera access to the Terminal (or your IDE)
in **System Settings → Privacy & Security → Camera**.

---

## How to calibrate

1. Click **Start Camera**.  Ensure your face is detected ("Tracking" shown).
2. Sit ~50–70 cm from the webcam, roughly centred.
3. Click **Calibrate**.
4. Nine target dots will appear one at a time.  For each dot:
   - Look directly at the dot.
   - A yellow countdown circle shrinks around it.
   - When it turns green and fills with an arc, hold still while it collects frames.
   - When it disappears, move your gaze to the next dot.
5. After all nine points, the model is fitted automatically and saved to
   `calibration_data.json`.  It will reload next time you start the app.
6. To redo calibration, click **Reset Calibration** then **Calibrate** again.

---

## Overlay guide

| Element | Colour | Meaning |
|---|---|---|
| Face mesh | Green | Facial landmark contours |
| Iris rings | Orange-red | Detected iris centres |
| Head-pose axes | Red / Green / Blue | X / Y / Z axes from nose tip |
| Gaze vector | Yellow arrow | Arrow from eye mid-point toward gaze target |
| Gaze point | Magenta crosshair | Projected point on the video frame |
| Bottom HUD | Grey | Live yaw / pitch / roll / gaze coords |

**Head-pose axes (origin = nose tip):**
- **Red (X)** — head's right direction
- **Green (Y)** — head's downward direction  
- **Blue (Z)** — out of the nose toward the camera (forward)

---

## Project structure

```
gaze_pose_tracker/
├── main.py           Entry point
├── app.py            PyQt6 main window, timer loop
├── camera.py         Background webcam capture thread
├── face_tracker.py   MediaPipe Face Mesh wrapper → FaceData
├── head_pose.py      solvePnP head-pose estimator → PoseData
├── gaze_estimator.py Iris-based gaze estimator with EMA smoothing
├── calibration.py    Nine-point calibration state machine + linear model
├── overlay.py        OpenCV drawing helpers
├── config.py         Constants, colours, landmark indices
└── requirements.txt
```

---

## Improving accuracy

1. **Better camera position** — mount the webcam at or slightly above eye level,
   centred in front of your face.
2. **Lighting** — diffuse, even lighting avoids glare on the iris.
3. **More calibration points** — change `CALIBRATION_POINTS_NORM` in `config.py`
   to add more.
4. **Polynomial features** — replace the linear model in `calibration.py` with
   `sklearn.preprocessing.PolynomialFeatures` (degree 2) for better non-linear mapping.
5. **Per-eye model** — fit separate models for left and right eye.
6. **Dedicated hardware** — for research-grade accuracy, use a dedicated IR
   eye-tracker (Tobii, EyeLink, Pupil Labs).

---

## Troubleshooting

| Problem | Fix |
|---|---|
| `Cannot open camera index 0` | Check that no other app is using the camera.  Try changing `CAMERA_INDEX` in `config.py`. |
| `ModuleNotFoundError: mediapipe` | Ensure you activated the virtual environment and ran `pip install -r requirements.txt`. |
| MediaPipe crashes on macOS Sonoma | Use Python 3.11 via `pyenv` or `conda` and `mediapipe==0.10.9`. |
| Very jittery gaze point | Decrease `GAZE_SMOOTH_ALPHA` in `config.py` (e.g. to `0.05`). |
| Black window / no video | Grant camera permission to the Terminal in System Settings. |
| PyQt6 not found on Apple Silicon | `pip install PyQt6` from a native arm64 Python.  Avoid Rosetta. |

---

## Known limitations

- Gaze accuracy is approximate (±5–15 % of frame width is typical).
- Accuracy degrades significantly with glasses, heavy eye make-up, or strong
  side-lighting.
- The 3-D face model is generic — individual face shapes cause systematic offset.
- Not suitable for clinical, research-grade, or safety-critical eye-tracking
  without dedicated hardware.
- Iris detection may fail if the iris is partially occluded (extreme gaze angles,
  drooping eyelids).
