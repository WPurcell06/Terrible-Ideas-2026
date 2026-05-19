"""
VirtualDisplay Dashboard — head-pose / gaze tracker + motor control.

Layout
──────
┌────────────────────────────────────┬─────────────────────────────┐
│                                    │  Status                      │
│        Video feed + overlay        │  Tracking data               │
│                                    │  Overlay toggles             │
│                                    │  Camera controls             │
│                                    │  ─────────────────────────── │
│                                    │  Motor Connection            │
│                                    │  Manual Jog (A/B)            │
│                                    │  4-Corner Calibration        │
│                                    │  Eye → Motor                 │
└────────────────────────────────────┴─────────────────────────────┘

The right-hand panel is wrapped in a QScrollArea so the extra motor
sections don't overflow on smaller screens.
"""
from __future__ import annotations

import cv2
import numpy as np

from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QImage, QPixmap, QFont
from PySide6.QtWidgets import (
    QMainWindow, QWidget, QLabel, QPushButton, QCheckBox, QComboBox,
    QVBoxLayout, QHBoxLayout, QGroupBox, QSizePolicy, QMessageBox,
    QScrollArea,
)

from motor_panel import MotorPanel

from audio import speak
from camera import Camera, list_cameras
from face_tracker import FaceTracker
from head_pose import HeadPoseEstimator
from gaze_estimator import GazeEstimator
from calibration import CalibrationManager, CalibState, build_feature_vector
from config import CALIBRATION_POINT_LABELS
from gaze_filter import OneEuroFilter2D
import overlay as ov


class MainWindow(QMainWindow):

    UPDATE_MS = 33   # ~30 fps

    def __init__(self) -> None:
        super().__init__()
        self.setWindowTitle("VirtualDisplay Dashboard")

        # ── Core objects ──────────────────────────────────────────────────────
        self._camera   = Camera(0)
        self._tracker  = FaceTracker()
        self._pose_est = HeadPoseEstimator()
        self._gaze_est = GazeEstimator()
        self._calib    = CalibrationManager()
        self._gaze_filter = OneEuroFilter2D(min_cutoff=1.0, beta=0.007)
        self._avg_x: float | None = None   # slow moving-average dot
        self._avg_y: float | None = None

        # ── State ─────────────────────────────────────────────────────────────
        self._show_landmarks  = True
        self._show_pose_axes  = True
        self._show_gaze_vec   = True
        self._show_gaze_point = True
        self._camera_running  = False

        # ── UI ────────────────────────────────────────────────────────────────
        self._build_ui()
        self._update_button_states()

        # ── Timer ─────────────────────────────────────────────────────────────
        self._timer = QTimer(self)
        self._timer.setInterval(self.UPDATE_MS)
        self._timer.timeout.connect(self._on_timer)

    # ── UI construction ───────────────────────────────────────────────────────

    def _build_ui(self) -> None:
        central = QWidget()
        self.setCentralWidget(central)
        root = QHBoxLayout(central)
        root.setContentsMargins(6, 6, 6, 6)
        root.setSpacing(8)

        self._video_label = QLabel()
        self._video_label.setMinimumSize(320, 240)
        self._video_label.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._video_label.setSizePolicy(
            QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Expanding
        )
        self._video_label.setStyleSheet(
            "background: #111; border: 1px solid #444; border-radius: 4px;"
        )
        root.addWidget(self._video_label, stretch=3)

        # Wrap the side panel in a QScrollArea so motor sections don't overflow.
        scroll = QScrollArea()
        scroll.setWidgetResizable(True)
        scroll.setFixedWidth(270)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setStyleSheet("QScrollArea { border: none; }")
        scroll.setWidget(self._build_side_panel())
        root.addWidget(scroll, stretch=0)

        self.setMinimumSize(800, 700)
        self.resize(1100, 900)

    def _build_side_panel(self) -> QWidget:
        panel = QWidget()
        layout = QVBoxLayout(panel)
        layout.setSpacing(8)

        # Status
        status_box = QGroupBox("Status")
        sb = QVBoxLayout(status_box)
        self._lbl_status = QLabel("Camera stopped")
        self._lbl_status.setWordWrap(True)
        self._lbl_status.setFont(QFont("monospace", 10))
        sb.addWidget(self._lbl_status)
        layout.addWidget(status_box)

        # Tracking data
        data_box = QGroupBox("Tracking data")
        db = QVBoxLayout(data_box)
        self._lbl_yaw   = self._make_data_label("Yaw",    db)
        self._lbl_pitch = self._make_data_label("Pitch",  db)
        self._lbl_roll  = self._make_data_label("Roll",   db)
        self._lbl_gx    = self._make_data_label("Gaze X", db)
        self._lbl_gy    = self._make_data_label("Gaze Y", db)
        self._lbl_cal   = self._make_data_label("Cal",    db)
        layout.addWidget(data_box)

        # Overlay toggles
        tog_box = QGroupBox("Overlay toggles")
        tb = QVBoxLayout(tog_box)
        self._make_checkbox("Landmarks",      tb, True,  self._on_tog_landmarks)
        self._make_checkbox("Head-pose axes", tb, True,  self._on_tog_pose)
        self._make_checkbox("Gaze vector",    tb, True,  self._on_tog_gaze_vec)
        self._make_checkbox("Gaze point",     tb, True,  self._on_tog_gaze_pt)
        layout.addWidget(tog_box)

        # Controls
        ctrl_box = QGroupBox("Controls")
        cb = QVBoxLayout(ctrl_box)

        self._cam_combo = QComboBox()
        self._cam_combo.setMinimumHeight(28)
        for idx in list_cameras():
            self._cam_combo.addItem(f"Camera {idx}", userData=idx)
        cb.addWidget(self._cam_combo)

        self._btn_camera    = QPushButton("Start Camera")
        self._btn_calib     = QPushButton("Calibrate (9-point)")
        self._btn_reset_cal = QPushButton("Reset Calibration")
        for btn in (self._btn_camera, self._btn_calib, self._btn_reset_cal):
            btn.setMinimumHeight(32)
            cb.addWidget(btn)
        self._btn_camera.clicked.connect(self._on_toggle_camera)
        self._btn_calib.clicked.connect(self._on_calibrate)
        self._btn_reset_cal.clicked.connect(self._on_reset_cal)
        layout.addWidget(ctrl_box)

        # Instructions
        instr_box = QGroupBox("Instructions")
        ib = QVBoxLayout(instr_box)
        instr = QLabel(
            "1. Click <b>Start Camera</b>.\n"
            "2. Sit ~50–70 cm from webcam.\n"
            "3. Click <b>Calibrate</b> and look\n"
            "   at each dot when it appears.\n"
            "4. Hold gaze until the dot fills.\n"
            "5. Repeat for all 9 dots.\n\n"
            "Overlay colours:\n"
            "  <span style='color:#00c800'>Green</span> – landmarks\n"
            "  <span style='color:#00c8ff'>Cyan</span> – gaze vector\n"
            "  <span style='color:#ff00ff'>Magenta</span> – gaze point"
        )
        instr.setWordWrap(True)
        instr.setTextFormat(Qt.TextFormat.RichText)
        instr.setFont(QFont("", 9))
        ib.addWidget(instr)
        layout.addWidget(instr_box)

        # ── Motor panel ───────────────────────────────────────────────────────
        self._motor_panel = MotorPanel()
        self._motor_panel.log_message.connect(self._lbl_status.setText)
        layout.addWidget(self._motor_panel)

        layout.addStretch()
        return panel

    @staticmethod
    def _make_data_label(name: str, layout: QVBoxLayout) -> QLabel:
        row = QWidget()
        rl  = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)
        lbl_name = QLabel(name + ":")
        lbl_name.setFixedWidth(52)
        lbl_name.setFont(QFont("monospace", 9))
        lbl_val = QLabel("—")
        lbl_val.setFont(QFont("monospace", 9))
        rl.addWidget(lbl_name)
        rl.addWidget(lbl_val)
        layout.addWidget(row)
        return lbl_val

    @staticmethod
    def _make_checkbox(text: str, layout: QVBoxLayout, checked: bool, slot) -> QCheckBox:
        chk = QCheckBox(text)
        chk.setChecked(checked)
        chk.checkStateChanged.connect(slot)
        layout.addWidget(chk)
        return chk

    # ── Button handlers ───────────────────────────────────────────────────────

    def _on_toggle_camera(self) -> None:
        if not self._camera_running:
            cam_idx = self._cam_combo.currentData() or 0
            self._camera = Camera(cam_idx)
            try:
                self._camera.start()
                self._camera_running = True
                self._cam_combo.setEnabled(False)
                self._timer.start()
                self._btn_camera.setText("Stop Camera")
                self._lbl_status.setText("Waiting for face…")
            except RuntimeError as exc:
                QMessageBox.critical(self, "Camera Error", str(exc))
        else:
            self._timer.stop()
            self._camera.stop()
            self._camera_running = False
            self._gaze_est.reset()
            self._gaze_filter.reset()
            self._avg_x = self._avg_y = None
            self._cam_combo.setEnabled(True)
            self._btn_camera.setText("Start Camera")
            self._lbl_status.setText("Camera stopped")
            self._video_label.clear()
        self._update_button_states()

    def _on_calibrate(self) -> None:
        if not self._camera_running:
            QMessageBox.information(self, "Calibration", "Start the camera first.")
            return
        if self._calib.is_active():
            return
        self._gaze_est.reset()
        self._calib.start()
        speak("Round 1. Head straight. Look at each dot when it appears.")

    def _on_reset_cal(self) -> None:
        self._calib.reset()
        self._gaze_est.reset()
        self._gaze_filter.reset()
        self._avg_x = self._avg_y = None
        self._lbl_cal.setText("None")
        self._update_button_states()

    def _on_tog_landmarks(self, state) -> None:
        self._show_landmarks = state != Qt.CheckState.Unchecked

    def _on_tog_pose(self, state) -> None:
        self._show_pose_axes = state != Qt.CheckState.Unchecked

    def _on_tog_gaze_vec(self, state) -> None:
        self._show_gaze_vec = state != Qt.CheckState.Unchecked

    def _on_tog_gaze_pt(self, state) -> None:
        self._show_gaze_point = state != Qt.CheckState.Unchecked

    def _update_button_states(self) -> None:
        self._btn_calib.setEnabled(self._camera_running and not self._calib.is_active())
        self._btn_reset_cal.setEnabled(self._calib.is_calibrated())

    # ── Per-frame update ──────────────────────────────────────────────────────

    def _on_timer(self) -> None:
        frame = self._camera.get_frame()

        if self._camera.error:
            self._timer.stop()
            self._camera_running = False
            self._btn_camera.setText("Start Camera")
            self._lbl_status.setText(f"Error: {self._camera.error}")
            self._update_button_states()
            return

        if frame is None:
            return

        frame = cv2.flip(frame, 1)
        h, w  = frame.shape[:2]

        # ── Face & head pose ──────────────────────────────────────────────────
        face = self._tracker.process(frame)
        if face is None:
            self._lbl_status.setText("No face detected")
            self._clear_data_labels()
            ov.draw_status_bar(frame, "No face detected", None, None)
            self._display_frame(frame)
            return

        pose = self._pose_est.estimate(face)

        # ── Gaze — raw angles from ptgaze; calibration applied below ─────────
        gaze = self._gaze_est.estimate(frame, None, w, h)

        # Head angles in radians (for calibration feature vector).
        hy = np.radians(pose.yaw)   if pose is not None else 0.0
        hp = np.radians(pose.pitch) if pose is not None else 0.0

        # ── Apply calibration (12-feature: gaze + head angles) ───────────────
        if gaze is not None and self._calib.is_calibrated():
            feat = build_feature_vector(gaze.gaze_yaw_rad, gaze.gaze_pitch_rad, hy, hp)
            norm = self._calib.weights @ feat              # (2,) normalised [0,1]
            cal_x, cal_y = self._gaze_filter.filter(
                float(np.clip(norm[0], 0.0, 1.0)) * w,
                float(np.clip(norm[1], 0.0, 1.0)) * h,
            )
            gaze.gaze_x_px     = cal_x
            gaze.gaze_y_px     = cal_y
            gaze.is_calibrated = True

        # ── Forward gaze to motor panel ───────────────────────────────────────
        if gaze is not None:
            self._motor_panel.on_gaze(
                gaze.gaze_x_px / max(w, 1),
                gaze.gaze_y_px / max(h, 1),
                gaze.is_calibrated,
            )

        # ── Calibration tick ──────────────────────────────────────────────────
        if self._calib.is_active():
            prev_state = self._calib.state
            prev_pt    = self._calib.point_index
            if gaze is not None:
                self._calib.process_frame(gaze.gaze_yaw_rad, gaze.gaze_pitch_rad, hy, hp)

            # Audio cues on state/point transitions.
            cur_state = self._calib.state
            cur_pt    = self._calib.point_index
            if prev_state != CalibState.ROUND_INTRO and cur_state == CalibState.ROUND_INTRO:
                speak(f"Round {self._calib.round_index + 1}. {self._calib.round_instruction}")
            elif prev_state != CalibState.COUNTDOWN and cur_state == CalibState.COUNTDOWN:
                label = CALIBRATION_POINT_LABELS[cur_pt] if cur_pt < len(CALIBRATION_POINT_LABELS) else str(cur_pt + 1)
                speak(label)
            elif cur_state == CalibState.DONE and prev_state != CalibState.DONE:
                speak("Calibration complete")

            status_txt = self._calib.status_text()
            self._update_button_states()
        else:
            cal_tag = " [CAL]" if (gaze and gaze.is_calibrated) else ""
            status_txt = ("Tracking" if gaze is not None else "No gaze") + cal_tag

        self._lbl_status.setText(status_txt)

        # ── Overlay ───────────────────────────────────────────────────────────
        if self._show_landmarks:
            ov.draw_landmarks(frame, face)
            ov.draw_iris(frame, face)

        if self._show_pose_axes and pose is not None:
            ov.draw_head_pose_axes(frame, pose)

        if gaze is not None:
            # Moving-average dot — ~7-frame window at 30 fps, filters brief glances.
            alpha = 0.15
            if self._avg_x is None:
                self._avg_x, self._avg_y = gaze.gaze_x_px, gaze.gaze_y_px
            else:
                self._avg_x += alpha * (gaze.gaze_x_px - self._avg_x)
                self._avg_y += alpha * (gaze.gaze_y_px - self._avg_y)

            if self._show_gaze_vec:
                ov.draw_gaze_vector(frame, face, gaze)
            if self._show_gaze_point:
                ov.draw_smoothed_gaze_point(frame, self._avg_x, self._avg_y)
                ov.draw_gaze_point(frame, gaze)

        if self._calib.is_active():
            ov.draw_calibration_overlay(frame, self._calib)

        ov.draw_status_bar(frame, status_txt, pose, gaze)

        # ── Side-panel data ───────────────────────────────────────────────────
        if pose is not None:
            self._lbl_yaw.setText(f"{pose.yaw:+.1f}°")
            self._lbl_pitch.setText(f"{pose.pitch:+.1f}°")
            self._lbl_roll.setText(f"{pose.roll:+.1f}°")
        if gaze is not None:
            self._lbl_gx.setText(f"{gaze.gaze_x_px:.0f}")
            self._lbl_gy.setText(f"{gaze.gaze_y_px:.0f}")
            self._lbl_cal.setText("Yes ✓" if gaze.is_calibrated else "No")
        else:
            self._lbl_gx.setText("—")
            self._lbl_gy.setText("—")

        self._display_frame(frame)

    # ── Helpers ───────────────────────────────────────────────────────────────

    def _display_frame(self, frame: np.ndarray) -> None:
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        h, w, ch = rgb.shape
        img = QImage(rgb.data, w, h, ch * w, QImage.Format.Format_RGB888)
        pix = QPixmap.fromImage(img)
        pix = pix.scaled(
            self._video_label.size(),
            Qt.AspectRatioMode.KeepAspectRatio,
            Qt.TransformationMode.SmoothTransformation,
        )
        self._video_label.setPixmap(pix)

    def _clear_data_labels(self) -> None:
        for lbl in (self._lbl_yaw, self._lbl_pitch, self._lbl_roll,
                    self._lbl_gx, self._lbl_gy, self._lbl_cal):
            lbl.setText("—")

    def closeEvent(self, event) -> None:
        self._timer.stop()
        if self._camera_running:
            self._camera.stop()
        self._tracker.close()
        # Disconnect motor controller cleanly
        try:
            self._motor_panel._client.disconnect()
        except Exception:
            pass
        event.accept()
