"""
motor_panel.py — PySide6 widget for 1D horizontal motor control.

Layout
──────
┌─ Motor Connection ──────────────────────────────────┐
│  [/dev/tty.usbserial-10 ▼]  [↺]   [Connect]         │
│  Speed: ─────●──── 30 stp/s                         │
│  Accel: ─────●──── 50 stp/s²                        │
├─ Manual Jog ────────────────────────────────────────┤
│  Step: ──●── 10 steps                               │
│  [◀ Left]          [Right ▶]   (differential)       │
│  Fine: [A−][A+]  [B−][B+]     (individual)         │
│  [■ STOP]  [⌖ ZERO HERE]                            │
│  Position: 0 steps from centre                      │
├─ Range Calibration ─────────────────────────────────┤
│  Step 1/3: Move to CENTRE → Record to ZERO          │
│  [▶ Start]  [● Record]                              │
│  Max right: +800 steps   Max left: -800 steps       │
├─ Eye → Motor ───────────────────────────────────────┤
│  [☐] Enable eye tracking → motors                   │
│  Deadband: ──●── 10%   (gaze zone with no movement) │
│  Sensitivity: ──●── 100%                            │
│  Gaze: 0.50  Target: 0 steps                        │
├─ Serial Monitor ────────────────────────────────────┤
│  [scrolling TX/RX log]                              │
│  [command input]  [Send]  [Clear]                   │
└─────────────────────────────────────────────────────┘
"""
from __future__ import annotations

import json
from enum import Enum, auto
from pathlib import Path
from typing import Optional

from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtGui import QFont
from PySide6.QtWidgets import (
    QWidget, QLabel, QPushButton, QSlider, QComboBox,
    QVBoxLayout, QHBoxLayout, QGroupBox, QCheckBox,
    QSizePolicy, QPlainTextEdit, QLineEdit, QMessageBox,
    QApplication,
)

from serial_client import SerialClient, list_serial_ports
from motor_bridge import MotorBridge  # noqa: F401

CALIB_FILE = Path(__file__).parent / "motor_calibration.json"


class _CalibState(Enum):
    IDLE       = auto()
    STEP_CTR   = auto()   # move to centre → ZERO
    STEP_RIGHT = auto()   # move to max right → Record
    STEP_LEFT  = auto()   # move to max left  → Record
    DONE       = auto()


_CALIB_ORDER = [_CalibState.STEP_CTR, _CalibState.STEP_RIGHT, _CalibState.STEP_LEFT]

_CALIB_INSTRUCTIONS = {
    _CalibState.STEP_CTR: (
        "Step 1/3 — Move gondola to CENTRE\n"
        "Use ◀/▶ jog, then click ● Record\n"
        "to zero the step counters here."
    ),
    _CalibState.STEP_RIGHT: (
        "Step 2/3 — Move gondola to MAX RIGHT\n"
        "This sets the rightmost travel limit.\n"
        "Click ● Record when at limit."
    ),
    _CalibState.STEP_LEFT: (
        "Step 3/3 — Move gondola to MAX LEFT\n"
        "This sets the leftmost travel limit.\n"
        "Click ● Record when at limit."
    ),
    _CalibState.DONE: "Calibration complete ✓",
    _CalibState.IDLE: "Click ▶ Start to begin.",
}


class MotorPanel(QWidget):
    """
    Self-contained PySide6 panel for 1D horizontal motor control,
    range calibration, and eye-tracking → motor.
    """

    log_message   = Signal(str)      # status messages → app status label
    _serial_traffic = Signal(str, str)  # (direction, text) — thread-safe bridge

    def __init__(self, parent: Optional[QWidget] = None) -> None:
        super().__init__(parent)

        self._client = SerialClient()
        self._bridge = MotorBridge(self._client)

        self._calib_state = _CalibState.IDLE
        self._calib_right: Optional[int] = None   # recorded right limit (steps)
        self._calib_left:  Optional[int] = None   # recorded left  limit (steps)

        self._build_ui()
        self._set_motor_controls_enabled(False)
        self._refresh_ports()

        # Wire serial traffic callback (emits signal so Qt marshals to main thread)
        self._serial_traffic.connect(self._append_monitor)
        self._client.on_traffic = lambda d, t: self._serial_traffic.emit(d, t)

        # 50 ms: update position label + push predicted pos to viewer.swift
        self._pos_timer = QTimer(self)
        self._pos_timer.setInterval(50)
        self._pos_timer.timeout.connect(self._on_tick)

        # 350 ms: send next 500-step chunk toward goal
        self._step_timer = QTimer(self)
        self._step_timer.setInterval(350)
        self._step_timer.timeout.connect(self._on_step_tick)

    # ══════════════════════════════════════════════════════════════════════════
    # UI construction
    # ══════════════════════════════════════════════════════════════════════════

    def _build_ui(self) -> None:
        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(6)
        root.addWidget(self._build_connection_group())
        root.addWidget(self._build_jog_group())
        root.addWidget(self._build_calibration_group())
        root.addWidget(self._build_eye_motor_group())
        root.addWidget(self._build_serial_monitor_group())
        root.addStretch()

    # ── Connection ────────────────────────────────────────────────────────────

    def _build_connection_group(self) -> QGroupBox:
        box = QGroupBox("Motor Connection")
        lay = QVBoxLayout(box)
        lay.setSpacing(4)

        port_row = QHBoxLayout()
        self._port_combo = QComboBox()
        self._port_combo.setEditable(True)
        self._port_combo.setSizePolicy(QSizePolicy.Policy.Expanding, QSizePolicy.Policy.Fixed)
        self._btn_refresh_ports = QPushButton("↺")
        self._btn_refresh_ports.setFixedWidth(26)
        self._btn_refresh_ports.setToolTip("Refresh port list")
        self._btn_refresh_ports.clicked.connect(self._refresh_ports)
        port_row.addWidget(self._port_combo)
        port_row.addWidget(self._btn_refresh_ports)
        lay.addLayout(port_row)

        self._btn_connect = QPushButton("Connect")
        self._btn_connect.setMinimumHeight(30)
        self._btn_connect.clicked.connect(self._on_connect_toggle)
        lay.addWidget(self._btn_connect)

        self._lbl_conn = QLabel("Disconnected")
        self._lbl_conn.setFont(QFont("monospace", 9))
        self._lbl_conn.setStyleSheet("color: #888;")
        lay.addWidget(self._lbl_conn)

        lay.addWidget(self._slider_row("Speed", 10, 20000, 20000, " stp/s",
                                       "_sld_speed", "_lbl_speed", self._on_speed_changed))
        lay.addWidget(self._slider_row("Accel", 10, 10000, 10000, " stp/s²",
                                       "_sld_accel", "_lbl_accel", self._on_accel_changed))
        lay.addWidget(self._slider_row("Chunk", 100, 5000, 500, " steps",
                                       "_sld_chunk", "_lbl_chunk", self._on_chunk_changed))
        return box

    # ── Manual jog ────────────────────────────────────────────────────────────

    def _build_jog_group(self) -> QGroupBox:
        box = QGroupBox("Manual Jog")
        lay = QVBoxLayout(box)
        lay.setSpacing(4)

        lay.addWidget(self._slider_row("Step", 1, 500, 10, " steps",
                                       "_sld_step", "_lbl_step", lambda v: None))

        # Differential Left / Right
        diff_row = QHBoxLayout()
        self._btn_left  = QPushButton("◀ Left")
        self._btn_right = QPushButton("Right ▶")
        for btn in (self._btn_left, self._btn_right):
            btn.setMinimumHeight(32)
        self._btn_left.clicked.connect(lambda: self._jog(-self._step_size()))
        self._btn_right.clicked.connect(lambda: self._jog( self._step_size()))
        diff_row.addWidget(self._btn_left)
        diff_row.addWidget(self._btn_right)
        lay.addLayout(diff_row)

        # Fine individual motor jog (for tension adjustment)
        fine_lbl = QLabel("Fine (individual):")
        fine_lbl.setFont(QFont("monospace", 8))
        fine_lbl.setStyleSheet("color: #888;")
        lay.addWidget(fine_lbl)

        fine_row = QHBoxLayout()
        self._btn_a_minus = QPushButton("A −")
        self._btn_a_plus  = QPushButton("A +")
        self._btn_b_minus = QPushButton("B −")
        self._btn_b_plus  = QPushButton("B +")
        for btn in (self._btn_a_minus, self._btn_a_plus,
                    self._btn_b_minus, self._btn_b_plus):
            btn.setMinimumHeight(26)
            fine_row.addWidget(btn)
        self._btn_a_minus.clicked.connect(lambda: self._jog_a(-self._step_size()))
        self._btn_a_plus.clicked.connect(lambda:  self._jog_a( self._step_size()))
        self._btn_b_minus.clicked.connect(lambda: self._jog_b(-self._step_size()))
        self._btn_b_plus.clicked.connect(lambda:  self._jog_b( self._step_size()))
        lay.addLayout(fine_row)

        # STOP / ZERO
        ctrl_row = QHBoxLayout()
        self._btn_stop = QPushButton("■ STOP")
        self._btn_stop.setMinimumHeight(30)
        self._btn_stop.setStyleSheet(
            "background-color: #8B0000; color: white; font-weight: bold;")
        self._btn_stop.clicked.connect(self._on_stop)

        self._btn_zero = QPushButton("⌖ ZERO HERE")
        self._btn_zero.setMinimumHeight(30)
        self._btn_zero.setToolTip("Mark current gondola position as the centre (step 0).")
        self._btn_zero.clicked.connect(self._on_zero)
        ctrl_row.addWidget(self._btn_stop)
        ctrl_row.addWidget(self._btn_zero)
        lay.addLayout(ctrl_row)

        self._lbl_position = QLabel("Position: 0 steps from centre")
        self._lbl_position.setFont(QFont("monospace", 9))
        lay.addWidget(self._lbl_position)

        return box

    # ── Range calibration ─────────────────────────────────────────────────────

    def _build_calibration_group(self) -> QGroupBox:
        box = QGroupBox("Range Calibration")
        lay = QVBoxLayout(box)
        lay.setSpacing(4)

        self._lbl_calib_instr = QLabel("Click ▶ Start to begin.")
        self._lbl_calib_instr.setWordWrap(True)
        self._lbl_calib_instr.setFont(QFont("monospace", 9))
        lay.addWidget(self._lbl_calib_instr)

        btn_row = QHBoxLayout()
        self._btn_calib_start  = QPushButton("▶ Start")
        self._btn_calib_record = QPushButton("● Record")
        self._btn_calib_record.setEnabled(False)
        for btn in (self._btn_calib_start, self._btn_calib_record):
            btn.setMinimumHeight(28)
        self._btn_calib_start.clicked.connect(self._on_calib_start)
        self._btn_calib_record.clicked.connect(self._on_calib_record)
        btn_row.addWidget(self._btn_calib_start)
        btn_row.addWidget(self._btn_calib_record)
        lay.addLayout(btn_row)

        self._lbl_calib_limits = QLabel("Limits: not set")
        self._lbl_calib_limits.setFont(QFont("monospace", 9))
        self._lbl_calib_limits.setStyleSheet("color: #888;")
        lay.addWidget(self._lbl_calib_limits)

        return box

    # ── Eye → Motor ───────────────────────────────────────────────────────────

    def _build_eye_motor_group(self) -> QGroupBox:
        box = QGroupBox("Eye → Motor")
        lay = QVBoxLayout(box)
        lay.setSpacing(4)

        self._chk_eye_motor = QCheckBox("Enable eye tracking → motors")
        self._chk_eye_motor.setFont(QFont("", 9))
        self._chk_eye_motor.checkStateChanged.connect(self._on_eye_motor_toggled)
        lay.addWidget(self._chk_eye_motor)

        lay.addWidget(self._slider_row("Deadband", 0, 40, 10, "%",
                                       "_sld_deadband", "_lbl_deadband",
                                       self._on_deadband_changed))

        lay.addWidget(self._slider_row("Sensitivity", 1, 200, 100, "%",
                                       "_sld_sensitivity", "_lbl_sensitivity",
                                       self._on_sensitivity_changed))

        self._lbl_gaze_info = QLabel("Gaze: —   Target: — steps")
        self._lbl_gaze_info.setFont(QFont("monospace", 9))
        lay.addWidget(self._lbl_gaze_info)

        return box

    # ── Serial monitor ────────────────────────────────────────────────────────

    def _build_serial_monitor_group(self) -> QGroupBox:
        box = QGroupBox("Serial Monitor")
        lay = QVBoxLayout(box)
        lay.setSpacing(4)

        self._monitor_log = QPlainTextEdit()
        self._monitor_log.setReadOnly(True)
        self._monitor_log.setMaximumBlockCount(500)
        self._monitor_log.setFont(QFont("monospace", 9))
        self._monitor_log.setMinimumHeight(120)
        self._monitor_log.setStyleSheet(
            "background: #0d0d0d; color: #e0e0e0; border: 1px solid #444;")
        lay.addWidget(self._monitor_log)

        input_row = QHBoxLayout()
        self._monitor_input = QLineEdit()
        self._monitor_input.setFont(QFont("monospace", 9))
        self._monitor_input.setPlaceholderText("Type command, press Enter…")
        self._monitor_input.returnPressed.connect(self._on_monitor_send)
        btn_send  = QPushButton("Send")
        btn_send.setFixedWidth(44)
        btn_send.clicked.connect(self._on_monitor_send)
        btn_clear = QPushButton("Clear")
        btn_clear.setFixedWidth(44)
        btn_clear.clicked.connect(self._monitor_log.clear)
        input_row.addWidget(self._monitor_input)
        input_row.addWidget(btn_send)
        input_row.addWidget(btn_clear)
        lay.addLayout(input_row)

        return box

    # ── Slider factory ────────────────────────────────────────────────────────

    def _slider_row(self, label: str, lo: int, hi: int, init: int,
                    unit: str, sld_attr: str, lbl_attr: str,
                    changed_slot) -> QWidget:
        row = QWidget()
        rl  = QHBoxLayout(row)
        rl.setContentsMargins(0, 0, 0, 0)

        name_lbl = QLabel(label + ":")
        name_lbl.setFixedWidth(72)
        name_lbl.setFont(QFont("monospace", 9))

        sld = QSlider(Qt.Orientation.Horizontal)
        sld.setRange(lo, hi)
        sld.setValue(init)

        val_lbl = QLabel(f"{init}{unit}")
        val_lbl.setFixedWidth(62)
        val_lbl.setAlignment(Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter)
        val_lbl.setFont(QFont("monospace", 9))

        sld.valueChanged.connect(lambda v, lv=val_lbl, u=unit: lv.setText(f"{v}{u}"))
        sld.valueChanged.connect(changed_slot)

        setattr(self, sld_attr, sld)
        setattr(self, lbl_attr, val_lbl)

        rl.addWidget(name_lbl)
        rl.addWidget(sld)
        rl.addWidget(val_lbl)
        return row

    # ══════════════════════════════════════════════════════════════════════════
    # Slot handlers — connection
    # ══════════════════════════════════════════════════════════════════════════

    def _refresh_ports(self) -> None:
        current = self._port_combo.currentText()
        self._port_combo.blockSignals(True)
        self._port_combo.clear()
        for p in list_serial_ports():
            self._port_combo.addItem(p)
        idx = self._port_combo.findText(current)
        if idx >= 0:
            self._port_combo.setCurrentIndex(idx)
        self._port_combo.blockSignals(False)

    def _on_connect_toggle(self) -> None:
        if self._client.connected:
            self._client.disconnect()
            self._pos_timer.stop()
            self._step_timer.stop()
            self._btn_connect.setText("Connect")
            self._lbl_conn.setText("Disconnected")
            self._lbl_conn.setStyleSheet("color: #888;")
            self._set_motor_controls_enabled(False)
            self._btn_calib_record.setEnabled(False)
            self._log("Disconnected.")
            return

        port = self._port_combo.currentText().strip()
        if not port:
            QMessageBox.warning(self, "No Port", "Select a serial port first.")
            return

        self._btn_connect.setText("Connecting…")
        self._btn_connect.setEnabled(False)
        self._lbl_conn.setText(f"Opening {port}…")
        self._lbl_conn.setStyleSheet("color: #aaa;")
        QApplication.processEvents()

        try:
            banner = self._client.connect(port, timeout=3.0)
            self._btn_connect.setText("Disconnect")
            self._btn_connect.setEnabled(True)
            self._lbl_conn.setText(f"● {port}")
            self._lbl_conn.setStyleSheet("color: #4caf50;")
            msg = banner or "(no banner — port open)"
            self._log(f"Connected to {port}: {msg}")
            self._append_monitor("RX", msg)
            self._client.set_speed(float(self._sld_speed.value()))
            self._client.set_accel(float(self._sld_accel.value()))
            self._set_motor_controls_enabled(True)
            self._pos_timer.start()
            self._step_timer.start()
        except Exception as exc:
            self._btn_connect.setText("Connect")
            self._btn_connect.setEnabled(True)
            self._lbl_conn.setText("Connection failed")
            self._lbl_conn.setStyleSheet("color: #e05050;")
            self._log(f"Connection failed: {exc}")
            QMessageBox.critical(self, "Connection Error",
                                 f"Could not open {port}:\n\n{exc}")

    def _on_speed_changed(self, value: int) -> None:
        self._bridge.v_max = float(value)
        if self._client.connected:
            self._client.set_speed(float(value))

    def _on_accel_changed(self, value: int) -> None:
        self._bridge.accel = float(value)
        if self._client.connected:
            self._client.set_accel(float(value))

    # ══════════════════════════════════════════════════════════════════════════
    # Slot handlers — jog
    # ══════════════════════════════════════════════════════════════════════════

    def _step_size(self) -> int:
        return self._sld_step.value()

    def _jog(self, steps: int) -> None:
        """Differential jog: positive = right, negative = left."""
        if not self._client.connected:
            return
        resp = self._bridge.jog(steps)
        self._update_position_label()
        direction = "Right" if steps > 0 else "Left"
        self._log(f"Jog {direction} {abs(steps)} steps → {resp}")

    def _jog_a(self, steps: int) -> None:
        resp = self._bridge.jog_a_only(steps)
        self._log(f"Fine A {steps:+d} → {resp}")

    def _jog_b(self, steps: int) -> None:
        resp = self._bridge.jog_b_only(steps)
        self._log(f"Fine B {steps:+d} → {resp}")

    def _on_stop(self) -> None:
        resp = self._bridge.stop()
        self._log(f"STOP → {resp}")

    def _on_zero(self) -> None:
        self._bridge.zero()
        self._update_position_label()
        self._log("Zeroed — this position is now the centre (step 0).")

    def _update_position_label(self) -> None:
        pos = self._bridge.current_pos
        lo, hi = self._bridge.range_steps
        pct = ""
        span = hi - lo
        if span > 0:
            pct = f"  ({int((pos - lo) / span * 100)}%)"
        self._lbl_position.setText(f"Position: {pos:+d} steps{pct}")

    def _on_tick(self) -> None:
        """50 ms — update label + push predicted position to viewer.swift."""
        self._update_position_label()
        self._bridge.tick()

    def _on_step_tick(self) -> None:
        """1 s — send next 500-step chunk toward goal if not there yet."""
        self._bridge.step_towards_goal()

    # ══════════════════════════════════════════════════════════════════════════
    # Slot handlers — calibration
    # ══════════════════════════════════════════════════════════════════════════

    def _on_calib_start(self) -> None:
        if not self._client.connected:
            self._log("Connect to motors before calibrating.")
            return
        self._calib_state  = _CalibState.STEP_CTR
        self._calib_right  = None
        self._calib_left   = None
        self._btn_calib_start.setText("↺ Restart")
        self._btn_calib_record.setEnabled(True)
        self._update_calib_ui()

    def _on_calib_record(self) -> None:
        if self._calib_state == _CalibState.IDLE:
            return

        if self._calib_state == _CalibState.STEP_CTR:
            # Zero here — this is the centre
            self._bridge.zero()
            self._update_position_label()
            self._log("Centre recorded — step counters zeroed.")
            self._calib_state = _CalibState.STEP_RIGHT

        elif self._calib_state == _CalibState.STEP_RIGHT:
            self._calib_right = self._bridge.current_pos
            self._bridge.max_right = max(1, self._calib_right)
            self._log(f"Max RIGHT recorded: +{self._calib_right} steps.")
            self._calib_state = _CalibState.STEP_LEFT

        elif self._calib_state == _CalibState.STEP_LEFT:
            self._calib_left = self._bridge.current_pos
            self._bridge.max_left = min(-1, self._calib_left)
            self._log(f"Max LEFT recorded: {self._calib_left} steps.")
            self._calib_state = _CalibState.DONE
            self._finish_calibration()

        self._update_calib_ui()

    def _update_calib_ui(self) -> None:
        self._lbl_calib_instr.setText(
            _CALIB_INSTRUCTIONS.get(self._calib_state, "")
        )
        if self._calib_state == _CalibState.DONE:
            self._btn_calib_record.setEnabled(False)
            lo, hi = self._bridge.range_steps
            self._lbl_calib_limits.setText(
                f"Right: +{hi} steps   Left: {lo} steps"
            )
            self._lbl_calib_limits.setStyleSheet("color: #4caf50;")
        elif self._calib_state == _CalibState.IDLE:
            self._btn_calib_record.setEnabled(False)
            self._lbl_calib_limits.setStyleSheet("color: #888;")
        else:
            lo, hi = self._bridge.range_steps
            self._lbl_calib_limits.setText(
                f"Right: +{hi} steps   Left: {lo} steps"
            )
            self._lbl_calib_limits.setStyleSheet("color: #888;")

    def _finish_calibration(self) -> None:
        payload = {
            "max_right_steps": self._bridge.max_right,
            "max_left_steps":  self._bridge.max_left,
            "movement": "differential_horizontal",
            "note": "Right = +BREL/-AREL, Left = +AREL/-BREL",
        }
        try:
            CALIB_FILE.write_text(json.dumps(payload, indent=2))
            self._log(f"Calibration saved → {CALIB_FILE.name}")
        except OSError as exc:
            self._log(f"Could not save calibration: {exc}")

    # ══════════════════════════════════════════════════════════════════════════
    # Slot handlers — eye → motor
    # ══════════════════════════════════════════════════════════════════════════

    def _on_eye_motor_toggled(self, state) -> None:
        enabled = state != Qt.CheckState.Unchecked
        self._bridge.eye_enabled = enabled
        self._log(f"Eye → Motor: {'ON' if enabled else 'OFF'}")

    def _on_deadband_changed(self, value: int) -> None:
        self._bridge.deadband_norm = value / 100.0

    def _on_sensitivity_changed(self, value: int) -> None:
        self._bridge.sensitivity = value / 100.0

    def _on_chunk_changed(self, value: int) -> None:
        self._bridge.chunk_steps = value

    def on_gaze(self, x_norm: float, y_norm: float, is_calibrated: bool) -> None:
        """
        Called from MainWindow._on_timer() at ~30 fps.
        x_norm in [0, 1]: 0 = far left, 0.5 = centre, 1 = far right.
        Only acts when eye tracking is enabled and gaze is calibrated.
        """
        if not (self._bridge.eye_enabled and is_calibrated and self._client.connected):
            return

        self._bridge.on_gaze(x_norm)   # updates _goal_pos; step_timer sends chunks
        self._lbl_gaze_info.setText(
            f"Gaze: {x_norm:.2f}   Goal: {self._bridge._goal_pos:+d} steps"
        )

    # ══════════════════════════════════════════════════════════════════════════
    # Serial monitor
    # ══════════════════════════════════════════════════════════════════════════

    def _on_monitor_send(self) -> None:
        cmd = self._monitor_input.text().strip()
        if not cmd or not self._client.connected:
            return
        self._client.send(cmd)
        self._monitor_input.clear()

    def _append_monitor(self, direction: str, text: str) -> None:
        import datetime
        ts = datetime.datetime.now().strftime("%H:%M:%S")
        if direction == "TX":
            line = f'<span style="color:#5b9bd5;">[{ts}] TX › {text}</span>'
        else:
            line = f'<span style="color:#7ec98a;">[{ts}] RX ‹ {text}</span>'
        self._monitor_log.appendHtml(line)
        sb = self._monitor_log.verticalScrollBar()
        sb.setValue(sb.maximum())

    # ══════════════════════════════════════════════════════════════════════════
    # Helpers
    # ══════════════════════════════════════════════════════════════════════════

    def _log(self, msg: str) -> None:
        self.log_message.emit(msg)

    def _set_motor_controls_enabled(self, enabled: bool) -> None:
        for w in (self._btn_left, self._btn_right,
                  self._btn_a_minus, self._btn_a_plus,
                  self._btn_b_minus, self._btn_b_plus,
                  self._btn_stop, self._btn_zero,
                  self._btn_calib_start, self._chk_eye_motor):
            w.setEnabled(enabled)
