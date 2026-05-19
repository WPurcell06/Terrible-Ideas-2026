"""
serial_client.py — Thread-safe serial wrapper for the AccelStepper firmware.

All commands are terminated with \\n; the Arduino replies with one line.
A threading.Lock guards every port access so the 30-fps timer loop and
the motor panel's jog buttons never race.

Typical usage
-------------
    client = SerialClient()
    client.connect("/dev/tty.usbmodem1401")
    client.set_speed(30)
    client.set_accel(50)
    client.arel(100)          # move motor A 100 steps forward
    a, b = client.current_steps()
    client.disconnect()
"""
from __future__ import annotations

import threading
from typing import Callable, Optional

try:
    import serial
    import serial.tools.list_ports
    SERIAL_AVAILABLE = True
except ImportError:
    SERIAL_AVAILABLE = False


def list_serial_ports() -> list[str]:
    """Return a sorted list of available serial port device paths."""
    import glob, os
    ports: set[str] = set()
    if SERIAL_AVAILABLE:
        ports.update(p.device for p in serial.tools.list_ports.comports())
    # macOS fallback — pyserial sometimes misses tty.usb* ports
    for pattern in ("/dev/tty.usb*", "/dev/tty.SLAB*", "/dev/tty.wchusbserial*", "/dev/tty.usbserial*"):
        ports.update(glob.glob(pattern))
    return sorted(ports)


class SerialClient:
    """Stateful, thread-safe serial connection to the Arduino motor controller."""

    def __init__(self) -> None:
        self._port: Optional["serial.Serial"] = None
        self._lock = threading.Lock()
        # Optional callback: on_traffic(direction, text)
        # direction is "TX" or "RX"; called from the sending thread.
        self.on_traffic: Optional[Callable[[str, str], None]] = None

    # ── Connection ────────────────────────────────────────────────────────────

    @property
    def connected(self) -> bool:
        return self._port is not None and self._port.is_open

    def connect(self, port: str, baud: int = 9600, timeout: float = 2.0) -> str:
        """
        Open *port* at *baud*.  Reads and returns the Arduino's welcome
        banner line (or "" if nothing arrives within *timeout* seconds).
        Raises RuntimeError if pyserial is not installed.
        Raises serial.SerialException on port-open failure.
        """
        if not SERIAL_AVAILABLE:
            raise RuntimeError(
                "pyserial is not installed — run: pip install pyserial"
            )
        if self.connected:
            self.disconnect()
        self._port = serial.Serial(port, baud, timeout=timeout)
        try:
            banner = self._port.readline().decode(errors="replace").strip()
        except Exception:
            banner = ""
        return banner

    def disconnect(self) -> None:
        """Close the port gracefully (no-op if already closed)."""
        with self._lock:
            if self._port and self._port.is_open:
                try:
                    self._port.close()
                except Exception:
                    pass
            self._port = None

    # ── Low-level send / receive ──────────────────────────────────────────────

    def send(self, cmd: str) -> str:
        """
        Send *cmd* (newline appended) and return the first response line.
        Returns "" when not connected; returns "ERROR: …" on exception.
        """
        if not self.connected:
            return ""
        with self._lock:
            try:
                clean = cmd.strip()
                self._port.write((clean + "\n").encode())
                self._port.flush()
                if self.on_traffic:
                    self.on_traffic("TX", clean)
                resp = self._port.readline().decode(errors="replace").strip()
                if self.on_traffic and resp:
                    self.on_traffic("RX", resp)
                return resp
            except Exception as exc:
                err = f"ERROR: {exc}"
                if self.on_traffic:
                    self.on_traffic("RX", err)
                return err

    # ── High-level command helpers ────────────────────────────────────────────

    def current_steps(self) -> tuple[int, int]:
        """
        Send CURRENT; parse "A current: N\\tB current: M".
        Returns (0, 0) on parse failure.
        """
        resp = self.send("CURRENT")
        try:
            a_part, b_part = resp.split("\t")
            a = int(a_part.split(":")[1].strip())
            b = int(b_part.split(":")[1].strip())
            return a, b
        except Exception:
            return 0, 0

    def arel(self, steps: int) -> str:
        return self.send(f"AREL {steps:d}")

    def brel(self, steps: int) -> str:
        return self.send(f"BREL {steps:d}")

    def apos(self, steps: int) -> str:
        return self.send(f"APOS {steps:d}")

    def bpos(self, steps: int) -> str:
        return self.send(f"BPOS {steps:d}")

    def set_speed(self, speed: float) -> str:
        return self.send(f"SPEED {speed:.1f}")

    def set_accel(self, accel: float) -> str:
        return self.send(f"ACCEL {accel:.1f}")

    def zero(self) -> str:
        """Reset both motor step counters to 0 on the Arduino."""
        return self.send("ZERO")

    def stop(self) -> str:
        """Immediately decelerate and stop both motors."""
        return self.send("STOP")

    def enable(self, on: bool) -> str:
        return self.send(f"ENABLE {1 if on else 0}")
