"""
Entry point.  Run with:  python main.py

PySide6 is used instead of PyQt6 — identical API, better macOS signing.
QApplication is created before importing app/gaze_estimator/torch so that
Qt's platform plugin is initialised before torch has a chance to alter the
dynamic-linker state.
"""
import os
import sys
import importlib.util

# Locate PySide6's own platform plugins dir and pin Qt to it
# before any Qt code runs.  Without this, macOS Qt may pick up a system or
# Essentials-only plugins dir that lacks the cocoa platform plugin.
_spec = importlib.util.find_spec("PySide6")
if _spec and _spec.origin:
    # Qt appends /platforms itself — point at the plugins root, not plugins/platforms.
    _plugin_path = os.path.join(os.path.dirname(_spec.origin), "Qt", "plugins")
    if os.path.isdir(_plugin_path):
        os.environ["QT_QPA_PLATFORM_PLUGIN_PATH"] = _plugin_path

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

QApplication.setHighDpiScaleFactorRoundingPolicy(
    Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
)
_app = QApplication(sys.argv)
_app.setStyle("Fusion")

# Late import: pulls in torch/ptgaze — safe now that Qt is already running.
from app import MainWindow   # noqa: E402


def main() -> None:
    win = MainWindow()
    win.show()
    sys.exit(_app.exec())


if __name__ == "__main__":
    main()
