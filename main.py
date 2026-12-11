"""Entry point for the OS Concurrency Visualizer desktop application (PySide6)."""

from __future__ import annotations

import argparse
import sys

try:
    from PySide6.QtCore import Qt
    from PySide6.QtGui import QFont, QGuiApplication
    from PySide6.QtWidgets import QApplication
except ImportError as exc:
    print(
        "PySide6 is not installed in this Python environment.\n"
        "Create/activate a virtual environment and install dependencies with:\n"
        "    pip install -r requirements.txt",
        file=sys.stderr,
    )
    raise SystemExit(1) from exc

from core.models import ScenarioMode
from ui.main_window import MainWindow


def _parse_args(argv: list[str]) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="os-concurrency-visualizer",
        description="Interactive Producer-Consumer & Semaphore Simulator with Trained Local AI.",
    )
    parser.add_argument(
        "--theme",
        choices=("light", "dark"),
        default="light",
        help="Initial studio color theme (default: light).",
    )
    parser.add_argument(
        "--scenario",
        choices=[m.value for m in ScenarioMode],
        default=ScenarioMode.SYNCHRONIZED.value,
        help="Initial concurrency scenario (default: synchronized).",
    )
    parser.add_argument(
        "--offline",
        action="store_true",
        help="Skip localhost Ollama discovery and start directly in Built-in Offline AI mode.",
    )
    return parser.parse_args(argv)


def _center_on_screen(window: MainWindow) -> None:
    screen = QGuiApplication.primaryScreen()
    if screen is None:
        return
    avail = screen.availableGeometry()
    geo = window.frameGeometry()
    geo.moveCenter(avail.center())
    window.move(geo.topLeft())


def main(argv: list[str] | None = None) -> int:
    args = _parse_args(sys.argv[1:] if argv is None else argv)

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )
    app = QApplication(sys.argv[:1])
    app.setApplicationName("OS Concurrency Visualizer")
    app.setApplicationDisplayName("OS Concurrency Visualizer")
    app.setOrganizationName("OS-Concurrency-Visualizer")
    app.setFont(QFont("Segoe UI", 10))

    scenario = ScenarioMode(args.scenario)
    window = MainWindow(
        initial_theme=args.theme,
        initial_scenario=scenario,
        auto_discover_llm=not args.offline,
    )
    window.show()
    _center_on_screen(window)
    return app.exec()


if __name__ == "__main__":
    raise SystemExit(main())
