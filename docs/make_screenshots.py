"""Regenerate the README screenshots (docs/screenshots/*.png) from the real GUI.

    .venv\\Scripts\\python docs\\make_screenshots.py [--frames DIR]

Runs Qt offscreen with an example achievement queue, example session numbers and a Lab recording.
The video frames come from ``--frames DIR`` (real captures, *.png in name order: the first is used for
the main window and calibration, all of them for the Lab recording); without it a generated demo frame
is used. Only the finished screenshots go in the repo, never the raw captures. Your saved settings are
restored afterwards.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
sys.path.insert(0, str(ROOT))
os.environ["QT_QPA_PLATFORM"] = "offscreen"
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

import cv2  # noqa: E402
import numpy as np  # noqa: E402


def demo_frame(w: int = 1024, h: int = 576, phase: int = 0) -> np.ndarray:
    """Generated stand-in for a game frame: sky/road gradient, a minimap with a teal GPS route
    and a compass bar with the waypoint pin, in the colours Leonida's trackers look for."""
    img = np.zeros((h, w, 3), np.uint8)
    for y in range(h):  # dusk sky to asphalt
        t = y / h
        img[y] = (int(90 - 50 * t + 40 * t), int(60 + 20 * t), int(70 + 30 * (1 - t)))
    cv2.fillPoly(img, [np.array([(w // 2 - 60, h // 2), (w // 2 + 60, h // 2), (w, h), (0, h)])], (45, 45, 50))
    for i in range(6):  # lane marks
        y0 = h // 2 + 20 + i * 45
        cv2.line(img, (w // 2, y0), (w // 2, y0 + 22 + i * 4), (180, 200, 210), 3 + i // 2)
    # minimap box (matches MinimapConfig.roi)
    x0, y0, x1, y1 = int(0.017 * w), int(0.758 * h), int(0.234 * w), int(0.970 * h)
    cv2.rectangle(img, (x0, y0), (x1, y1), (35, 38, 34), -1)
    for k in range(4):
        cv2.line(img, (x0, y0 + 25 + 30 * k), (x1, y0 + 10 + 30 * k), (70, 72, 70), 4)
        cv2.line(img, (x0 + 40 + 50 * k, y0), (x0 + 30 + 50 * k, y1), (70, 72, 70), 4)
    cx, cy = x0 + int(0.495 * (x1 - x0)), y0 + int(0.76 * (y1 - y0))
    pts = np.array([(cx, cy), (cx + 8, cy - 30), (cx + 40, cy - 55), (cx + 75, cy - 70 + phase)], np.int32)
    cv2.polylines(img, [pts], False, (205, 200, 30), 6)  # teal route (BGR)
    cv2.drawMarker(img, (cx, cy), (255, 255, 255), cv2.MARKER_TRIANGLE_UP, 14, 2)
    # compass bar with a teal waypoint pin right of centre
    cv2.rectangle(img, (int(0.36 * w), 10), (int(0.64 * w), 38), (30, 30, 30), -1)
    cv2.circle(img, (int(0.55 * w) + phase, 24), 9, (205, 200, 30), -1)
    cv2.putText(img, "DEMO FRAME - generated, no game footage", (int(0.3 * w), int(0.42 * h)),
                cv2.FONT_HERSHEY_SIMPLEX, 0.9, (235, 235, 235), 2, cv2.LINE_AA)
    return img


def load_frames(argv: list[str]) -> list[np.ndarray]:
    """Real captures from --frames DIR, resized to the 1024x576 the agent works at."""
    if "--frames" not in argv:
        return []
    folder = Path(argv[argv.index("--frames") + 1])
    frames = [cv2.resize(cv2.imread(str(f)), (1024, 576), interpolation=cv2.INTER_AREA)
              for f in sorted(folder.glob("*.png"))]
    if not frames:
        raise SystemExit(f"No .png frames in {folder}")
    return frames


def route_pixel(reading) -> tuple[int, int] | None:
    """A route-line pixel near the player arrow, in frame coordinates (for the calibration click)."""
    if not reading.found or reading.mask is None:
        return None
    ys, xs = np.nonzero(reading.mask)
    x0, y0 = reading.roi_px[0], reading.roi_px[1]
    cx, cy = reading.center_px
    i = int(np.argmin((xs + x0 - cx) ** 2 + (ys + y0 - cy) ** 2))
    return int(xs[i] + x0), int(ys[i] + y0)


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    real = load_frames(sys.argv)
    tmp = Path(tempfile.mkdtemp(prefix="leonida-shots-"))
    import footage
    footage.FOOTAGE_DIR = tmp / "footage"
    from claude_brain import BrainResult, Decision
    rec = footage.FootageRecorder({"provider": "claude", "model": "claude-sonnet-5-5", "effort": "low",
                                   "rules": "", "objective": "Letter Scraps"})
    base = dict(observation="Route continues right at the junction.", reasoning="Follow the GPS.",
                action="follow_gps", button="none", hold_seconds=4, speed=0.7, stick_x=0, stick_y=0, zoom=0, target_x=0.5, target_y=0.5,
                progress_note="On route.", target_status="working", pickups_seen=[], trophies_seen=[],
                needs_seen=[], hazards_seen=["vehicle"])
    for i in range(12):
        ok, buf = cv2.imencode(".jpg", real[i % len(real)] if real else demo_frame(phase=i * 3))
        rec.record(buf.tobytes(), "Collect Letter Scrap #3", "", f"tele {i}", [],
                   BrainResult(Decision(**base), 1.2, 0.004, 2600, 220, "claude-sonnet-5-5"), "Letter Scrap #3")

    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    settings = QSettings("Leonida", "Autopilot")
    saved = {k: settings.value(k) for k in settings.allKeys()}
    try:
        import app as leonida
        import ui
        from about import AboutDialog
        from missions import MissionQueue, Target
        from vision_gps import CompassTracker, GpsTracker, MinimapConfig, draw_overlay

        qa = QApplication(sys.argv)
        ui.apply_theme(qa)
        win = leonida.MainWindow()
        win.resize(1560, 920)
        win.show()
        win._stop_preview()

        frame = real[0] if real else demo_frame()
        reading, compass = GpsTracker(MinimapConfig()).analyze(frame), CompassTracker().analyze(frame)
        rgb = cv2.cvtColor(draw_overlay(frame, reading, compass), cv2.COLOR_BGR2RGB)
        win.video.set_image(QImage(rgb.data, rgb.shape[1], rgb.shape[0], 3 * rgb.shape[1],
                                   QImage.Format.Format_RGB888).copy())
        win._show_gps(reading.found, reading.error, compass.found, compass.error)
        win.t_action.set("follow gps", "24 fps · motion 3.1", ui.ACCENT)
        win.t_claude.set("38 calls", "102k in · 8.4k out")
        win.t_cost.set("$0.142", "61k cached")
        win.capture_pill.set("Window capture: Asobi", "ok")
        win.log_view.clear() if hasattr(win.log_view, "clear") else None
        for line in (("Screenshot: real PS5 footage through Asobi (Remote Play); the session numbers are examples."
                      if real else "Demo screenshot: generated frame, no game or AI connected."),
                     "TARGET 3/6: Letter Scrap #3\n  Collect Letter Scrap #3. Location: under the pier at Vice Beach",
                     "Skipping 'Letter Scrap #2': already collected (in your records (incidental)).",
                     "Picked up on the way: Letter Scrap #5 (it was queued - will skip it)"):
            win._log(line)

        win.achievement.setText("Paper Trail - all Letter Scraps")
        win.objective.setText("Collect Letter Scrap #3. Location: under the pier at Vice Beach")
        win.url.setText("https://www.powerpyx.com/gta-6-letter-scraps-locations/")
        win.guide_status.setText("2 guide(s): PowerPyx, IGN")
        win.queue = MissionQueue([
            Target("Collect Letter Scrap #1", "Letter Scrap #1", status="collected"),
            Target("Collect Letter Scrap #2", "Letter Scrap #2", status="already_collected",
                   note="in your records (incidental)"),
            Target("Collect Letter Scrap #3", "Letter Scrap #3", status="active"),
            Target("Collect Letter Scrap #4", "Letter Scrap #4"),
            Target("Collect Letter Scrap #5", "Letter Scrap #5", status="collected", note="picked up on the way"),
            Target("Collect Letter Scrap #6", "Letter Scrap #6"),
        ], title="Paper Trail")
        win._refresh_queue()

        def shot(name: str, widget=None) -> None:
            qa.processEvents()
            (widget or win).grab().save(str(OUT / f"{name}.png"))
            print("saved", OUT / f"{name}.png")

        win.tabs.setCurrentIndex(0)
        shot("main")
        win.provider.setCurrentIndex(win.provider.findData("openai"))
        win.tabs.setCurrentWidget(win.claude_tab)
        shot("ai-providers")
        win.provider.setCurrentIndex(win.provider.findData("claude"))
        win.tabs.setCurrentWidget(win.behaviour_tab)
        win.bh_polite.setChecked(True)
        win.bh_care["eat"][0].setChecked(True)
        win.bh_care["sleep"][0].setChecked(True)
        shot("behaviour")
        win._refresh_recordings()
        win.tabs.setCurrentWidget(win.lab_tab)
        win.lab_slider.setValue(5)
        shot("lab")
        from calibrate_dialog import MODE_COLOR, CalibrationDialog
        from calibration import HudOverrides
        from profiles import GAME_PROFILES
        game = GAME_PROFILES["gta_vi"]
        cal = CalibrationDialog(game, frame, game.minimap_roi, HudOverrides(), parent=win)
        cal.show()
        qa.processEvents()
        w, h = frame.shape[1], frame.shape[0]
        x0, y0, x1, y1 = int(0.017 * w), int(0.758 * h), int(0.234 * w), int(0.970 * h)
        cx, cy = x0 + int(0.495 * (x1 - x0)), y0 + int(0.76 * (y1 - y0))
        px, py = route_pixel(reading) or (cx + 4, cy - 15)
        cal._set_mode(MODE_COLOR)
        for b in cal.modes.buttons():
            b.setChecked(b.property("mode") == MODE_COLOR)
        cal._press(cal.canvas, px, py)  # sample the route line
        shot("calibrate", cal)
        cal.reject()
        dlg = AboutDialog(win, True, "frozen")
        dlg.set_status("✓ You have the latest version.", ui.SUCCESS)
        dlg.show()
        shot("about", dlg)
        dlg.close()
        win.close()
    finally:
        settings.clear()
        for k, v in saved.items():
            settings.setValue(k, v)
        shutil.rmtree(tmp, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
