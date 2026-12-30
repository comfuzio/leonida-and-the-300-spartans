"""Regenerate the README screenshots (docs/screenshots/*.png) from the real window.

    .venv\\Scripts\\python docs\\make_screenshots.py

Runs Qt offscreen with example goals, an example queue, example numbers and a pretended Lab recording. The picture in the
video view is drawn below: no picture of a game goes into the repository. Everything happens in a temporary folder with
settings of its own, so yours are neither read nor changed.
"""

from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "docs" / "screenshots"
TMP = Path(tempfile.mkdtemp(prefix="leonida-shots-"))
sys.path.insert(0, str(ROOT))
os.environ["QT_QPA_PLATFORM"] = "offscreen"
os.environ["LOCALAPPDATA"] = os.environ["XDG_DATA_HOME"] = str(TMP)
os.environ["PYTHON_KEYRING_BACKEND"] = "keyring.backends.null.Keyring"
if sys.platform == "win32":
    os.environ.setdefault("QT_QPA_FONTDIR", r"C:\Windows\Fonts")

import cv2  # noqa: E402
import numpy as np  # noqa: E402

BIG = 4  # drawn so much larger and then made smaller, for smooth edges


def demo_frame(w: int = 1024, h: int = 576, phase: int = 0) -> np.ndarray:
    """A drawn coast road at sunset, with a minimap, its teal route and the compass bar where Leonida looks for them."""
    W, H = w * BIG, h * BIG
    img = np.zeros((H, W, 3), np.uint8)
    top, low, horizon = np.array((112, 62, 60.0)), np.array((120, 160, 245.0)), int(0.46 * H)

    def poly(points, colour) -> None:
        cv2.fillPoly(img, [np.int32([(x * W, y * H) for x, y in points])], colour, cv2.LINE_AA)

    for y in range(horizon):
        img[y] = top + (low - top) * (y / horizon) ** 1.5
    cv2.circle(img, (int(0.27 * W), int(0.40 * H)), int(0.055 * H), (170, 225, 255), -1, cv2.LINE_AA)
    img[horizon:] = (120, 92, 58)  # the sea
    for i in range(14):  # the sun on the water
        y = horizon + int((0.004 + 0.011 * i) * H)
        half = int((0.035 - 0.0015 * i + 0.008 * (i % 3)) * W)
        cv2.line(img, (int(0.27 * W) - half, y), (int(0.27 * W) + half, y), (150, 185, 235), int(0.0035 * H), cv2.LINE_AA)
    for x, tall, wide in ((0.60, 0.13, 0.035), (0.64, 0.20, 0.03), (0.675, 0.16, 0.05), (0.735, 0.27, 0.035), (0.78, 0.18, 0.055),
                          (0.845, 0.24, 0.04), (0.895, 0.15, 0.06), (0.96, 0.21, 0.04)):  # the town
        poly([(x, 0.46), (x, 0.46 - tall), (x + wide, 0.46 - tall), (x + wide, 0.46)], (88, 58, 62))
        for k in range(int(tall / 0.028)):
            for j in range(int(wide / 0.011)):
                if (k * 7 + j * 5 + int(x * 100)) % 3:
                    cx, cy = int((x + 0.005 + 0.011 * j) * W), int((0.46 - tall + 0.012 + 0.028 * k) * H)
                    cv2.rectangle(img, (cx, cy), (cx + int(0.0045 * W), cy + int(0.011 * H)), (130, 190, 240), -1)
    poly([(0.50, 0.46), (1, 0.46), (1, 1), (0.9, 1)], (92, 128, 142))  # the pavement
    poly([(0.40, 0.46), (0.30, 0.46), (-0.4, 1), (-0.06, 1)], (110, 150, 170))  # the beach
    poly([(0.455, 0.46), (0.525, 0.46), (1.02, 1), (-0.02, 1)], (66, 58, 60))  # the road
    for a, b, wide in ((0.458, 0.0, 0.008), (0.522, 1.0, 0.008)):
        poly([(a, 0.46), (a + 0.0008, 0.46), (b + wide, 1), (b - wide, 1)], (190, 205, 215))
    step = (phase % 12) / 12
    for i in range(9):  # lane marks
        n, f = 0.52 / (i + 1.2 - step), 0.52 / (i + 1.6 - step)
        if n < 0.6:
            poly([(0.49 - 0.012 * n, 0.46 + n), (0.49 + 0.012 * n, 0.46 + n), (0.49 + 0.012 * f, 0.46 + f), (0.49 - 0.012 * f, 0.46 + f)],
                 (120, 205, 235))
    for near, side in ((0.10, 1), (0.17, 1), (0.31, 1), (0.09, -1), (0.15, -1)):  # palms
        x, y, tall = 0.49 + side * (0.02 + 1.12 * near), 0.46 + near, 2.0 * near
        trunk = [(x + 0.03 * near * k * k * side, y - tall * k) for k in np.linspace(0, 1, 12)]
        cv2.polylines(img, [np.int32([(a * W, b * H) for a, b in trunk])], False, (44, 48, 62), max(2, int(0.045 * near * W)), cv2.LINE_AA)
        hx, hy = trunk[-1]
        for k in range(9):
            turn = np.pi * (0.95 + 1.1 * k / 8)
            leaf = [(hx + 0.42 * near * t * np.cos(turn), hy + 0.62 * near * t * np.sin(turn) + 0.75 * near * t * t) for t in np.linspace(0, 1, 10)]
            cv2.polylines(img, [np.int32([(a * W, b * H) for a, b in leaf])], False, (52, 62, 40), max(2, int(0.035 * near * W)), cv2.LINE_AA)

    def car(x, y, size, colour) -> None:
        poly([(x - 0.55 * size, y), (x + 0.55 * size, y), (x + 0.5 * size, y + 0.10 * size), (x - 0.5 * size, y + 0.10 * size)], (38, 34, 36))
        poly([(x - 0.52 * size, y), (x - 0.54 * size, y - 0.42 * size), (x - 0.40 * size, y - 0.52 * size), (x - 0.30 * size, y - 0.98 * size),
              (x + 0.30 * size, y - 0.98 * size), (x + 0.40 * size, y - 0.52 * size), (x + 0.54 * size, y - 0.42 * size), (x + 0.52 * size, y)], colour)
        poly([(x - 0.33 * size, y - 0.54 * size), (x - 0.25 * size, y - 0.88 * size), (x + 0.25 * size, y - 0.88 * size), (x + 0.33 * size, y - 0.54 * size)],
             (150, 120, 96))
        for s_ in (-1, 1):
            poly([(x + s_ * 0.49 * size, y - 0.36 * size), (x + s_ * 0.30 * size, y - 0.36 * size), (x + s_ * 0.30 * size, y - 0.24 * size),
                  (x + s_ * 0.49 * size, y - 0.24 * size)], (60, 50, 225))
        poly([(x - 0.12 * size, y - 0.24 * size), (x + 0.12 * size, y - 0.24 * size), (x + 0.12 * size, y - 0.11 * size), (x - 0.12 * size, y - 0.11 * size)],
             (215, 220, 222))

    car(0.522, 0.60, 0.047, (150, 145, 140))
    car(0.455, 0.545, 0.028, (60, 90, 170))
    car(0.505, 0.86, 0.15, (150, 160, 40))
    img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA)

    # the minimap (matches MinimapConfig.roi) and the route on it
    x0, y0, x1, y1 = int(0.017 * w), int(0.758 * h), int(0.234 * w), int(0.970 * h)
    panel = np.full((y1 - y0, x1 - x0, 3), (62, 60, 54), np.uint8)
    cv2.fillPoly(panel, [np.int32([(0, 0), (52, 0), (30, y1 - y0), (0, y1 - y0)])], (96, 78, 52), cv2.LINE_AA)
    cx, cy = int(0.495 * (x1 - x0)), int(0.76 * (y1 - y0))
    for a, b in (((70, 0), (52, 130)), ((150, 0), (138, 130)), ((40, 22), (222, 34)), ((40, 62), (222, 74))):
        cv2.line(panel, a, b, (104, 102, 98), 7, cv2.LINE_AA)
    line = np.int32([(cx, cy - 7), (cx + 2, cy - 27), (cx + 31, cy - 24), (cx + 36, 0)])
    cv2.polylines(panel, [line], False, (104, 102, 98), 11, cv2.LINE_AA)
    cv2.polylines(panel, [line], False, (215, 235, 45), 6, cv2.LINE_AA)
    cv2.fillPoly(panel, [np.int32([(cx, cy - 9), (cx + 7, cy + 7), (cx, cy + 3), (cx - 7, cy + 7)])], (255, 255, 255), cv2.LINE_AA)
    img[y0:y1, x0:x1] = panel
    # the compass bar with a teal waypoint pin right of the middle
    from vision_gps import _DROP
    k = round(0.0165 * h), round(0.018 * h)
    drop = cv2.resize(_DROP.astype(np.uint8), k, interpolation=cv2.INTER_AREA) > 0
    cv2.circle(img, (w // 2, round(0.034 * h)), 3, (255, 255, 255), -1, cv2.LINE_AA)
    px, py = round(w * 0.545) + phase, round(0.057 * h) - k[1] // 2
    img[py:py + k[1], px:px + k[0]][drop] = (215, 190, 10)
    cv2.putText(img, "drawn picture, not the game", (w - 262, h - 14), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (225, 225, 225), 1, cv2.LINE_AA)
    return img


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
    import footage
    footage.FOOTAGE_DIR = TMP / "footage"
    from claude_brain import BrainResult, Decision
    rec = footage.FootageRecorder({"provider": "claude", "model": "claude-sonnet-5-6", "effort": "low",
                                   "rules": "", "objective": "Letter Scraps"})
    base = dict(observation="Route continues right at the junction.", reasoning="Follow the GPS.",
                action="follow_gps", button="none", hold_seconds=4, speed=0.7, stick_x=0, stick_y=0, zoom=0, target_x=0.5, target_y=0.5,
                progress_note="On route.", target_status="working", pickups_seen=[], trophies_seen=[],
                needs_seen=[], hazards_seen=["vehicle"])
    for i in range(12):
        ok, buf = cv2.imencode(".jpg", demo_frame(phase=i * 3))
        rec.record(buf.tobytes(), "Collect Letter Scrap #3", "", f"tele {i}", [],
                   BrainResult(Decision(**base), 1.2, 0.004, 2600, 220, "claude-sonnet-5-6"), "Letter Scrap #3")

    from PySide6.QtCore import QSettings
    from PySide6.QtGui import QImage
    from PySide6.QtWidgets import QApplication

    try:
        import app as leonida
        import ui
        from about import AboutDialog
        from missions import MissionQueue, Target
        from vision_gps import CompassTracker, GpsTracker, MinimapConfig, draw_overlay

        leonida.QSettings = lambda *_: QSettings(str(TMP / "settings.ini"), QSettings.Format.IniFormat)
        qa = QApplication(sys.argv)
        ui.apply_theme(qa)
        win = leonida.MainWindow()
        win.resize(1560, 920)
        win.show()
        win._stop_preview()

        frame = demo_frame()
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
        for line in ("Example picture: drawn, with no game and no AI connected.",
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
        for text in ("Go to the nearest gym", "Work out", "Go to the nearest gas station and refuel", "Save my game"):
            win.goal_list.add(text, win._game())
        win.goal_list.steps[0].state = "done"
        win.goal_list.at = 1
        win._show_goals()
        win.tabs.setCurrentIndex(1)
        shot("goals")
        from criminal_profile import Book
        from profile_dialog import ProfileDialog
        page = ProfileDialog(parent=win, book=Book.load(TMP / "profile.json"))
        page.show()
        shot("criminal-profile", page)
        page.close()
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
        shutil.rmtree(TMP, ignore_errors=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
